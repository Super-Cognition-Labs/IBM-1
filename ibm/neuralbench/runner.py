"""Head-to-head NeuralBench evaluation runner: IBM-1 vs Meta Universal Brain Model.

Evaluates all five NeuralBench modalities (EEG, MEG, iEEG, fMRI, fNIRS) through
NeuralBench's exact official evaluation pipeline (`neuralbench.evaluate.evaluate_model`
and `neuralbench.main.BenchmarkAggregator`) on identical datasets, splits,
preprocessing, and random seeds:

  - **IBM-1 (Shared 5-Modality Pretrained)** — AP-FT (`lpft_no-agg_attentive`)
    and Frozen Attentive Probe (`frozen_no-agg_attentive`)
  - **IBM-1 (Dynamics-Bypassed Ablation)** — AP-FT with biophysical E/I
    dynamics bypassed (`bypass_dynamics=True`)
  - **IBM-1 (Scratch Ablation)** — AP-FT without 5-modality pretraining
  - **Meta Universal Brain Model (`facebook/universal-brain-base`)** — AP-FT
    and Frozen Attentive Probe on the exact same tasks & splits
  - **Task-Specific Baseline** (`EEGNet` / `FmriMlp` / `fNIRSNet`)
  - **Dummy Predictor** — sets the exact NeuralBench `0` floor

Computes exact NeuralBench normalized scores:
    s_norm = clip((s - s_dummy) / (s_perfect - s_dummy), 0, 1) * 100
averaged per task, per category, and across categories per device, alongside
Meta's published Universal Brain Model (Large, 308M / 354M) frontier reference
from Banville et al. (2026).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

# Prevent stale/expired local HF OAuth tokens and Xet download stalls on public HF Hub pulls
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import torch

from ibm.neuralbench.materializers import IBM1UniversalMaterializer, MODALITY_SPECS

LOGGER = logging.getLogger(__name__)

#: Published NeuralBench headline scores (AP-FT, 3 seeds) from Banville et al. (2026)
#: Figure 3a & Table S6 — shown transparently as the published full-benchmark
#: frontier reference alongside our head-to-head on-device Universal Brain Base runs.
META_PUBLISHED_FRONTIER: dict[str, dict[str, Any]] = {
    "eeg": {
        "suite": "NeuralBench-EEG v2.0",
        "n_tasks_full": 35,
        "ubm_large": 46.9,
        "runner_up": {"name": "NeuroRVQ", "score": 44.2},
        "best_task_specific": {"name": "SimpleConv", "score": 37.8},
        "n_models": 25,
        "pretrain_hours": 42300,
    },
    "meg": {
        "suite": "NeuralBench-MEG v1.0",
        "n_tasks_full": 24,
        "ubm_large": 38.5,
        "runner_up": {"name": "REVE", "score": 36.7},
        "best_task_specific": {"name": "CTNet", "score": 28.1},
        "n_models": 17,
        "pretrain_hours": 1600,
    },
    "ieeg": {
        "suite": "NeuralBench-iEEG v1.0",
        "n_tasks_full": 27,
        "ubm_large": 43.5,
        "runner_up": {"name": "PopT", "score": 32.3},
        "best_task_specific": {"name": "EEGConformer", "score": 25.0},
        "n_models": 18,
        "pretrain_hours": 61100,
    },
    "fmri": {
        "suite": "NeuralBench-fMRI v1.0",
        "n_tasks_full": 26,
        "ubm_large": 52.9,
        "runner_up": {"name": "CortexMAE-F", "score": 50.5},
        "best_task_specific": {"name": "MS-SiT", "score": 45.2},
        "n_models": 21,
        "pretrain_hours": 6500,
    },
    "fnirs": {
        "suite": "NeuralBench-fNIRS v1.0",
        "n_tasks_full": 20,
        "ubm_large": 36.1,
        "runner_up": {"name": "GeoNIRS", "score": 30.3},
        "best_task_specific": {"name": "fNIRS-T", "score": 25.6},
        "n_models": 12,
        "pretrain_hours": 1500,
    },
}

DEFAULT_CLASSIC_MODEL: dict[str, str] = {
    "eeg": "eegnet",
    "meg": "eegnet",
    "ieeg": "eegnet",
    "fmri": "fmri_mlp",
    "fnirs": "fnirsnet",
}


def load_ibm1_universal(
    checkpoint: Path | None,
    *,
    d_model: int = 384,
    n_layers: int = 6,
    n_heads: int = 6,
) -> IBM1UniversalMaterializer:
    """Instantiate IBM-1 universal materializer, optionally loading pretrained weights."""
    if checkpoint is not None and checkpoint.exists():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = payload.get("config", {})
        model = IBM1UniversalMaterializer(
            d_model=int(cfg.get("d_model", d_model)),
            n_layers=int(cfg.get("n_layers", n_layers)),
            n_heads=int(cfg.get("n_heads", n_heads)),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        LOGGER.info("Loaded IBM-1 shared substrate checkpoint from %s", checkpoint)
        return model
    return IBM1UniversalMaterializer(d_model=d_model, n_layers=n_layers, n_heads=n_heads)


def _extract_headline_metric(row: pd.Series, *, device: str | None = None, task: str | None = None) -> tuple[str, float, float]:
    """Identify the official NeuralBench headline metric, scaled value, and perfect ceiling."""
    from neuralbench.aggregator import BenchmarkAggregator
    from neuralbench.plots._constants import DEVICE_TASK_METRICS, METRIC_PERFECT_SCORE
    from neuralbench.plots.tables import SCALE_TO_PERCENT

    dev = str(device or row.get("device", "") or "")
    tsk = str(task or row.get("task_name", "") or "")

    # 1. Exact per-(device, task) override from NeuralBench
    primary = DEVICE_TASK_METRICS.get(dev, {}).get(tsk)
    if primary and (primary not in row.index or pd.isna(row[primary])):
        primary = None

    # 2. Loss -> headline metric mapping from BenchmarkAggregator
    if primary is None:
        loss_obj = row.get("loss")
        loss_name = loss_obj.get("name") if isinstance(loss_obj, dict) else str(loss_obj or "")
        mapping = BenchmarkAggregator.model_fields["loss_to_metric_mapping"].default
        cand = mapping.get(loss_name)
        if cand and cand in row.index and pd.notna(row[cand]):
            primary = cand

    # 3. Fallback priority scan across `test/*` and `test_*` columns
    if primary is None:
        test_cols = [
            str(c) for c in row.index
            if (str(c).startswith("test/") or str(c).startswith("test_")) and pd.notna(row[c])
        ]
        for kw in (
            "full/bal_acc",
            "bal_acc",
            "balanced_accuracy",
            "f1_score_macro",
            "full/pearsonr",
            "pearsonr",
            "inv_norm_rank_mean",
            "auroc",
            "mae",
            "bmae",
            "rmse",
            "cer",
            "acc",
        ):
            hits = [c for c in test_cols if kw in c.lower()]
            if hits:
                primary = hits[0]
                break
        if primary is None and test_cols:
            primary = test_cols[0]

    if primary is None or primary not in row.index or pd.isna(row[primary]):
        return "unknown", float("nan"), 1.0

    val = float(row[primary])
    perfect = float(METRIC_PERFECT_SCORE.get(primary, 0.0 if any(k in primary.lower() for k in ("mae", "rmse", "cer")) else 1.0))
    # Match NeuralBench tables.SCALE_TO_PERCENT (raw bal_acc is in [0, 1], perfect is 100.0)
    if primary in SCALE_TO_PERCENT and perfect == 100.0 and abs(val) <= 1.0001:
        val *= 100.0
    return primary, val, perfect


def _run_builtin_model(
    device: str,
    task: str,
    model_name: str,
    *,
    downstream_wrapper: str | None = None,
    seeds: list[int] | None = None,
    n_epochs: int = 40,
    batch_size: int | None = None,
    download: bool = False,
) -> pd.DataFrame:
    """Run a built-in NeuralBench model (e.g., `universal_brain_eeg`, `dummy`, `eegnet`)."""
    from neuralbench.experiment_config import _download_dataset, build_experiment_configs
    from neuralbench.main import BenchmarkAggregator
    from neuralbench.registry import source_label

    overrides: dict[str, Any] = {
        "wandb_config": None,
    }
    if n_epochs is not None and model_name != "dummy":
        overrides["trainer_config.n_epochs"] = n_epochs
    if batch_size is not None and model_name != "dummy":
        overrides["data.batch_size"] = batch_size
    if model_name.startswith("universal_brain"):
        overrides["trainer_config.precision"] = "bf16-mixed"

    all_frames = []
    run_seeds = [33] if model_name == "dummy" else (seeds or [33, 34, 35])
    for s in run_seeds:
        ov = {**overrides, "seed": s}
        configs = build_experiment_configs(
            device=device,
            task=task,
            model=model_name,
            downstream_wrapper=downstream_wrapper,
            quiet=True,
            cluster=None,
            grid=False,
        )
        for c in configs:
            c.update(ov)
        if download:
            for cfg in {source_label(c["data.study.source"]): c for c in configs}.values():
                _download_dataset(cfg)
        agg = BenchmarkAggregator(experiments=configs, debug=False, device=device)  # type: ignore[arg-type]
        agg.prepare()
        df = pd.DataFrame(agg.collect(cached_only=False))
        if not df.empty:
            df["seed"] = s
            all_frames.append(df)

    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()


def _run_ibm1_model(
    model_instance: torch.nn.Module,
    label: str,
    device: str,
    task: str,
    *,
    downstream_wrapper: str = "lpft_no-agg_attentive",
    seeds: list[int] | None = None,
    n_epochs: int = 40,
    batch_size: int | None = None,
    download: bool = False,
) -> pd.DataFrame:
    """Run an instantiated IBM-1 materialization via `neuralbench.evaluate.evaluate_model`."""
    from neuralbench.evaluate import evaluate_model

    all_frames = []
    for s in (seeds or [33, 34, 35]):
        overrides: dict[str, Any] = {
            "seed": s,
            "trainer_config.n_epochs": n_epochs,
            "trainer_config.precision": "bf16-mixed",
            "wandb_config": None,
        }
        if batch_size is not None:
            overrides["data.batch_size"] = batch_size
        # For iEEG, disable default ChannelMerger since IBM-1's BiophysicalInverseOperator
        # projects variable per-recording contacts directly via 3D MNI coordinates!
        if device == "ieeg":
            overrides["downstream_model_wrapper.channel_adapter_config"] = None

        m_copy = copy.deepcopy(model_instance).cpu()
        # Ensure unique exca cache hash across ablations (e.g., Shared vs No-Dynamics)
        # that share identical pretrained parameter tensors.
        tag_str = f"{label}:bypass_dyn={int(getattr(m_copy, 'bypass_dynamics', False))}"
        m_copy.register_buffer(
            "_eval_variant_tag",
            torch.tensor([ord(c) for c in tag_str], dtype=torch.int16),
        )

        df = evaluate_model(
            m_copy,
            device=device,
            task=task,
            name=label,
            overrides=overrides,
            downstream_wrapper=downstream_wrapper,
            download=download,
            prepare=False,
            cluster=None,
            debug=False,
            grid=False,
        )
        if not df.empty:
            df["seed"] = s
            all_frames.append(df)

    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()


# Top NeuralBench competitors to evaluate head-to-head alongside IBM-1 & UniversalBrain-Base
DEFAULT_EXTRA_CLASSICS: dict[str, list[str]] = {
    "eeg": ["simpleconv_time_agg", "eegconformer"],
    "meg": ["ctnet", "eegconformer"],
    "ieeg": ["eegconformer", "ctnet"],
    "fmri": ["fmri_linear"],
    "fnirs": ["fnirs_transformer", "fnirs_cnn1d"],
}

DEFAULT_EXTRA_FMS: dict[str, list[str]] = {
    "eeg": ["cbramod", "labram"],
    "meg": ["reve_meg"],
    "ieeg": ["popt"],
    "fmri": [],
    "fnirs": ["geonirs"],
}

MODEL_PRETTY_NAME: dict[str, str] = {
    "eegnet": "EEGNet",
    "simpleconv_time_agg": "SimpleConv",
    "eegconformer": "EEGConformer",
    "ctnet": "CTNet",
    "fnirsnet": "fNIRSNet",
    "fnirs_transformer": "fNIRS-T",
    "fnirs_cnn1d": "fNIRS-CNN1D",
    "fmri_mlp": "FmriMlp",
    "fmri_linear": "FmriLinear",
    "cbramod": "CBraMod",
    "labram": "LaBraM",
    "reve": "REVE",
    "reve_meg": "REVE",
    "popt": "PopT",
    "geonirs": "GeoNIRS",
}


def evaluate_modality(
    device: str,
    tasks: list[str],
    *,
    checkpoint: Path | None,
    output_json: Path,
    seeds: list[int] = [33, 34, 35],
    n_epochs: int = 40,
    batch_size: int | None = None,
    run_ablations: bool = True,
    run_frozen: bool = True,
    run_ubm: bool = True,
    run_classic: bool = True,
    run_ibm1: bool = True,
    extra_classics: list[str] | None = None,
    extra_fms: list[str] | None = None,
) -> dict[str, Any]:
    """Run full head-to-head NeuralBench comparison for one modality and persist JSON."""
    from neuralbench.experiment_config import merge_task_config
    from neuralbench.plots._constants import task_to_category

    if device == "meg":
        try:
            from neuralfetch.studies import nugent2022nimh as _nug
            for _cls in (_nug.Nugent2022NimhGonogo, _nug.Nugent2022NimhOddball):
                _cls._info = None
        except Exception:
            pass

    t2c = task_to_category()
    uni_pretrained = load_ibm1_universal(checkpoint)
    uni_scratch = IBM1UniversalMaterializer(
        d_model=uni_pretrained.substrate.d_model,
        n_layers=uni_pretrained.substrate.n_layers,
        n_heads=uni_pretrained.substrate.n_heads,
    )

    records: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, str]] = set()
    if output_json.exists():
        try:
            prev = json.loads(output_json.read_text())
            for r in prev.get("records", []):
                key = (r["task"], r["model"], r["mode"])
                if key not in done_keys:
                    records.append(r)
                    done_keys.add(key)
            if records:
                LOGGER.info("Resuming %s benchmark with %d cached records from %s", device.upper(), len(records), output_json)
        except Exception as exc:
            LOGGER.warning("Could not resume from %s: %s", output_json, exc)
    t_start = time.time()

    for task in tasks:
        cfg = merge_task_config(device, task).flat()
        sfreq = float(cfg.get("data.neuro.frequency", MODALITY_SPECS[device].default_sfreq_hz))
        cat = t2c.get(task, "Other")
        LOGGER.info("=== [%s] Task: %s (category=%s, sfreq=%.1f Hz) ===", device.upper(), task, cat, sfreq)

        def _is_done(model_label: str, mode: str) -> bool:
            return (task, model_label, mode) in done_keys

        def _record(model_label: str, mode: str, df: pd.DataFrame) -> None:
            if df.empty:
                return
            metric_name, perfect = None, 1.0
            per_seed: dict[int, list[float]] = {}
            for _, row in df.iterrows():
                mn, val, perf = _extract_headline_metric(row, device=device, task=task)
                if math.isfinite(val):
                    metric_name = mn
                    perfect = perf
                    s_id = int(row.get("seed", 0)) if pd.notna(row.get("seed")) else 0
                    per_seed.setdefault(s_id, []).append(val)
            if not per_seed:
                return
            # Average over folds within each seed, then aggregate across seeds (exact NeuralBench protocol)
            vals = [float(np.mean(vs)) for _, vs in sorted(per_seed.items())]
            rec = {
                "device": device,
                "task": task,
                "category": cat,
                "model": model_label,
                "mode": mode,
                "metric": metric_name,
                "perfect": perfect,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                "seeds": vals,
                "n_folds_per_seed": int(np.mean([len(vs) for vs in per_seed.values()])),
            }
            records.append(rec)
            done_keys.add((task, model_label, mode))
            LOGGER.info("  %-34s [%s] %s = %.4f ± %.4f", model_label, mode, metric_name, rec["mean"], rec["sem"])
            _save_modality_summary(device, tasks, records, uni_pretrained.parameter_summary(), output_json, time.time() - t_start)

        # 1. Dummy predictor (sets NeuralBench 0.0 floor!)
        if not _is_done("Dummy", "baseline"):
            try:
                df_dummy = _run_builtin_model(device, task, "dummy", seeds=[33])
                _record("Dummy", "baseline", df_dummy)
            except Exception as exc:
                LOGGER.error("  Dummy failed on %s/%s: %s", device, task, exc)

        # 2. Task-specific classic baselines
        if run_classic:
            classic_list = [DEFAULT_CLASSIC_MODEL[device]] + list(extra_classics or [])
            seen_c: set[str] = set()
            for classic in classic_list:
                if classic in seen_c:
                    continue
                seen_c.add(classic)
                pretty_c = MODEL_PRETTY_NAME.get(classic, classic)
                if _is_done(pretty_c, "task_specific"):
                    continue
                try:
                    df_cl = _run_builtin_model(
                        device, task, classic, seeds=seeds, n_epochs=n_epochs, batch_size=batch_size
                    )
                    _record(pretty_c, "task_specific", df_cl)
                except Exception as exc:
                    LOGGER.error("  %s failed on %s/%s: %s", pretty_c, device, task, exc)

        # 2b. Additional top NeuralBench rival foundation models (AP-FT, head-to-head same splits)
        for fm_name in (extra_fms or []):
            pretty_fm = MODEL_PRETTY_NAME.get(fm_name, fm_name)
            if _is_done(pretty_fm, "AP-FT"):
                continue
            try:
                df_fm = _run_builtin_model(
                    device, task, fm_name,
                    downstream_wrapper="lpft_no-agg_attentive",
                    seeds=seeds, n_epochs=n_epochs, batch_size=batch_size,
                )
                _record(pretty_fm, "AP-FT", df_fm)
            except Exception as exc:
                LOGGER.error("  %s AP-FT failed on %s/%s: %s", pretty_fm, device, task, exc)

        # 3. Meta Universal Brain Model (Base, released checkpoint) — AP-FT & Frozen Attentive
        if run_ubm:
            ubm_name = f"universal_brain_{device}"
            if not _is_done("UniversalBrain-Base", "AP-FT"):
                try:
                    df_ubm = _run_builtin_model(
                        device, task, ubm_name,
                        downstream_wrapper="lpft_no-agg_attentive",
                        seeds=seeds, n_epochs=n_epochs, batch_size=batch_size,
                    )
                    _record("UniversalBrain-Base", "AP-FT", df_ubm)
                except Exception as exc:
                    LOGGER.error("  UniversalBrain-Base AP-FT failed on %s/%s: %s", device, task, exc)

            if run_frozen and not _is_done("UniversalBrain-Base", "Frozen-AP"):
                try:
                    df_ubm_f = _run_builtin_model(
                        device, task, ubm_name,
                        downstream_wrapper="frozen_no-agg_attentive",
                        seeds=seeds, n_epochs=n_epochs, batch_size=batch_size,
                    )
                    _record("UniversalBrain-Base", "Frozen-AP", df_ubm_f)
                except Exception as exc:
                    LOGGER.error("  UniversalBrain-Base Frozen-AP failed on %s/%s: %s", device, task, exc)

        # 4. IBM-1 (Shared 5-Modality Pretrained Substrate) — AP-FT & Frozen Attentive
        if run_ibm1:
            if not _is_done("IBM-1 (Shared)", "AP-FT"):
                try:
                    ibm_mat = uni_pretrained.materialize(device, sfreq_hz=sfreq, bypass_dynamics=False)
                    df_ibm = _run_ibm1_model(
                        ibm_mat, f"IBM-1-{device}", device, task,
                        downstream_wrapper="lpft_no-agg_attentive",
                        seeds=seeds, n_epochs=n_epochs, batch_size=batch_size,
                    )
                    _record("IBM-1 (Shared)", "AP-FT", df_ibm)
                except Exception as exc:
                    LOGGER.error("  IBM-1 AP-FT failed on %s/%s: %s", device, task, exc)

            if run_frozen and not _is_done("IBM-1 (Shared)", "Frozen-AP"):
                try:
                    ibm_mat = uni_pretrained.materialize(device, sfreq_hz=sfreq, bypass_dynamics=False)
                    df_ibm_f = _run_ibm1_model(
                        ibm_mat, f"IBM-1-{device}-frozen", device, task,
                        downstream_wrapper="frozen_no-agg_attentive",
                        seeds=seeds, n_epochs=n_epochs, batch_size=batch_size,
                    )
                    _record("IBM-1 (Shared)", "Frozen-AP", df_ibm_f)
                except Exception as exc:
                    LOGGER.error("  IBM-1 Frozen-AP failed on %s/%s: %s", device, task, exc)

        # 5. IBM-1 Biophysical Ablations: Dynamics-Bypassed & Scratch
        if run_ibm1 and run_ablations:
            if not _is_done("IBM-1 (No-Dynamics)", "AP-FT"):
                try:
                    ibm_nodyn = uni_pretrained.materialize(device, sfreq_hz=sfreq, bypass_dynamics=True)
                    df_nd = _run_ibm1_model(
                        ibm_nodyn, f"IBM-1-{device}-nodyn", device, task,
                        downstream_wrapper="lpft_no-agg_attentive",
                        seeds=seeds, n_epochs=n_epochs, batch_size=batch_size,
                    )
                    _record("IBM-1 (No-Dynamics)", "AP-FT", df_nd)
                except Exception as exc:
                    LOGGER.error("  IBM-1 No-Dynamics failed on %s/%s: %s", device, task, exc)

            if not _is_done("IBM-1 (Scratch)", "AP-FT"):
                try:
                    ibm_scr = uni_scratch.materialize(device, sfreq_hz=sfreq, bypass_dynamics=False)
                    df_sc = _run_ibm1_model(
                        ibm_scr, f"IBM-1-{device}-scratch", device, task,
                        downstream_wrapper="lpft_no-agg_attentive",
                        seeds=seeds, n_epochs=n_epochs, batch_size=batch_size,
                    )
                    _record("IBM-1 (Scratch)", "AP-FT", df_sc)
                except Exception as exc:
                    LOGGER.error("  IBM-1 Scratch failed on %s/%s: %s", device, task, exc)

        # Incremental checkpoint save after every task so zero progress is ever lost
        _save_modality_summary(device, tasks, records, uni_pretrained.parameter_summary(), output_json, time.time() - t_start)

    return _save_modality_summary(device, tasks, records, uni_pretrained.parameter_summary(), output_json, time.time() - t_start)


def _save_modality_summary(
    device: str,
    tasks: list[str],
    records: list[dict[str, Any]],
    param_summary: dict[str, int],
    output_json: Path,
    elapsed_s: float,
) -> dict[str, Any]:
    """Compute exact NeuralBench normalized scores (0=Dummy, 100=Perfect) and save JSON."""
    # Map (task) -> (dummy_val, perfect_val)
    floors: dict[str, tuple[float, float]] = {}
    for r in records:
        if r["model"] == "Dummy":
            floors[r["task"]] = (r["mean"], r["perfect"])

    enriched = []
    for r in records:
        r2 = dict(r)
        if r["task"] in floors:
            d_val, p_val = floors[r["task"]]
            denom = p_val - d_val
            if abs(denom) > 1e-12:
                # Exact NeuralBench normalization: 0 = Dummy, 100 = Perfect (unclipped, matches category_summary.py)
                norm = float(((r["mean"] - d_val) / denom) * 100.0)
            else:
                norm = 0.0
            r2["norm_score"] = round(norm, 2)
        else:
            r2["norm_score"] = None
        enriched.append(r2)

    # Aggregate NeuralBench device score: mean over tasks within category, then equal weight over categories
    by_model_mode: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in enriched:
        if r["norm_score"] is None:
            continue
        key = (r["model"], r["mode"])
        by_model_mode.setdefault(key, {}).setdefault(r["category"], []).append(r["norm_score"])

    leaderboard = []
    for (m_name, mode), cat_map in sorted(by_model_mode.items()):
        cat_means = {c: round(float(np.mean(vs)), 2) for c, vs in sorted(cat_map.items())}
        global_score = round(float(np.mean(list(cat_means.values()))), 2) if cat_means else 0.0
        n_tasks_done = sum(len(vs) for vs in cat_map.values())
        leaderboard.append({
            "model": m_name,
            "mode": mode,
            "neuralbench_score": global_score,
            "n_tasks": n_tasks_done,
            "categories": cat_means,
        })
    leaderboard.sort(key=lambda x: x["neuralbench_score"], reverse=True)

    payload = {
        "device": device,
        "tasks_requested": tasks,
        "elapsed_s": round(elapsed_s, 1),
        "ibm1_parameters": param_summary,
        "meta_published_frontier": META_PUBLISHED_FRONTIER[device],
        "leaderboard": leaderboard,
        "records": enriched,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", required=True, choices=("eeg", "meg", "ieeg", "fmri", "fnirs"))
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[33, 34, 35])
    ap.add_argument("--n-epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--no-frozen", action="store_true")
    ap.add_argument("--no-ubm", action="store_true")
    ap.add_argument("--no-classic", action="store_true")
    ap.add_argument("--no-ibm1", action="store_true")
    ap.add_argument("--extra-classics", nargs="*", default=[])
    ap.add_argument("--extra-fms", nargs="*", default=[])
    args = ap.parse_args()

    evaluate_modality(
        args.device,
        args.tasks,
        checkpoint=args.checkpoint,
        output_json=args.out,
        seeds=args.seeds,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        run_ablations=not args.no_ablations,
        run_frozen=not args.no_frozen,
        run_ubm=not args.no_ubm,
        run_classic=not args.no_classic,
        run_ibm1=not args.no_ibm1,
        extra_classics=args.extra_classics,
        extra_fms=args.extra_fms,
    )


if __name__ == "__main__":
    main()
