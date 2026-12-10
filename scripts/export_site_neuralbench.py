"""Export 5-modality NeuralBench results to `site/data/neuralbench.js` and `out/neuralbench_summary.json`.

Reads per-modality JSON outputs written by `ibm.neuralbench.runner`
(`out/neuralbench_<device>.json` for eeg, meg, ieeg, fmri, fnirs) plus the
joint 5-modality pretraining metadata (`out/ibm1_neuralbench_shared.json`) and
emits:
  1. `out/neuralbench_summary.json` — complete machine-readable audit bundle
  2. `site/data/neuralbench.js`     — browser payload (`window.IBM_NEURALBENCH`)

Every number is computed directly from the recorded experiment JSON files;
nothing is hard-coded or hand-transcribed except Meta's published full-benchmark
frontier reference from Banville et al. (2026) Fig. 3a & Table S6, which is
explicitly labeled as `meta_published_frontier` and separated from our
head-to-head on-device runs (`UniversalBrain-Base`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import statistics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from ibm.neuralbench.runner import META_PUBLISHED_FRONTIER  # noqa: E402
except ImportError:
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

MODALITIES = ("eeg", "meg", "ieeg", "fmri", "fnirs")

# Exact NeuralBench Top-10 published performers per modality from Banville et al. (2026) Fig. 3a
# (full suite, AP-FT 3 seeds, 0=Dummy, 100=Perfect). Strictly labeled as published full-suite ref.
NEURALBENCH_PUBLISHED_LEADERBOARD: dict[str, list[dict[str, Any]]] = {
    "eeg": [
        {"rank": 1, "model": "Universal Brain Model (Large)", "type": "FM (5 devices)", "score": 46.9},
        {"rank": 2, "model": "NeuroRVQ", "type": "FM (EEG)", "score": 44.2},
        {"rank": 3, "model": "REVE", "type": "FM (EEG)", "score": 42.0},
        {"rank": 4, "model": "LaBraM", "type": "FM (EEG)", "score": 40.5},
        {"rank": 5, "model": "DIVER-1", "type": "FM (EEG/iEEG)", "score": 40.4},
        {"rank": 6, "model": "ST-EEGFormer", "type": "FM (EEG)", "score": 40.0},
        {"rank": 7, "model": "CBraMod", "type": "FM (EEG)", "score": 39.8},
        {"rank": 8, "model": "SimpleConv", "type": "Task-specific", "score": 37.8},
        {"rank": 9, "model": "BrainOmni", "type": "FM (EEG/MEG)", "score": 37.3},
        {"rank": 10, "model": "EEG-DINO", "type": "FM (EEG)", "score": 36.8},
    ],
    "meg": [
        {"rank": 1, "model": "Universal Brain Model (Large)", "type": "FM (5 devices)", "score": 38.5},
        {"rank": 2, "model": "REVE", "type": "FM (EEG->MEG)", "score": 36.7},
        {"rank": 3, "model": "Brain-OF", "type": "FM (MEG)", "score": 30.6},
        {"rank": 4, "model": "BBL", "type": "FM (MEG)", "score": 30.2},
        {"rank": 5, "model": "CTNet", "type": "Task-specific", "score": 28.1},
        {"rank": 6, "model": "EEGConformer", "type": "Task-specific", "score": 27.7},
        {"rank": 7, "model": "Handcrafted", "type": "Handcrafted", "score": 25.8},
        {"rank": 8, "model": "ShallowFBCSPNet", "type": "Task-specific", "score": 25.6},
        {"rank": 9, "model": "BrainOmni", "type": "FM (EEG/MEG)", "score": 25.0},
        {"rank": 10, "model": "BDTCN", "type": "Task-specific", "score": 19.2},
    ],
    "ieeg": [
        {"rank": 1, "model": "Universal Brain Model (Large)", "type": "FM (5 devices)", "score": 43.5},
        {"rank": 2, "model": "PopT", "type": "FM (iEEG)", "score": 32.3},
        {"rank": 3, "model": "DIVER-1", "type": "FM (EEG/iEEG)", "score": 30.0},
        {"rank": 4, "model": "BrainBERT", "type": "FM (iEEG)", "score": 29.6},
        {"rank": 5, "model": "EEGConformer", "type": "Task-specific", "score": 25.0},
        {"rank": 6, "model": "BaRISTA", "type": "FM (iEEG)", "score": 24.9},
        {"rank": 7, "model": "ATCNet", "type": "Task-specific", "score": 24.6},
        {"rank": 8, "model": "CTNet", "type": "Task-specific", "score": 23.7},
        {"rank": 9, "model": "EpiNT", "type": "FM (iEEG)", "score": 23.5},
        {"rank": 10, "model": "Du-IN", "type": "FM (iEEG)", "score": 23.4},
    ],
    "fmri": [
        {"rank": 1, "model": "Universal Brain Model (Large)", "type": "FM (5 devices)", "score": 52.9},
        {"rank": 2, "model": "CortexMAE-F", "type": "FM (fMRI)", "score": 50.5},
        {"rank": 3, "model": "CortexMAE-P", "type": "FM (fMRI)", "score": 49.0},
        {"rank": 4, "model": "CortexMAE-V", "type": "FM (fMRI)", "score": 49.0},
        {"rank": 5, "model": "CortexMAE-ReadyNeuro", "type": "FM (fMRI)", "score": 46.1},
        {"rank": 6, "model": "MS-SiT", "type": "Task-specific", "score": 45.2},
        {"rank": 7, "model": "FmriMlp", "type": "Task-specific", "score": 44.6},
        {"rank": 8, "model": "BrainHarmonix-F", "type": "FM (fMRI)", "score": 44.5},
        {"rank": 9, "model": "Brain-Semantoks", "type": "FM (fMRI)", "score": 43.9},
        {"rank": 10, "model": "FmriLinear / Identity", "type": "Task-specific", "score": 39.9},
    ],
    "fnirs": [
        {"rank": 1, "model": "Universal Brain Model (Large)", "type": "FM (5 devices)", "score": 36.1},
        {"rank": 2, "model": "GeoNIRS", "type": "FM (fNIRS)", "score": 30.3},
        {"rank": 3, "model": "MtReNIRS", "type": "FM (fNIRS)", "score": 30.2},
        {"rank": 4, "model": "Jung-MAE", "type": "FM (fNIRS)", "score": 26.8},
        {"rank": 5, "model": "fNIRS-T", "type": "Task-specific", "score": 25.6},
        {"rank": 6, "model": "fNIRS-CNN1D", "type": "Task-specific", "score": 25.5},
        {"rank": 7, "model": "Handcrafted", "type": "Handcrafted", "score": 25.1},
        {"rank": 8, "model": "EEGNet", "type": "Task-specific", "score": 23.9},
        {"rank": 9, "model": "fNIRS-PreT", "type": "FM (fNIRS)", "score": 23.7},
        {"rank": 10, "model": "fNIRSNet", "type": "Task-specific", "score": 23.4},
    ],
}

MODALITY_META: dict[str, dict[str, Any]] = {
    "eeg": {
        "label": "EEG",
        "full_name": "Scalp Electroencephalography",
        "materialization_id": "neuralbench_eeg",
        "sampling_hz": 120,
        "band_hz": "0.1–75 Hz",
        "spatial_kernel_mm": 45,
        "resolution_rule": "6 mm cortex · 3 mm skull · 8 mm subcortex",
        "operator": "Skull-smoothed volume-conduction inverse + 5-band FFT + E/I substrate",
        "color": "#4f86c6",
    },
    "meg": {
        "label": "MEG",
        "full_name": "Magnetoencephalography",
        "materialization_id": "neuralbench_meg",
        "sampling_hz": 120,
        "band_hz": "0.1–75 Hz",
        "spatial_kernel_mm": 30,
        "resolution_rule": "4 mm sulcal cortex · 6 mm head · 8 mm subcortex",
        "operator": "Magnetically-transparent inverse + coil orientation + E/I substrate",
        "color": "#3c9d74",
    },
    "ieeg": {
        "label": "iEEG",
        "full_name": "Intracranial EEG (sEEG / ECoG / DBS)",
        "materialization_id": "neuralbench_ieeg",
        "sampling_hz": 512,
        "band_hz": "0.1–200 Hz",
        "spatial_kernel_mm": 12,
        "resolution_rule": "1 mm near contacts · 5 mm cortex · 8 mm global",
        "operator": "Local 12 mm LFP inverse + high-gamma (70–150 Hz) + E/I substrate",
        "color": "#7b63b8",
    },
    "fmri": {
        "label": "fMRI",
        "full_name": "Functional MRI (BOLD)",
        "materialization_id": "neuralbench_fmri",
        "sampling_hz": 1,
        "band_hz": "0.0–0.25 Hz",
        "spatial_kernel_mm": 15,
        "resolution_rule": "2 mm cortical surface · 3 mm subcortical volume",
        "operator": "84-parcel spatial projection + inverse-HRF deconvolution + E/I substrate",
        "color": "#c95a88",
    },
    "fnirs": {
        "label": "fNIRS",
        "full_name": "Functional Near-Infrared Spectroscopy",
        "materialization_id": "neuralbench_fnirs",
        "sampling_hz": 5,
        "band_hz": "0.01–0.5 Hz",
        "spatial_kernel_mm": 25,
        "resolution_rule": "1 mm scalp/skull · 5 mm gyral crowns · 10 mm default",
        "operator": "Diffuse optical banana-kernel (HbO/HbR mean/slope) + E/I substrate",
        "color": "#d4843e",
    },
}


def build_summary(out_dir: Path, pretrain_meta: Path | None = None) -> dict[str, Any]:
    modalities_out: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    param_summary: dict[str, int] = {}

    for mod in MODALITIES:
        p = out_dir / f"neuralbench_{mod}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        if data.get("ibm1_parameters") and not param_summary:
            param_summary = data["ibm1_parameters"]

        recs = data.get("records", [])
        all_records.extend(recs)

        # Build concise model-level summary for this modality
        lb = {f"{x['model']}|{x['mode']}": x for x in data.get("leaderboard", [])}

        # Build task-level pivot table for easy inspection in JS/docs
        tasks_map: dict[str, dict[str, Any]] = {}
        for r in recs:
            t = r["task"]
            entry = tasks_map.setdefault(t, {
                "task": t,
                "category": r["category"],
                "metric": r["metric"],
                "perfect": r["perfect"],
                "models": {},
            })
            key = f"{r['model']}|{r['mode']}"
            entry["models"][key] = {
                "mean": round(float(r["mean"]), 4),
                "sem": round(float(r["sem"]), 4),
                "norm_score": r["norm_score"],
                "n_seeds": len(r.get("seeds", [])),
            }

        modalities_out[mod] = {
            **MODALITY_META[mod],
            "elapsed_s": data.get("elapsed_s", 0.0),
            "n_tasks_evaluated": len(tasks_map),
            "meta_published_frontier": META_PUBLISHED_FRONTIER[mod],
            "published_top10": NEURALBENCH_PUBLISHED_LEADERBOARD[mod],
            "leaderboard": data.get("leaderboard", []),
            "headline": {
                "ibm1_apft": lb.get("IBM-1 (Shared)|AP-FT", {}).get("neuralbench_score"),
                "ibm1_frozen": lb.get("IBM-1 (Shared)|Frozen-AP", {}).get("neuralbench_score"),
                "ibm1_nodyn": lb.get("IBM-1 (No-Dynamics)|AP-FT", {}).get("neuralbench_score"),
                "ibm1_scratch": lb.get("IBM-1 (Scratch)|AP-FT", {}).get("neuralbench_score"),
                "ubm_base_apft": lb.get("UniversalBrain-Base|AP-FT", {}).get("neuralbench_score"),
                "ubm_base_frozen": lb.get("UniversalBrain-Base|Frozen-AP", {}).get("neuralbench_score"),
                "classic": next(
                    (x["neuralbench_score"] for x in data.get("leaderboard", []) if x["mode"] == "task_specific"),
                    None,
                ),
                "classic_name": next(
                    (x["model"] for x in data.get("leaderboard", []) if x["mode"] == "task_specific"),
                    None,
                ),
                "rival_fm": next(
                    (
                        x["neuralbench_score"]
                        for x in data.get("leaderboard", [])
                        if x["mode"] == "AP-FT"
                        and not x["model"].startswith("IBM-1")
                        and not x["model"].startswith("UniversalBrain")
                    ),
                    None,
                ),
                "rival_fm_name": next(
                    (
                        x["model"]
                        for x in data.get("leaderboard", [])
                        if x["mode"] == "AP-FT"
                        and not x["model"].startswith("IBM-1")
                        and not x["model"].startswith("UniversalBrain")
                    ),
                    None,
                ),
            },
            "tasks": sorted(tasks_map.values(), key=lambda x: (x["category"], x["task"])),
        }

    # Overall cross-modality averages (mean across evaluated modalities)
    def _mean_key(k: str) -> float | None:
        vals = [
            m["headline"][k]
            for m in modalities_out.values()
            if m["headline"].get(k) is not None
        ]
        return round(float(statistics.mean(vals)), 2) if vals else None

    overall = {
        "n_modalities": len(modalities_out),
        "n_tasks_total": sum(m["n_tasks_evaluated"] for m in modalities_out.values()),
        "ibm1_apft_mean": _mean_key("ibm1_apft"),
        "ibm1_frozen_mean": _mean_key("ibm1_frozen"),
        "ibm1_nodyn_mean": _mean_key("ibm1_nodyn"),
        "ibm1_scratch_mean": _mean_key("ibm1_scratch"),
        "ubm_base_apft_mean": _mean_key("ubm_base_apft"),
        "ubm_base_frozen_mean": _mean_key("ubm_base_frozen"),
        "classic_mean": _mean_key("classic"),
        "meta_large_published_mean": round(
            float(statistics.mean([META_PUBLISHED_FRONTIER[m]["ubm_large"] for m in MODALITIES])), 2
        ),
    }

    pretrain_info = None
    if pretrain_meta is not None and pretrain_meta.exists():
        pretrain_info = json.loads(pretrain_meta.read_text())

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "benchmark": "NeuralBench v0.5.0 (Banville et al., 2026)",
            "scoring": "(score - dummy) / (perfect - dummy) * 100 (unclipped, exact NeuralBench category_summary formula), equal-weighted across task categories",
            "adaptation_headline": "AP-FT (3 epochs attentive probe, then full finetuning; AdamW + TwoPhaseCosine)",
            "adaptation_frozen": "Frozen-AP (frozen encoder + attentive probe)",
            "hardware": "2x NVIDIA Grace Blackwell GB10 (128 GB unified memory, CUDA 13.0)",
        },
        "ibm1_parameters": param_summary,
        "pretraining": pretrain_info,
        "overall": overall,
        "modalities": modalities_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "out")
    ap.add_argument("--pretrain-meta", type=Path, default=ROOT / "out" / "ibm1_neuralbench_shared.json")
    ap.add_argument("--summary-out", type=Path, default=ROOT / "out" / "neuralbench_summary.json")
    ap.add_argument("--site-out", type=Path, default=ROOT / "site" / "data" / "neuralbench.js")
    args = ap.parse_args()

    summary = build_summary(args.out_dir, args.pretrain_meta)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2))

    args.site_out.parent.mkdir(parents=True, exist_ok=True)
    js = (
        "// Auto-generated by scripts/export_site_neuralbench.py — do not hand-edit.\n"
        f"window.IBM_NEURALBENCH = {json.dumps(summary, separators=(',', ':'))};\n"
    )
    args.site_out.write_text(js)
    print(f"Wrote {args.summary_out} and {args.site_out} ({summary['overall']['n_modalities']} modalities, {summary['overall']['n_tasks_total']} tasks)")


if __name__ == "__main__":
    main()
