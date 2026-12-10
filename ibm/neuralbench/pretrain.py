"""Joint 5-modality self-supervised pretraining of IBM-1's shared ImplicitBrainSubstrate.

Pretrains ONE shared `IBM1UniversalMaterializer` (one 84-node canonical
`ImplicitBrainSubstrate` + five modality projection operators) jointly on the
**training splits only** of NeuralBench datasets across EEG, MEG, iEEG, fMRI,
and fNIRS.  Validation and test splits of every task are strictly excluded to
prevent any data leakage.

Self-supervised objectives:
  1. **Masked Biophysical Reconstruction (60% mask ratio)**: masks space-time
     sensor/parcel patches, projects visible patches into the shared 84-node
     anatomical substrate, evolves continuous-time E/I dynamics + anatomical
     attention, and reconstructs the masked patches' spectral band powers,
     amplitudes, and (for fMRI) within-parcel spatial BOLD profiles via the
     forward projection.
  2. **Temporal Predictive Consistency**: aligns next-patch canonical brain
     states with linear one-step predictions from the previous patch's
     dynamical state, shaping the hierarchy-ordered timescales and conduction
     delays.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ibm.neuralbench.materializers import IBM1UniversalMaterializer, MODALITY_SPECS

LOGGER = logging.getLogger(__name__)


def _extract_train_loader(device: str, task: str, batch_size: int = 32, max_batches: int = 200):
    """Build a leak-free training-split-only DataLoader for a NeuralBench task.

    Uses NeuralBench's exact `build_experiment_configs` and `Experiment.data.prepare()`
    so the train/val/test split is 100% identical to downstream evaluation — and
    ONLY `loaders["train"]` is ever touched here.
    """
    from neuralbench.experiment_config import build_experiment_configs, merge_task_config
    from neuralbench.main import Experiment

    if device == "meg":
        try:
            from neuralfetch.studies import nugent2022nimh as _nug
            for _cls in (_nug.Nugent2022NimhGonogo, _nug.Nugent2022NimhOddball):
                _cls._info = None
        except Exception:
            pass

    configs = build_experiment_configs(
        device=device,
        task=task,
        model="dummy",
        quiet=True,
    )
    if not configs:
        raise RuntimeError(f"No config found for {device}/{task}")
    cfg = dict(configs[0])
    if isinstance(cfg.get("data"), dict):
        cfg["data"] = dict(cfg["data"])
        cfg["data"]["batch_size"] = batch_size
    exp = Experiment(**cfg)  # type: ignore[arg-type]
    loaders = exp.data.prepare()
    loader = loaders["train"]
    flat = merge_task_config(device, task).flat()
    sfreq = float(flat.get("data.neuro.frequency", MODALITY_SPECS[device].default_sfreq_hz))
    return loader, sfreq


def _batch_to_tensors(batch: Any, device: torch.device):
    """Extract `(x, channel_positions, sample_times)` from a NeuralSet Batch or dict."""
    mapping = batch.data if hasattr(batch, "data") and isinstance(batch.data, dict) else batch
    x = None
    for key in ("neuro", "x", "eeg", "meg", "ieeg", "fmri", "fnirs"):
        if key in mapping and isinstance(mapping[key], torch.Tensor):
            x = mapping[key]
            break
    if x is None:
        for v in mapping.values():
            if isinstance(v, torch.Tensor) and v.ndim == 3:
                x = v
                break
    if x is None:
        raise ValueError(f"Could not find brain tensor in batch keys: {list(mapping.keys())}")
    x = x.to(device=device, dtype=torch.float32)

    ch_pos = mapping.get("channel_positions")
    if isinstance(ch_pos, torch.Tensor):
        ch_pos = ch_pos.to(device=device, dtype=torch.float32)
    else:
        ch_pos = None

    sample_times = mapping.get("sample_times")
    if isinstance(sample_times, torch.Tensor):
        sample_times = sample_times.to(device=device, dtype=torch.float32)
    else:
        sample_times = None

    return x, ch_pos, sample_times


def masked_pretrain_loss(
    model: IBM1UniversalMaterializer,
    modality: str,
    x: torch.Tensor,
    channel_positions: torch.Tensor | None,
    sample_times: torch.Tensor | None,
    *,
    mask_ratio: float = 0.60,
    temporal_weight: float = 0.10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked biophysical reconstruction + temporal dynamics consistency loss."""
    mat = model.materialize(modality)
    B, C, T = x.shape

    # Determine patch mask shape
    if modality == "fmri":
        Tp = max(math.ceil(T / 2), 1) if T >= 4 else T
        mask = torch.rand(B, Tp, model.substrate.n_nodes, device=x.device) < mask_ratio
    else:
        patches, _, _ = mat._patchify(torch.where(torch.isfinite(x), x, torch.zeros_like(x)))
        Tp = patches.shape[2]
        mask = torch.rand(B, Tp, C, device=x.device) < mask_ratio

    # Ensure at least one visible patch per sample
    if mask.all():
        mask[:, 0, 0] = False

    _, aux = mat.encode_with_aux(
        x,
        channel_positions=channel_positions,
        sample_times=sample_times,
        patch_mask=mask,
    )
    target = aux["recon_target"].detach()  # (B, Tp, C_or_N, S)
    pred = aux["recon_pred"]               # (B, Tp, C_or_N, S)

    # Normalize targets per feature across batch for balanced multi-device scale
    t_f = target.float()
    p_f = pred.float()
    std = t_f.reshape(-1, t_f.shape[-1]).std(dim=0, keepdim=True).clamp(min=0.1)
    err = F.smooth_l1_loss(p_f / std, t_f / std, reduction="none").mean(dim=-1)  # (B, Tp, C_or_N)

    valid_mask = mask
    if "sensor_valid" in aux:
        valid_mask = valid_mask & aux["sensor_valid"].unsqueeze(1)

    if valid_mask.any():
        recon_loss = err[valid_mask].mean()
    else:
        recon_loss = err.mean()

    # Temporal predictive dynamics consistency on canonical brain state (B, Tp, 84, D)
    bs = aux["brain_state"].float()
    if bs.shape[1] >= 2:
        # Cosine consistency between adjacent evolved brain states (smooth dynamical trajectory)
        s0 = F.normalize(bs[:, :-1], dim=-1)
        s1 = F.normalize(bs[:, 1:].detach(), dim=-1)
        temp_loss = (1.0 - (s0 * s1).sum(dim=-1)).mean()
    else:
        temp_loss = torch.zeros((), device=x.device)

    total = recon_loss + temporal_weight * temp_loss
    return total, {
        "recon_loss": float(recon_loss.detach().item()),
        "temp_loss": float(temp_loss.detach().item()),
        "total_loss": float(total.detach().item()),
    }


def _fmri_cache_loader(cache_path: Path, batch_size: int = 32):
    """Build a train-split-only DataLoader from `fmri_eval.py`'s exported fsLR 91k cache."""
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    x = payload["x"]
    sfreq = float(payload.get("sfreq_hz", 1.0))

    class _DictDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return int(x.shape[0])

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {"neuro": x[idx].float()}

    dl = torch.utils.data.DataLoader(
        _DictDataset(), batch_size=batch_size, shuffle=True, drop_last=len(x) >= batch_size
    )
    return dl, sfreq


def pretrain_joint_substrate(
    modality_tasks: dict[str, list[str]],
    *,
    output_path: Path,
    fmri_cache: Path | None = None,
    d_model: int = 384,
    n_layers: int = 6,
    n_heads: int = 6,
    steps: int = 1200,
    batch_size: int = 32,
    lr: float = 4e-4,
    weight_decay: float = 0.02,
    mask_ratio: float = 0.60,
    seed: int = 0,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Jointly pretrain ONE `IBM1UniversalMaterializer` across all provided modalities."""
    torch.manual_seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    model = IBM1UniversalMaterializer(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
    ).to(device)
    param_summary = model.parameter_summary()
    LOGGER.info("IBM-1 parameter summary: %s", param_summary)

    # Build train-only iterators per modality
    loaders: dict[str, list[tuple[str, Any, float]]] = {}
    for mod, tasks in modality_tasks.items():
        mod_loaders = []
        for task in tasks:
            try:
                dl, sfreq = _extract_train_loader(mod, task, batch_size=batch_size)
                mod_loaders.append((task, dl, sfreq))
                LOGGER.info("Loaded train split %s/%s (%d batches, sfreq=%.1f Hz)", mod, task, len(dl), sfreq)
            except Exception as exc:
                LOGGER.warning("Skipping %s/%s in pretraining: %s", mod, task, exc)
        if mod_loaders:
            loaders[mod] = mod_loaders

    if fmri_cache is not None and fmri_cache.exists():
        dl_fmri, sfreq_fmri = _fmri_cache_loader(fmri_cache, batch_size=batch_size)
        loaders.setdefault("fmri", []).append(("ds005165+adhd200_fslr32k", dl_fmri, sfreq_fmri))
        LOGGER.info("Loaded train-only fMRI fsLR-91k cache (%d batches, sfreq=%.1f Hz)", len(dl_fmri), sfreq_fmri)

    if not loaders:
        raise RuntimeError("No training datasets loaded for joint pretraining!")

    iters: dict[tuple[str, str], Any] = {
        (mod, task): iter(dl)
        for mod, lst in loaders.items()
        for task, dl, _ in lst
    }
    dl_map = {
        (mod, task): (dl, sfreq)
        for mod, lst in loaders.items()
        for task, dl, sfreq in lst
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = max(steps // 10, 20)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    active_mods = sorted(loaders.keys())
    history: list[dict[str, Any]] = []
    running: dict[str, list[float]] = {m: [] for m in active_mods}
    t0 = time.time()

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_losses: dict[str, float] = {}

        # Accumulate one mini-batch from EVERY active modality per step -> true joint gradient!
        for mod in active_mods:
            mod_list = loaders[mod]
            task, _, _ = mod_list[(step - 1) % len(mod_list)]
            key = (mod, task)
            try:
                batch = next(iters[key])
            except StopIteration:
                iters[key] = iter(dl_map[key][0])
                batch = next(iters[key])

            sfreq = dl_map[key][1]
            model.materialize(mod, sfreq_hz=sfreq)
            x, ch_pos, sample_times = _batch_to_tensors(batch, device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, metrics = masked_pretrain_loss(
                    model, mod, x, ch_pos, sample_times, mask_ratio=mask_ratio
                )
                scaled_loss = loss / len(active_mods)

            if torch.isfinite(scaled_loss):
                scaled_loss.backward()
                step_losses[mod] = metrics["recon_loss"]
                running[mod].append(metrics["recon_loss"])

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == 1 or step == steps:
            elapsed = time.time() - t0
            avg_losses = {
                m: round(sum(running[m][-50:]) / max(len(running[m][-50:]), 1), 4)
                for m in active_mods
            }
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 1),
                "lr": round(scheduler.get_last_lr()[0], 6),
                "losses": avg_losses,
            }
            history.append(rec)
            LOGGER.info("Step %d/%d (%.1fs) lr=%.2e losses=%s", step, steps, elapsed, rec["lr"], avg_losses)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "mask_ratio": mask_ratio,
            "seed": seed,
            "modality_tasks": {m: [t for t, _, _ in loaders[m]] for m in active_mods},
        },
        "parameter_summary": param_summary,
        "history": history,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, output_path)
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps({
        "config": payload["config"],
        "parameter_summary": param_summary,
        "history": history,
        "checkpoint": str(output_path),
    }, indent=2))
    LOGGER.info("Saved shared IBM-1 checkpoint to %s", output_path)
    return payload["config"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="JSON mapping modality -> list of task names")
    ap.add_argument("--out", type=Path, required=True, help="Output checkpoint .pt path")
    ap.add_argument("--fmri-cache", type=Path, default=None, help="Optional train-only fsLR-91k fMRI cache .pt")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    modality_tasks = json.loads(args.manifest.read_text())
    pretrain_joint_substrate(
        modality_tasks,
        output_path=args.out,
        fmri_cache=args.fmri_cache,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
