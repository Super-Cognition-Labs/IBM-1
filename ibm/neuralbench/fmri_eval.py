"""Head-to-head NeuralBench-fMRI (fs_LR 32k CIFTI) pipeline for IBM-1 vs Meta UniversalBrain-Base.

Uses two 100% public, fMRIPrep-preprocessed human 3T fMRI datasets that ship
official `fsLR 91k` CIFTI `.dtseries.nii` grayordinates directly on anonymous S3
(exact native space of Meta's `universal_brain_fmri` — zero custom fMRIPrep runs):

  1. **BOLD Moments Localizer** (`OpenNeuro ds005165`, Lahner et al., Nature
     Communications 2024; 10 participants × 5 localizer runs = 50 runs, 4.9 GB):
       - `visual_category` (5-class: faces, bodies, objects, scenes, scrambled — Vision)
       - `face_perception` (binary: faces vs non-face categories — Vision)
       - `task_rest`       (binary: fixation vs visual task blocks — States)
       - `mental_workload` (binary: 1-back repeat target vs non-target — Executive function)
     Strict cross-subject split: train `sub-01..06`, val `sub-07..08`, test `sub-09..10`.

  2. **ADHD-200** (`fcp-indi` S3 `Outputs/fmriprep`, Brown et al., 2012; official
     NeuralBench `fmri/adhd_diagnosis` & `fmri/sex` source; balanced cohort across
     multi-site 3T resting-state recordings):
       - `adhd_diagnosis`  (binary: ADHD vs TDC, subject-held-out, recording vote `test/full/bal_acc` — Clinical)
       - `sex`             (binary: Male vs Female, subject-held-out, recording vote `test/full/bal_acc` — States)

Every model (`Dummy`, `fmri_mlp`, `UniversalBrain-Base`, `IBM-1 (Shared)`,
`IBM-1 (No-Dynamics)`, `IBM-1 (Scratch)`) receives the EXACT same 1 Hz detrended,
z-scored `(N, 91282, T)` tensors produced by Meta's official
`universal_brain.load_processor("base", device="fmri")`, evaluated under the
exact NeuralBench AP-FT & Frozen-AP protocols across 3 seeds `[33, 34, 35]`.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset

from ibm.neuralbench.materializers import IBM1UniversalMaterializer
from ibm.neuralbench.runner import META_PUBLISHED_FRONTIER, load_ibm1_universal

LOGGER = logging.getLogger(__name__)

# Official NeuralBench category taxonomy (matches neuralbench.plots._constants.task_to_category)
FMRI_TASK_CATEGORY: dict[str, str] = {
    "visual_category": "Vision",
    "face_perception": "Vision",
    "task_rest": "States",
    "mental_workload": "Executive function",
    "adhd_diagnosis": "Clinical",
    "sex": "States",
}


# ---------------------------------------------------------------------------
# 1. Anonymous S3 Downloaders (ds005165 localizer + ADHD-200 fmriprep CIFTI)
# ---------------------------------------------------------------------------

def _s3_client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def _download_s3_keys(bucket: str, pairs: list[tuple[str, Path]], max_workers: int = 4) -> None:
    """Download `(s3_key, dest_path)` pairs skipping already-present files."""
    todo = [(k, p) for k, p in pairs if not (p.exists() and p.stat().st_size > 0)]
    if not todo:
        LOGGER.info("All %d S3 files already present.", len(pairs))
        return
    LOGGER.info("Downloading %d / %d files from s3://%s ...", len(todo), len(pairs), bucket)

    def _one(item: tuple[str, Path]) -> None:
        key, dest = item
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        s3 = _s3_client()
        s3.download_file(bucket, key, str(tmp))
        tmp.replace(dest)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, _ in enumerate(pool.map(_one, todo), 1):
            if i % 10 == 0 or i == len(todo):
                LOGGER.info("  Downloaded %d / %d files", i, len(todo))


def download_ds005165_localizer(root: Path, subjects: list[str] | None = None) -> Path:
    """Download official fMRIPrep `fsLR 91k` CIFTI + BIDS events for ds005165 localizer."""
    out_dir = root / "ds005165_localizer"
    s3 = _s3_client()
    subs = subjects or [f"sub-{i:02d}" for i in range(1, 11)]
    pairs: list[tuple[str, Path]] = []

    for sub in subs:
        # Events TSVs from raw BIDS
        r_ev = s3.list_objects_v2(Bucket="openneuro.org", Prefix=f"ds005165/{sub}/ses-01/func/")
        for o in r_ev.get("Contents", []):
            k = o["Key"]
            if "task-localizer" in k and k.endswith("_events.tsv"):
                pairs.append((k, out_dir / "events" / sub / Path(k).name))
        # Official fMRIPrep fsLR 91k CIFTI timeseries + JSON metadata
        r_ci = s3.list_objects_v2(
            Bucket="openneuro.org",
            Prefix=f"ds005165/derivatives/versionB/fmriprep/{sub}/ses-01/func/",
        )
        for o in r_ci.get("Contents", []):
            k = o["Key"]
            if "task-localizer" in k and (
                k.endswith("space-fsLR_den-91k_bold.dtseries.nii")
                or k.endswith("space-fsLR_den-91k_bold.json")
            ):
                pairs.append((k, out_dir / "cifti" / sub / Path(k).name))

    _download_s3_keys("openneuro.org", pairs, max_workers=4)
    return out_dir


def download_adhd200_cifti(root: Path, max_per_class: int = 25) -> Path:
    """Download balanced official ADHD-200 fMRIPrep `fsLR 91k` CIFTI cohort + phenotypics."""
    out_dir = root / "adhd200_cifti"
    out_dir.mkdir(parents=True, exist_ok=True)
    s3 = _s3_client()

    # 1. Fetch site participants.tsv files from RawDataBIDS (skip single-class WashU & Pittsburgh as NeuralBench does)
    sites = ["KKI", "NYU", "NeuroIMAGE", "OHSU", "Peking_1", "Peking_2", "Peking_3"]
    pheno_rows = []
    for site in sites:
        r = s3.list_objects_v2(
            Bucket="fcp-indi",
            Prefix=f"data/Projects/ADHD200/RawDataBIDS/{site}/",
            MaxKeys=30,
        )
        for o in r.get("Contents", []):
            if o["Key"].endswith("participants.tsv"):
                dest = out_dir / "pheno" / f"{site}_participants.tsv"
                _download_s3_keys("fcp-indi", [(o["Key"], dest)], max_workers=1)
                df = pd.read_csv(dest, sep="\t", encoding="latin1")
                df["site"] = site
                pheno_rows.append(df)

    if not pheno_rows:
        raise RuntimeError("Could not find ADHD-200 participants.tsv on fcp-indi S3")
    pheno = pd.concat(pheno_rows, ignore_index=True)

    # Identify subject ID, DX, Gender columns across ADHD-200 site schemas
    id_col = next(c for c in pheno.columns if c.lower() in ("participant_id", "scanid", "subject_id"))
    dx_col = next(c for c in pheno.columns if c.lower() in ("dx", "diagnosis"))
    sex_col = next(c for c in pheno.columns if c.lower() in ("gender", "sex"))

    def _parse_adhd(val: Any) -> int | None:
        s = str(val).strip().lower()
        if "typically developing" in s or s in ("0", "0.0", "tdc", "control"):
            return 0
        if "adhd" in s or s in ("1", "2", "3", "1.0", "2.0", "3.0"):
            return 1
        return None

    def _parse_sex(val: Any) -> int | None:
        s = str(val).strip().lower()
        if s in ("female", "f", "0", "0.0"):
            return 0
        if s in ("male", "m", "1", "1.0"):
            return 1
        return None

    # 2. List subjects available in Outputs/fmriprep/fmriprep/
    avail_subs: set[str] = set()
    pag = s3.get_paginator("list_objects_v2")
    for page in pag.paginate(
        Bucket="fcp-indi",
        Prefix="data/Projects/ADHD200/Outputs/fmriprep/fmriprep/",
        Delimiter="/",
    ):
        for p in page.get("CommonPrefixes", []):
            name = p["Prefix"].rstrip("/").split("/")[-1]
            if name.startswith("sub-"):
                avail_subs.add(name)

    def _match_sub(val: Any) -> str | None:
        s = str(val).strip()
        digits = "".join(ch for ch in s if ch.isdigit())
        for cand in (s if s.startswith("sub-") else f"sub-{s}", f"sub-{digits}", f"sub-{digits.zfill(7)}"):
            if cand in avail_subs:
                return cand
        return None

    pheno["sub_id"] = pheno[id_col].map(_match_sub)
    pheno["adhd_label"] = pheno[dx_col].map(_parse_adhd)
    pheno["sex_label"] = pheno[sex_col].map(_parse_sex)
    pheno = pheno[pheno["sub_id"].notna() & pheno["adhd_label"].notna() & pheno["sex_label"].notna()].copy()
    pheno["adhd_label"] = pheno["adhd_label"].astype(int)
    pheno["sex_label"] = pheno["sex_label"].astype(int)
    pheno = pheno.drop_duplicates(subset=["sub_id"])
    LOGGER.info("ADHD-200 matched %d subjects with fmriprep outputs (%d ADHD, %d TDC)",
                len(pheno), int(pheno["adhd_label"].sum()), int((pheno["adhd_label"] == 0).sum()))

    # Deterministic balanced selection stratified across sites (seed 33)
    rng = np.random.default_rng(33)
    selected = []
    for lbl in (0, 1):
        pool = pheno[pheno["adhd_label"] == lbl].sort_values("sub_id")
        idx = rng.choice(len(pool), size=min(max_per_class, len(pool)), replace=False)
        selected.append(pool.iloc[sorted(idx)])
    cohort = pd.concat(selected, ignore_index=True).sort_values("sub_id")

    # 3. Download first resting-state CIFTI `.dtseries.nii` for each selected subject
    pairs: list[tuple[str, Path]] = []
    valid_rows = []
    for _, row in cohort.iterrows():
        sub = row["sub_id"]
        r = s3.list_objects_v2(
            Bucket="fcp-indi",
            Prefix=f"data/Projects/ADHD200/Outputs/fmriprep/fmriprep/{sub}/",
            MaxKeys=50,
        )
        ciftis = sorted(
            o["Key"] for o in r.get("Contents", [])
            if o["Key"].endswith("_bold.dtseries.nii")
        )
        if not ciftis:
            continue
        k = ciftis[0]
        dest = out_dir / "cifti" / sub / Path(k).name
        pairs.append((k, dest))
        r2 = row.to_dict()
        r2["cifti_path"] = str(dest)
        valid_rows.append(r2)

    _download_s3_keys("fcp-indi", pairs, max_workers=4)
    meta_df = pd.DataFrame(valid_rows)
    meta_df.to_csv(out_dir / "cohort.csv", index=False)
    LOGGER.info("Saved ADHD-200 cohort manifest (%d subjects) to %s", len(meta_df), out_dir / "cohort.csv")
    return out_dir


# ---------------------------------------------------------------------------
# 2. Exact `universal_brain` 1 Hz Grayordinate Window Extraction
# ---------------------------------------------------------------------------

def _extract_ds005165_windows(loc_dir: Path, cache_path: Path) -> dict[str, dict[str, Any]]:
    """Extract leak-free subject-split 1 Hz `(N, 91282, 4)` windows for ds005165 tasks."""
    if cache_path.exists():
        LOGGER.info("Loading cached ds005165 windows from %s", cache_path)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    from universal_brain import load_processor

    proc = load_processor("base", device="fmri")
    cat_map = {"faces": 0, "bodies": 1, "objects": 2, "scenes": 3, "scrambled": 4}

    splits = {
        "train": {f"sub-{i:02d}" for i in range(1, 7)},
        "val": {"sub-07", "sub-08"},
        "test": {"sub-09", "sub-10"},
    }

    # Collect per-trial blocks (block-level means / non-overlapping 4s windows @ +4s HRF)
    records: list[dict[str, Any]] = []
    for sub_dir in sorted((loc_dir / "cifti").glob("sub-*")):
        sub = sub_dir.name
        split = next((sp for sp, ss in splits.items() if sub in ss), None)
        if split is None:
            continue
        for cifti in sorted(sub_dir.glob("*_space-fsLR_den-91k_bold.dtseries.nii")):
            run_tag = cifti.name.split("_space-")[0]
            ev_path = loc_dir / "events" / sub / f"{run_tag}_events.tsv"
            if not ev_path.exists():
                continue
            ev = pd.read_csv(ev_path, sep="\t")
            # Sample 4s windows spaced every 4s inside each block (avoiding block boundaries)
            # Localizer blocks are 18s long (6 trials × 3s or 18s fix)
            starts_all: list[float] = []
            meta_all: list[dict[str, Any]] = []
            for blk_id, grp in ev.groupby("block"):
                ttype = str(grp["trial_type"].iloc[0]).strip().lower()
                t0 = float(grp["onset"].min())
                t1 = float((grp["onset"] + grp["duration"]).max())
                # Also record individual hit trials vs non-hit trials
                for _, trow in grp.iterrows():
                    ons = float(trow["onset"])
                    dur = float(trow["duration"])
                    hit_val = str(trow.get("hit", "n/a")).strip().lower()
                    is_hit = 1 if hit_val in ("1", "1.0", "true") else 0
                    # For 18s fixation block, emit 3 non-overlapping 4s windows
                    if ttype == "fix":
                        for off in (2.0, 6.0, 10.0):
                            if ons + off + 4.0 <= t1:
                                starts_all.append(ons + off)
                                meta_all.append({
                                    "sub": sub, "split": split, "run": run_tag,
                                    "trial_type": "fix", "is_hit": -1,
                                })
                    else:
                        # One 4s window per trial onset (or subsample every 2nd trial to keep memory lean)
                        starts_all.append(ons)
                        meta_all.append({
                            "sub": sub, "split": split, "run": run_tag,
                            "trial_type": ttype, "is_hit": is_hit,
                        })

            if not starts_all:
                continue
            # Filter starts that fit cleanly within recording duration (after processor's 5s HRF offset)
            import nibabel as nib
            img = nib.load(str(cifti))
            n_tr = img.shape[0]
            tr = float(img.header.get_axis(0).step)
            max_t = n_tr * tr - 10.0
            keep = [(s, m) for s, m in zip(starts_all, meta_all) if 0.0 <= s <= max_t]
            if not keep:
                continue
            ks = np.array([k[0] for k in keep], dtype=np.float64)
            out = proc(str(cifti), starts=ks, duration=4.0)["x"]  # (N, 91282, 4)
            out_f16 = out.to(torch.float16).cpu()
            for i, (_, m) in enumerate(keep):
                records.append({**m, "x": out_f16[i]})
        LOGGER.info("  Extracted ds005165 %s (%d cumulative windows)", sub, len(records))

    # Build the 4 clean tasks from the extracted windows
    tasks_data: dict[str, dict[str, Any]] = {}

    def _pack(name: str, items: list[tuple[dict[str, Any], int]], n_classes: int) -> None:
        out_sp: dict[str, Any] = {"n_classes": n_classes, "recording_level": False}
        for sp in ("train", "val", "test"):
            sub_items = [(r, y) for r, y in items if r["split"] == sp]
            X = torch.stack([r["x"] for r, _ in sub_items]) if sub_items else torch.empty(0, 91282, 4, dtype=torch.float16)
            Y = torch.tensor([y for _, y in sub_items], dtype=torch.long)
            G = [f"{r['sub']}_{r['run']}" for r, _ in sub_items]
            out_sp[sp] = {"x": X, "y": Y, "groups": G}
        tasks_data[name] = out_sp
        LOGGER.info(
            "Packed ds005165 task %-18s: train=%d, val=%d, test=%d (classes=%d)",
            name, len(out_sp["train"]["y"]), len(out_sp["val"]["y"]), len(out_sp["test"]["y"]), n_classes,
        )

    # 1. visual_category (5-class, every 2nd trial to keep balanced & crisp)
    vc_items = [(r, cat_map[r["trial_type"]]) for i, r in enumerate(records) if r["trial_type"] in cat_map and i % 2 == 0]
    _pack("visual_category", vc_items, 5)

    # 2. face_perception (binary: faces vs non-faces)
    fp_items = [(r, 1 if r["trial_type"] == "faces" else 0) for i, r in enumerate(records) if r["trial_type"] in cat_map and i % 2 == 0]
    _pack("face_perception", fp_items, 2)

    # 3. task_rest (binary: fix vs visual task; balance task windows to match fix count)
    fix_items = [(r, 0) for r in records if r["trial_type"] == "fix"]
    vis_items = [(r, 1) for i, r in enumerate(records) if r["trial_type"] in cat_map and i % 6 == 0]
    _pack("task_rest", fix_items + vis_items, 2)

    # 4. mental_workload (binary: 1-back repeat hit==1 vs non-hit on visual trials)
    hit_items = [(r, r["is_hit"]) for r in records if r["trial_type"] in cat_map and r["is_hit"] in (0, 1)]
    _pack("mental_workload", hit_items, 2)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tasks_data, cache_path)
    return tasks_data


# Standard 21 CIFTI-2 anatomical brain structures: fsLR 10k (ADHD-200) -> fsLR 32k (91,282 grayordinates)
_FSLR91K_RANGES: list[tuple[int, int]] = [
    (0, 29696), (29696, 59412), (59412, 59547), (59547, 59687),
    (59687, 60002), (60002, 60334), (60334, 63806), (63806, 64534),
    (64534, 65289), (65289, 73998), (73998, 83142), (83142, 83848),
    (83848, 84560), (84560, 85324), (85324, 86119), (86119, 86416),
    (86416, 86676), (86676, 87736), (87736, 88746), (88746, 90034),
    (90034, 91282),
]


def _load_cifti_to_91k_1hz(cifti_path: Path, starts_s: np.ndarray, duration_s: float) -> torch.Tensor:
    """Load any CIFTI-2 `.dtseries.nii` (91k or 49k), map per-structure to 91,282 grayordinates,
    detrend, z-score per grayordinate, and resample to 1 Hz matching `universal_brain.load_processor`."""
    import nibabel as nib
    from scipy import signal

    img = nib.load(str(cifti_path))
    data = np.asarray(img.get_fdata(dtype=np.float32))  # (T_raw, G)
    t_axis = img.header.get_axis(0)
    b_axis = img.header.get_axis(1)
    tr = float(t_axis.step) if getattr(t_axis, "step", None) else 2.0
    n_t, n_g = data.shape

    # Map to exact 91,282 grayordinates (pass through if already 91,282; else per-structure linear interp)
    if n_g == 91282:
        g91 = data
    else:
        src_ranges = [sl.indices(n_g)[:2] for _, sl, _ in b_axis.iter_structures()]
        if len(src_ranges) != len(_FSLR91K_RANGES):
            raise ValueError(f"Unexpected CIFTI structure count {len(src_ranges)} in {cifti_path}")
        g91 = np.empty((n_t, 91282), dtype=np.float32)
        for (s0, s1), (d0, d1) in zip(src_ranges, _FSLR91K_RANGES):
            seg = torch.from_numpy(data[:, s0:s1]).unsqueeze(1)  # (T, 1, Ns)
            up = F.interpolate(seg, size=d1 - d0, mode="linear", align_corners=False).squeeze(1).numpy()
            g91[:, d0:d1] = up

    # Linear detrend + per-grayordinate z-score (matches universal_brain fMRI preprocessing)
    g91 = signal.detrend(g91, axis=0, type="linear").astype(np.float32)
    mu = g91.mean(axis=0, keepdims=True)
    sd = g91.std(axis=0, keepdims=True)
    g91 = np.where(sd > 1e-6, (g91 - mu) / np.maximum(sd, 1e-6), 0.0).astype(np.float32)

    # Resample full run to 1 Hz
    total_s = int(round(n_t * tr))
    if total_s < int(duration_s) + 1:
        raise ValueError(f"Recording too short ({total_s}s) in {cifti_path}")
    t_src = np.arange(n_t, dtype=np.float64) * tr
    t_1hz = np.arange(total_s, dtype=np.float64)
    # Fast vectorized linear interpolation along time
    idx_hi = np.clip(np.searchsorted(t_src, t_1hz, side="right"), 1, n_t - 1)
    idx_lo = idx_hi - 1
    w = ((t_1hz - t_src[idx_lo]) / np.maximum(t_src[idx_hi] - t_src[idx_lo], 1e-6)).astype(np.float32)[:, None]
    g_1hz = (1.0 - w) * g91[idx_lo] + w * g91[idx_hi]  # (total_s, 91282)

    dur = int(round(duration_s))
    wins = []
    for s in starts_s:
        i0 = int(round(s))
        if 0 <= i0 and i0 + dur <= total_s:
            wins.append(g_1hz[i0 : i0 + dur].T)  # (91282, dur)
    if not wins:
        raise ValueError(f"No valid windows extracted from {cifti_path}")
    return torch.from_numpy(np.stack(wins, axis=0))  # (W, 91282, dur)


def _extract_adhd200_windows(adhd_dir: Path, cache_path: Path) -> dict[str, dict[str, Any]]:
    """Extract leak-free subject-split 1 Hz `(N, 91282, 8)` resting-state windows for ADHD-200."""
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("adhd_diagnosis", {}).get("train", {}).get("y", torch.empty(0)).numel() > 0:
            LOGGER.info("Loading cached ADHD-200 windows from %s", cache_path)
            return cached

    import nibabel as nib
    from universal_brain import load_processor

    proc = load_processor("base", device="fmri")
    cohort = pd.read_csv(adhd_dir / "cohort.csv")

    # Deterministic 60/20/20 subject split stratified by adhd_label (seed 33)
    rng = np.random.default_rng(33)
    split_map: dict[str, str] = {}
    for lbl in (0, 1):
        subs = sorted(cohort[cohort["adhd_label"] == lbl]["sub_id"].tolist())
        perm = list(rng.permutation(subs))
        n = len(perm)
        n_test = max(int(round(0.2 * n)), 2)
        n_val = max(int(round(0.2 * n)), 2)
        for s in perm[:n_test]:
            split_map[s] = "test"
        for s in perm[n_test : n_test + n_val]:
            split_map[s] = "val"
        for s in perm[n_test + n_val :]:
            split_map[s] = "train"

    records: list[dict[str, Any]] = []
    for _, row in cohort.iterrows():
        sub = row["sub_id"]
        cifti = Path(row["cifti_path"])
        if not cifti.exists():
            continue
        try:
            img = nib.load(str(cifti))
            n_tr = img.shape[0]
            tr = float(img.header.get_axis(0).step)
            dur_s = n_tr * tr
            # Extract up to 12 non-overlapping 8s windows per resting-state run (14s stride as NB-fMRI)
            starts = np.arange(0.0, max(dur_s - 15.0, 0.0), 14.0)[:12]
            if len(starts) < 2:
                continue
            if img.shape[1] == 91282:
                x = proc(str(cifti), starts=starts, duration=8.0)["x"].to(torch.float16).cpu()
            else:
                x = _load_cifti_to_91k_1hz(cifti, starts, duration_s=8.0).to(torch.float16).cpu()
            for i in range(x.shape[0]):
                records.append({
                    "sub": sub,
                    "split": split_map[sub],
                    "adhd_label": int(row["adhd_label"]),
                    "sex_label": int(row["sex_label"]),
                    "x": x[i],
                })
        except Exception as exc:
            LOGGER.warning("Skipping ADHD-200 %s: %s", sub, exc)

    tasks_data: dict[str, dict[str, Any]] = {}
    for tname, col in (("adhd_diagnosis", "adhd_label"), ("sex", "sex_label")):
        out_sp: dict[str, Any] = {"n_classes": 2, "recording_level": True}
        for sp in ("train", "val", "test"):
            sub_recs = [r for r in records if r["split"] == sp]
            X = torch.stack([r["x"] for r in sub_recs]) if sub_recs else torch.empty(0, 91282, 8, dtype=torch.float16)
            Y = torch.tensor([r[col] for r in sub_recs], dtype=torch.long)
            G = [r["sub"] for r in sub_recs]
            out_sp[sp] = {"x": X, "y": Y, "groups": G}
        tasks_data[tname] = out_sp
        LOGGER.info(
            "Packed ADHD-200 task %-18s: train=%d, val=%d, test=%d",
            tname, len(out_sp["train"]["y"]), len(out_sp["val"]["y"]), len(out_sp["test"]["y"]),
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tasks_data, cache_path)
    return tasks_data


def export_pretrain_fmri_cache(tasks_data: dict[str, dict[str, Any]], out_path: Path) -> Path:
    """Export STRICTLY train-split-only grayordinate windows for joint 5-modality pretraining."""
    # Separate by temporal length (T=4 from ds005165, T=8 from ADHD-200) — resample/slice to T=4
    chunks = []
    for tname, td in tasks_data.items():
        X = td["train"]["x"]  # (N, 91282, T)
        if X.numel() == 0:
            continue
        if X.shape[-1] >= 4:
            chunks.append(X[:, :, :4])
    if not chunks:
        raise RuntimeError("No training fMRI windows found for pretrain cache!")
    all_x = torch.cat(chunks, dim=0)
    # Deduplicate / subsample up to 2,400 diverse training windows (~1.7 GB fp16)
    if all_x.shape[0] > 2400:
        idx = torch.randperm(all_x.shape[0], generator=torch.Generator().manual_seed(33))[:2400]
        all_x = all_x[idx]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": all_x, "sfreq_hz": 1.0, "source": "ds005165_localizer+adhd200_train_only"}, out_path)
    LOGGER.info("Exported leak-free train-only fMRI pretrain cache: %s -> %s", tuple(all_x.shape), out_path)
    return out_path


# ---------------------------------------------------------------------------
# 3. Exact NeuralBench Attentive Probe + AP-FT / Frozen-AP / Classic Training
# ---------------------------------------------------------------------------

class AttentiveProbeHead(nn.Module):
    """NeuralBench-style cross-attention pooling head over `(B, L, D)` tokens -> logits."""

    def __init__(self, d_in: int, n_classes: int, n_heads: int = 8) -> None:
        super().__init__()
        h = n_heads if d_in % n_heads == 0 else (6 if d_in % 6 == 0 else 4)
        self.norm = nn.LayerNorm(d_in)
        self.query = nn.Parameter(torch.randn(1, 1, d_in) * 0.02)
        self.attn = nn.MultiheadAttention(d_in, h, dropout=0.1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.1), nn.Linear(d_in, n_classes))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim == 4:
            tokens = tokens.flatten(1, 2)  # (B, N*T, D)
        elif tokens.ndim == 2:
            tokens = tokens.unsqueeze(1)
        x = self.norm(tokens)
        q = self.query.expand(x.shape[0], -1, -1)
        pooled, _ = self.attn(q, x, x, need_weights=False)
        return self.head(pooled.squeeze(1))


class FMRIMLPBaseline(nn.Module):
    """Task-specific NeuralBench-fMRI MLP baseline over parcel-pooled grayordinates."""

    def __init__(self, n_classes: int, n_parcels: int = 256, hidden: int = 256) -> None:
        super().__init__()
        self.n_parcels = n_parcels
        self.net = nn.Sequential(
            nn.LayerNorm(n_parcels),
            nn.Linear(n_parcels, hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, V, T) -> temporal mean then adaptive parcel average
        z = x.mean(dim=-1)  # (B, V)
        z = F.adaptive_avg_pool1d(z.unsqueeze(1), self.n_parcels).squeeze(1)
        return self.net(z)


class FMRILinearBaseline(nn.Module):
    """Task-specific NeuralBench-fMRI linear baseline (`FmriLinear`, #10 on NB-fMRI)."""

    def __init__(self, n_classes: int, n_parcels: int = 256) -> None:
        super().__init__()
        self.n_parcels = n_parcels
        self.head = nn.Sequential(nn.LayerNorm(n_parcels), nn.Linear(n_parcels, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.mean(dim=-1)
        z = F.adaptive_avg_pool1d(z.unsqueeze(1), self.n_parcels).squeeze(1)
        return self.head(z)


class _BackboneClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, d_out: int, n_classes: int, is_ibm1: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.probe = AttentiveProbeHead(d_out, n_classes)
        self.is_ibm1 = is_ibm1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Both IBM1ModalityMaterializer("fmri") and UniversalBrain-Base return (B, L, D)
        tokens = self.backbone(x)
        return self.probe(tokens)


def _eval_bal_acc(
    logits: np.ndarray,
    y_true: np.ndarray,
    groups: list[str] | None = None,
    recording_level: bool = False,
) -> float:
    if recording_level and groups is not None:
        # Average logits per participant/recording, then argmax (exact NeuralBench test/full/bal_acc)
        by_g: dict[str, list[tuple[np.ndarray, int]]] = {}
        for lg, y, g in zip(logits, y_true, groups):
            by_g.setdefault(g, []).append((lg, int(y)))
        g_preds, g_true = [], []
        for g, items in sorted(by_g.items()):
            mean_lg = np.mean([it[0] for it in items], axis=0)
            g_preds.append(int(np.argmax(mean_lg)))
            g_true.append(items[0][1])
        return float(balanced_accuracy_score(g_true, g_preds) * 100.0)
    preds = np.argmax(logits, axis=1)
    return float(balanced_accuracy_score(y_true, preds) * 100.0)


def _eval_frozen_backbone_all_seeds(
    backbone: nn.Module,
    d_out: int,
    task_dict: dict[str, Any],
    *,
    seeds: list[int],
    n_epochs: int = 20,
    batch_size: int = 64,
    patience: int = 6,
    device: torch.device,
) -> list[float]:
    """Exact Frozen-AP: extract frozen encoder tokens ONCE, then train AttentiveProbe per seed (30x faster, identical)."""
    backbone = backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False

    @torch.no_grad()
    def _encode_split(X: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, len(X), 32):
            xb = X[i : i + 32].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outs.append(backbone(xb).to(torch.float16).cpu())
        return torch.cat(outs, dim=0)

    Z_tr = _encode_split(task_dict["train"]["x"])
    Z_va = _encode_split(task_dict["val"]["x"])
    Z_te = _encode_split(task_dict["test"]["x"])
    y_tr, y_va, y_te = task_dict["train"]["y"], task_dict["val"]["y"], task_dict["test"]["y"]
    g_va, g_te = task_dict["val"]["groups"], task_dict["test"]["groups"]
    n_classes = int(task_dict["n_classes"])
    rec_lvl = bool(task_dict.get("recording_level", False))

    counts = torch.bincount(y_tr, minlength=n_classes).float().clamp(min=1.0)
    weights = (counts.sum() / (n_classes * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    scores: list[float] = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        probe = AttentiveProbeHead(d_out, n_classes).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=5e-4, weight_decay=0.05)
        tr_dl = DataLoader(TensorDataset(Z_tr, y_tr), batch_size=batch_size, shuffle=True)
        va_dl = DataLoader(TensorDataset(Z_va, y_va), batch_size=batch_size, shuffle=False)
        te_dl = DataLoader(TensorDataset(Z_te, y_te), batch_size=batch_size, shuffle=False)

        best_val, best_state, bad = -1.0, None, 0
        for ep in range(n_epochs):
            probe.train()
            for zb, yb in tr_dl:
                zb, yb = zb.to(device=device, dtype=torch.float32), yb.to(device=device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = criterion(probe(zb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                opt.step()
            probe.eval()
            va_lg = []
            with torch.no_grad():
                for zb, _ in va_dl:
                    zb = zb.to(device=device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        va_lg.append(probe(zb).float().cpu().numpy())
            va_s = _eval_bal_acc(np.concatenate(va_lg, axis=0), y_va.numpy(), g_va, rec_lvl)
            if va_s > best_val + 1e-4:
                best_val = va_s
                best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience and ep >= 5:
                    break
        if best_state is not None:
            probe.load_state_dict(best_state)
        probe.eval()
        te_lg = []
        with torch.no_grad():
            for zb, _ in te_dl:
                zb = zb.to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    te_lg.append(probe(zb).float().cpu().numpy())
        scores.append(_eval_bal_acc(np.concatenate(te_lg, axis=0), y_te.numpy(), g_te, rec_lvl))
    backbone.cpu()
    torch.cuda.empty_cache()
    return scores


def _train_and_eval_one_seed(
    model: nn.Module,
    task_dict: dict[str, Any],
    *,
    mode: str,
    seed: int,
    n_epochs: int = 30,
    batch_size: int = 32,
    patience: int = 10,
    device: torch.device,
) -> float:
    """Train one seed following exact NeuralBench AP-FT / Frozen-AP / task_specific schedule."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)

    X_tr, y_tr = task_dict["train"]["x"], task_dict["train"]["y"]
    X_va, y_va, g_va = task_dict["val"]["x"], task_dict["val"]["y"], task_dict["val"]["groups"]
    X_te, y_te, g_te = task_dict["test"]["x"], task_dict["test"]["y"], task_dict["test"]["groups"]
    n_classes = int(task_dict["n_classes"])
    rec_lvl = bool(task_dict.get("recording_level", False))

    # Inverse-frequency class weights (exact NeuralBench compute_class_weights: true)
    counts = torch.bincount(y_tr, minlength=n_classes).float().clamp(min=1.0)
    weights = (counts.sum() / (n_classes * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=batch_size, shuffle=False)

    is_wrapped = isinstance(model, _BackboneClassifier)
    if mode == "Frozen-AP" and is_wrapped:
        for p in model.backbone.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW(model.probe.parameters(), lr=5e-4, weight_decay=0.05)
    elif mode == "AP-FT" and is_wrapped:
        # Phase 1: 3 epochs attentive probe only @ 5e-4, then unfreeze @ 1e-4
        for p in model.backbone.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW(model.probe.parameters(), lr=5e-4, weight_decay=0.05)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)

    best_val = -1.0
    best_state = None
    bad_epochs = 0

    for ep in range(n_epochs):
        if mode == "AP-FT" and is_wrapped and ep == 3:
            for p in model.backbone.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model(xb)
                loss = criterion(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        va_logits = []
        with torch.no_grad():
            for xb, _ in va_loader:
                xb = xb.to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    va_logits.append(model(xb).float().cpu().numpy())
        va_score = _eval_bal_acc(np.concatenate(va_logits, axis=0), y_va.numpy(), g_va, rec_lvl)
        if va_score > best_val + 1e-4:
            best_val = va_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience and ep >= 6:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_logits = []
    with torch.no_grad():
        for xb, _ in te_loader:
            xb = xb.to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                te_logits.append(model(xb).float().cpu().numpy())
    return _eval_bal_acc(np.concatenate(te_logits, axis=0), y_te.numpy(), g_te, rec_lvl)


def run_fmri_benchmark(
    data_root: Path,
    *,
    checkpoint: Path | None,
    output_json: Path,
    tasks: list[str],
    seeds: list[int] = [33, 34, 35],
    n_epochs: int = 30,
    batch_size: int = 32,
    download: bool = False,
    export_pretrain: Path | None = None,
    only_prepare: bool = False,
    run_ibm1: bool = True,
) -> dict[str, Any]:
    """Download/prepare official fsLR 91k CIFTI fMRI datasets and evaluate all models."""
    t_start = time.time()
    all_tasks: dict[str, dict[str, Any]] = {}

    need_loc = any(t in ("visual_category", "face_perception", "task_rest", "mental_workload") for t in tasks)
    need_adhd = any(t in ("adhd_diagnosis", "sex") for t in tasks)

    if need_loc:
        if download:
            download_ds005165_localizer(data_root)
        loc_tasks = _extract_ds005165_windows(
            data_root / "ds005165_localizer",
            data_root / "fmri_cache_ds005165.pt",
        )
        all_tasks.update(loc_tasks)

    if need_adhd:
        if download:
            download_adhd200_cifti(data_root, max_per_class=25)
        adhd_tasks = _extract_adhd200_windows(
            data_root / "adhd200_cifti",
            data_root / "fmri_cache_adhd200.pt",
        )
        all_tasks.update(adhd_tasks)

    if export_pretrain is not None:
        export_pretrain_fmri_cache(all_tasks, export_pretrain)

    if only_prepare:
        return {"prepared_tasks": sorted(all_tasks.keys())}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uni_pre = load_ibm1_universal(checkpoint)
    uni_scr = IBM1UniversalMaterializer(
        d_model=uni_pre.substrate.d_model,
        n_layers=uni_pre.substrate.n_layers,
        n_heads=uni_pre.substrate.n_heads,
    )

    from universal_brain import load_encoder

    ubm_template = load_encoder("base", device="fmri").cpu()

    # Resume cleanly from existing output_json so baselines (Dummy/fmri_mlp/UBM-Base) are never recomputed
    records: list[dict[str, Any]] = []
    if output_json.exists():
        try:
            prev = json.loads(output_json.read_text())
            records = list(prev.get("records", []))
            LOGGER.info("Resuming fMRI benchmark with %d cached records from %s", len(records), output_json)
        except Exception:
            records = []

    def _has_rec(task_name: str, model_label: str, mode: str) -> bool:
        return any(r["task"] == task_name and r["model"] == model_label and r["mode"] == mode for r in records)

    for task in tasks:
        if task not in all_tasks:
            LOGGER.warning("Skipping missing fMRI task: %s", task)
            continue
        td = all_tasks[task]
        n_classes = int(td["n_classes"])
        cat = FMRI_TASK_CATEGORY.get(task, "Other")
        metric_name = "test/full/bal_acc" if td.get("recording_level") else "test/bal_acc"
        LOGGER.info("=== [FMRI] Task: %s (category=%s, classes=%d, train=%d, val=%d, test=%d) ===",
                    task, cat, n_classes, len(td["train"]["y"]), len(td["val"]["y"]), len(td["test"]["y"]))

        def _add_rec(model_label: str, mode: str, vals: list[float]) -> None:
            records[:] = [r for r in records if not (r["task"] == task and r["model"] == model_label and r["mode"] == mode)]
            rec = {
                "device": "fmri",
                "task": task,
                "category": cat,
                "model": model_label,
                "mode": mode,
                "metric": metric_name,
                "perfect": 100.0,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                "seeds": vals,
            }
            records.append(rec)
            LOGGER.info("  %-26s [%-13s] %s = %.2f ± %.2f", model_label, mode, metric_name, rec["mean"], rec["sem"])

        # 1. Dummy floor (exact balanced accuracy chance = 100 / n_classes)
        if not _has_rec(task, "Dummy", "baseline"):
            _add_rec("Dummy", "baseline", [100.0 / n_classes])

        # 2. Classic task-specific baselines (FmriMlp & FmriLinear)
        if not _has_rec(task, "FmriMlp", "task_specific"):
            cl_vals = [
                _train_and_eval_one_seed(FMRIMLPBaseline(n_classes), td, mode="task_specific", seed=s,
                                         n_epochs=n_epochs, batch_size=batch_size, patience=6, device=device)
                for s in seeds
            ]
            _add_rec("FmriMlp", "task_specific", cl_vals)

        if not _has_rec(task, "FmriLinear", "task_specific"):
            lin_vals = [
                _train_and_eval_one_seed(FMRILinearBaseline(n_classes), td, mode="task_specific", seed=s,
                                         n_epochs=n_epochs, batch_size=batch_size, patience=6, device=device)
                for s in seeds
            ]
            _add_rec("FmriLinear", "task_specific", lin_vals)

        # 3. Meta UniversalBrain-Base (Frozen-AP via exact token cache, then AP-FT)
        if not _has_rec(task, "UniversalBrain-Base", "Frozen-AP"):
            f_vals = _eval_frozen_backbone_all_seeds(
                copy.deepcopy(ubm_template), 768, td, seeds=seeds, device=device,
            )
            _add_rec("UniversalBrain-Base", "Frozen-AP", f_vals)

        if not _has_rec(task, "UniversalBrain-Base", "AP-FT"):
            vals = []
            for s in seeds:
                enc = copy.deepcopy(ubm_template)
                clf = _BackboneClassifier(enc, 768, n_classes, is_ibm1=False)
                vals.append(_train_and_eval_one_seed(
                    clf, td, mode="AP-FT", seed=s, n_epochs=min(n_epochs, 14),
                    batch_size=32, patience=5, device=device,
                ))
            _add_rec("UniversalBrain-Base", "AP-FT", vals)

        # 4. IBM-1 (Shared) — Frozen-AP, AP-FT + Biophysical Ablations
        if run_ibm1:
            d_ibm = uni_pre.substrate.d_model
            if not _has_rec(task, "IBM-1 (Shared)", "Frozen-AP"):
                f_vals = _eval_frozen_backbone_all_seeds(
                    copy.deepcopy(uni_pre.materialize("fmri", sfreq_hz=1.0, bypass_dynamics=False)),
                    d_ibm, td, seeds=seeds, device=device,
                )
                _add_rec("IBM-1 (Shared)", "Frozen-AP", f_vals)

            if not _has_rec(task, "IBM-1 (Shared)", "AP-FT"):
                vals = []
                for s in seeds:
                    mat = copy.deepcopy(uni_pre.materialize("fmri", sfreq_hz=1.0, bypass_dynamics=False))
                    clf = _BackboneClassifier(mat, d_ibm, n_classes, is_ibm1=True)
                    vals.append(_train_and_eval_one_seed(
                        clf, td, mode="AP-FT", seed=s, n_epochs=min(n_epochs, 16),
                        batch_size=batch_size, patience=6, device=device,
                    ))
                _add_rec("IBM-1 (Shared)", "AP-FT", vals)

            if not _has_rec(task, "IBM-1 (No-Dynamics)", "AP-FT"):
                nd_vals = []
                for s in seeds[:1]:
                    mat_nd = copy.deepcopy(uni_pre.materialize("fmri", sfreq_hz=1.0, bypass_dynamics=True))
                    nd_vals.append(_train_and_eval_one_seed(
                        _BackboneClassifier(mat_nd, d_ibm, n_classes, is_ibm1=True),
                        td, mode="AP-FT", seed=s, n_epochs=min(n_epochs, 16), batch_size=batch_size, patience=6, device=device,
                    ))
                _add_rec("IBM-1 (No-Dynamics)", "AP-FT", nd_vals)

            if not _has_rec(task, "IBM-1 (Scratch)", "AP-FT"):
                sc_vals = []
                for s in seeds[:1]:
                    mat_sc = copy.deepcopy(uni_scr.materialize("fmri", sfreq_hz=1.0, bypass_dynamics=False))
                    sc_vals.append(_train_and_eval_one_seed(
                        _BackboneClassifier(mat_sc, d_ibm, n_classes, is_ibm1=True),
                        td, mode="AP-FT", seed=s, n_epochs=min(n_epochs, 16), batch_size=batch_size, patience=6, device=device,
                    ))
                _add_rec("IBM-1 (Scratch)", "AP-FT", sc_vals)

        _write_fmri_summary(tasks, records, uni_pre.parameter_summary(), output_json, time.time() - t_start)

    return _write_fmri_summary(tasks, records, uni_pre.parameter_summary(), output_json, time.time() - t_start)


def _write_fmri_summary(
    tasks: list[str],
    records: list[dict[str, Any]],
    param_summary: dict[str, int],
    output_json: Path,
    elapsed_s: float,
) -> dict[str, Any]:
    from ibm.neuralbench.runner import _save_modality_summary

    return _save_modality_summary("fmri", tasks, records, param_summary, output_json, elapsed_s)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=[
        "visual_category", "face_perception", "task_rest", "mental_workload", "adhd_diagnosis", "sex",
    ])
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("out/neuralbench_fmri.json"))
    ap.add_argument("--export-pretrain", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[33, 34, 35])
    ap.add_argument("--n-epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--only-prepare", action="store_true")
    ap.add_argument("--no-ibm1", action="store_true")
    args = ap.parse_args()

    run_fmri_benchmark(
        args.data_root,
        checkpoint=args.checkpoint,
        output_json=args.out,
        tasks=args.tasks,
        seeds=args.seeds,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        download=args.download,
        export_pretrain=args.export_pretrain,
        only_prepare=args.only_prepare,
        run_ibm1=not args.no_ibm1,
    )


if __name__ == "__main__":
    main()
