"""Download a compact, multi-subject BIDS subset of NeuralBench-MEG datasets from OpenNeuro S3.

Full MEG datasets on OpenNeuro (e.g. `Teichmann2022Nature` ds004011 = 63 GB,
`Pirrung2025Hypoactivation` ds005356 = 174 GB) exceed fast single-session budgets.
Because both NeuralBench tasks use `SklearnSplit(split_by="subject", valid=0.2, test=0.2)`
and scan `self.path / "download"` for BIDS `sub-*` folders, downloading a balanced
multi-subject subset (with all top-level BIDS metadata + xlsx/tsv files intact)
enables 100% genuine official `neuralbench` evaluation on held-out subjects.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

LOGGER = logging.getLogger(__name__)


def _s3():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def _fetch_pairs(pairs: list[tuple[str, Path]], max_workers: int = 4) -> None:
    todo = [(k, p) for k, p in pairs if not (p.exists() and p.stat().st_size > 0)]
    if not todo:
        LOGGER.info("All %d files already present.", len(pairs))
        return
    LOGGER.info("Downloading %d / %d files from s3://openneuro.org ...", len(todo), len(pairs))

    def _one(item: tuple[str, Path]) -> None:
        key, dest = item
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        _s3().download_file("openneuro.org", key, str(tmp))
        tmp.replace(dest)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, _ in enumerate(pool.map(_one, todo), 1):
            if i % 25 == 0 or i == len(todo):
                LOGGER.info("  Downloaded %d / %d files", i, len(todo))


def download_teichmann2022(data_dir: Path, n_subjects: int = 8) -> None:
    """Download `n_subjects` of `Teichmann2022Nature` (`ds004011`, `meg/object_position`)."""
    root = data_dir / "Teichmann2022Nature" / "download"
    s3 = _s3()
    # Top-level BIDS metadata files
    r_top = s3.list_objects_v2(Bucket="openneuro.org", Prefix="ds004011/", Delimiter="/")
    pairs: list[tuple[str, Path]] = []
    for o in r_top.get("Contents", []):
        k = o["Key"]
        rel = k[len("ds004011/"):]
        if rel and not rel.startswith("."):
            pairs.append((k, root / rel))

    # Pick first n_subjects (sub-01..sub-08: ~1.1 GB each, 12-15 min CTF recordings)
    subs = [
        p["Prefix"].rstrip("/").split("/")[-1]
        for p in r_top.get("CommonPrefixes", [])
        if p["Prefix"].rstrip("/").split("/")[-1].startswith("sub-")
    ][:n_subjects]
    LOGGER.info("Teichmann2022Nature selected subjects (%d): %s", len(subs), subs)

    pag = s3.get_paginator("list_objects_v2")
    for sub in subs:
        for page in pag.paginate(Bucket="openneuro.org", Prefix=f"ds004011/{sub}/"):
            for o in page.get("Contents", []):
                k = o["Key"]
                rel = k[len("ds004011/"):]
                # Skip large anat/MRIs if present — MEG task only needs /meg/ + scans.tsv
                if "/anat/" in k:
                    continue
                pairs.append((k, root / rel))

    _fetch_pairs(pairs, max_workers=4)
    # Write neuralfetch success marker so study._download() does not overwrite
    (data_dir / "Teichmann2022Nature" / "download_ds004011.success").write_text("ok\n")


def download_miltiadous2023(data_dir: Path) -> None:
    """Download full `Miltiadous2023Dice` (`ds004504`, `eeg/dementia_diagnosis`, 5.78 GB) via reliable boto3 S3."""
    root = data_dir / "Miltiadous2023Dice" / "download"
    s3 = _s3()
    pairs: list[tuple[str, Path]] = []
    pag = s3.get_paginator("list_objects_v2")
    for page in pag.paginate(Bucket="openneuro.org", Prefix="ds004504/"):
        for o in page.get("Contents", []):
            k = o["Key"]
            rel = k[len("ds004504/"):]
            if not rel or rel.startswith(".") or "/derivatives/" in k or rel.startswith("derivatives/"):
                continue
            pairs.append((k, root / rel))
    LOGGER.info("Miltiadous2023Dice (ds004504): %d files", len(pairs))
    _fetch_pairs(pairs, max_workers=6)


def download_pirrung2025(data_dir: Path, n_per_group: int = 5) -> None:
    """Download balanced subset of `Pirrung2025Hypoactivation` (`ds005356`, `meg/feedback_valence` + `meg/depression_diagnosis`)."""
    import openpyxl

    root = data_dir / "Pirrung2025Hypoactivation" / "download"
    s3 = _s3()
    r_top = s3.list_objects_v2(Bucket="openneuro.org", Prefix="ds005356/", Delimiter="/")
    top_pairs: list[tuple[str, Path]] = []
    for o in r_top.get("Contents", []):
        k = o["Key"]
        rel = k[len("ds005356/"):]
        if rel and not rel.startswith("."):
            top_pairs.append((k, root / rel))
    # Also fetch Code/ metadata (including Code/MEG MDD IDs and Quex.xlsx, skipping Code/anat/)
    pag = s3.get_paginator("list_objects_v2")
    xlsx_path = None
    for page in pag.paginate(Bucket="openneuro.org", Prefix="ds005356/Code/"):
        for o in page.get("Contents", []):
            k = o["Key"]
            if "/anat/" in k:
                continue
            rel = k[len("ds005356/"):]
            dest = root / rel
            top_pairs.append((k, dest))
            if rel.endswith(".xlsx"):
                xlsx_path = dest
    _fetch_pairs(top_pairs, max_workers=4)

    avail = {
        p["Prefix"].rstrip("/").split("/")[-1]
        for p in r_top.get("CommonPrefixes", [])
        if p["Prefix"].rstrip("/").split("/")[-1].startswith("sub-")
    }
    skip = {"sub-M87103557", "sub-M87146538", "sub-M87143893", "sub-M87144409", "sub-M87134159"}
    avail -= skip

    ctl, mdd = [], []
    if xlsx_path and xlsx_path.exists():
        wb = openpyxl.load_workbook(xlsx_path, read_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(c or "").strip().lower() for c in rows[0]]
        ursi_i = next((i for i, h in enumerate(hdr) if "ursi" in h or "id" in h), 0)
        grp_i = next((i for i, h in enumerate(hdr) if "group" in h or "dx" in h or "mdd" in h or "diag" in h), 1)
        for row in rows[1:]:
            if not row or row[ursi_i] is None:
                continue
            raw_id = str(row[ursi_i]).strip()
            digits = "".join(c for c in raw_id if c.isdigit())
            if not digits:
                continue
            cand = f"sub-M{87100000 + int(digits)}" if len(digits) <= 5 else f"sub-M{digits}"
            sub = cand if cand in avail else next((a for a in avail if a.endswith(digits)), "")
            if not sub or sub not in avail:
                continue
            g = str(row[grp_i] or "").strip().lower()
            if any(k in g for k in ("ctl", "ctrl", "control", "hc")):
                ctl.append(sub)
            elif any(k in g for k in ("mdd", "dep", "pat")):
                mdd.append(sub)

    selected = sorted(set(ctl))[:n_per_group] + sorted(set(mdd))[:n_per_group]
    if len(selected) < 4:
        selected = sorted(avail)[: 2 * n_per_group]
    LOGGER.info("Pirrung2025Hypoactivation selected (%d = %d CTL + %d MDD): %s",
                len(selected), len(set(ctl) & set(selected)), len(set(mdd) & set(selected)), selected)

    pairs: list[tuple[str, Path]] = []
    for sub in selected:
        for page in pag.paginate(Bucket="openneuro.org", Prefix=f"ds005356/{sub}/"):
            for o in page.get("Contents", []):
                k = o["Key"]
                if "/anat/" in k:
                    continue
                rel = k[len("ds005356/"):]
                pairs.append((k, root / rel))
    _fetch_pairs(pairs, max_workers=6)


def download_nugent2022(data_dir: Path, n_subjects: int = 6) -> None:
    """Download compact multi-subject subset of `Nugent2022Nimh` (`ds005752`) for `meg/go_nogo` & `meg/p3`."""
    root = data_dir / "Nugent2022NimhGonogo" / "download"
    s3 = _s3()
    r_top = s3.list_objects_v2(Bucket="openneuro.org", Prefix="ds005752/", Delimiter="/")
    pairs: list[tuple[str, Path]] = []
    for o in r_top.get("Contents", []):
        k = o["Key"]
        rel = k[len("ds005752/"):]
        if rel in ("dataset_description.json", "participants.tsv", "participants.json", "README"):
            pairs.append((k, root / rel))

    skip_subs = {"sub-ON97451", "sub-ON09766", "sub-ON98826"}
    all_subs = [
        p["Prefix"].rstrip("/").split("/")[-1]
        for p in r_top.get("CommonPrefixes", [])
        if p["Prefix"].rstrip("/").split("/")[-1].startswith("sub-")
        and p["Prefix"].rstrip("/").split("/")[-1] not in skip_subs
    ]
    pag = s3.get_paginator("list_objects_v2")
    selected: list[str] = []
    for sub in all_subs:
        if len(selected) >= n_subjects:
            break
        sub_pairs: list[tuple[str, Path]] = []
        has_g = has_o = False
        r_ses = s3.list_objects_v2(Bucket="openneuro.org", Prefix=f"ds005752/{sub}/", Delimiter="/")
        for ses in r_ses.get("CommonPrefixes", []):
            meg_pfx = ses["Prefix"] + "meg/"
            for page in pag.paginate(Bucket="openneuro.org", Prefix=meg_pfx):
                for o in page.get("Contents", []):
                    k = o["Key"]
                    if "_task-gonogo_" in k or "_task-oddball_" in k:
                        if "_task-gonogo_" in k:
                            has_g = True
                        if "_task-oddball_" in k:
                            has_o = True
                        rel = k[len("ds005752/"):]
                        sub_pairs.append((k, root / rel))
        if has_g and has_o:
            selected.append(sub)
            pairs.extend(sub_pairs)

    LOGGER.info("Nugent2022Nimh selected %d subjects (%d files): %s", len(selected), len(pairs), selected)
    _fetch_pairs(pairs, max_workers=8)

    # Symlink Nugent2022NimhOddball -> Nugent2022NimhGonogo so both tasks share the exact same files
    odd_dir = data_dir / "Nugent2022NimhOddball"
    if not odd_dir.exists() and not odd_dir.is_symlink():
        odd_dir.symlink_to("Nugent2022NimhGonogo")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "work/neuralbench_data")
    ap.add_argument("--n-subjects", type=int, default=6)
    ap.add_argument("--which", nargs="+", default=["miltiadous", "nugent"])
    args = ap.parse_args()
    if "teichmann" in args.which:
        download_teichmann2022(args.data_dir, n_subjects=args.n_subjects)
    if "miltiadous" in args.which:
        download_miltiadous2023(args.data_dir)
    if "pirrung" in args.which:
        download_pirrung2025(args.data_dir, n_per_group=5)
    if "nugent" in args.which:
        download_nugent2022(args.data_dir, n_subjects=args.n_subjects)


if __name__ == "__main__":
    main()
