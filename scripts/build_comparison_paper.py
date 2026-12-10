"""Build a clean, monochrome black-and-white LaTeX benchmark table PDF (Table only).

Reads `out/neuralbench_summary.json` and emits `paper/ibm1_neuralbench_report.tex`
containing ONLY the single Task x Model NeuralBench comparison table in classic
black-and-white booktabs style:
  - Top row: model names (16 models)
  - Left column: task names (14 tasks grouped by modality + modality means + 5-modality mean)
  - Single highest score in each row bolded
  - IBM-1 column subtly highlighted in monochrome gray (`black!10`)

Compiles `paper/ibm1_neuralbench_report.pdf` via Tectonic (or pdflatex).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ("eeg", "meg", "ieeg", "fmri", "fnirs")

# (display_name, json_model_key, is_ibm1)
MODEL_COLUMNS: list[tuple[str, str, bool]] = [
    ("IBM-1", "IBM-1 (Shared)|AP-FT", True),
    ("UBM-Base", "UniversalBrain-Base|AP-FT", False),
    ("CBraMod", "CBraMod|AP-FT", False),
    ("LaBraM", "LaBraM|AP-FT", False),
    ("REVE", "REVE|AP-FT", False),
    ("PopT", "PopT|AP-FT", False),
    ("GeoNIRS", "GeoNIRS|AP-FT", False),
    ("SimpleConv", "SimpleConv|task_specific", False),
    ("EEGNet", "EEGNet|task_specific", False),
    ("EEGConf.", "EEGConformer|task_specific", False),
    ("CTNet", "CTNet|task_specific", False),
    ("FmriMlp", "FmriMlp|task_specific", False),
    ("FmriLin.", "FmriLinear|task_specific", False),
    ("fNIRS-T", "fNIRS-T|task_specific", False),
    ("fNIRS-CNN", "fNIRS-CNN1D|task_specific", False),
    ("fNIRSNet", "fNIRSNet|task_specific", False),
]


def _tex(s: Any) -> str:
    if s is None:
        return "---"
    out = str(s)
    for a, b in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        out = out.replace(a, b)
    return out


def _format_row_cells(vals: list[float | None], is_ibm_flags: list[bool]) -> list[str]:
    """Format numeric row cells; bold ONLY the single highest entry in the row."""
    best_idx = None
    best_val = None
    for i, v in enumerate(vals):
        if v is None:
            continue
        if best_val is None or v > best_val:
            best_val = v
            best_idx = i

    cells: list[str] = []
    for i, (v, is_ibm) in enumerate(zip(vals, is_ibm_flags)):
        bg = r"\cellcolor{black!10}" if is_ibm else ""
        if v is None:
            cells.append(f"{bg}---")
        else:
            sv = 0.0 if abs(v) < 0.05 else v
            if i == best_idx:
                cells.append(f"{bg}\\textbf{{{sv:.1f}}}")
            else:
                cells.append(f"{bg}{sv:.1f}")
    return cells


def build_latex(summary: dict[str, Any]) -> str:
    mods = [m for m in MODALITIES if m in summary["modalities"]]
    is_ibm_flags = [c[2] for c in MODEL_COLUMNS]

    mod_lb: dict[tuple[str, str], float] = {}
    for mk in mods:
        for r in summary["modalities"][mk].get("leaderboard", []):
            mod_lb[(mk, f"{r['model']}|{r['mode']}")] = float(r["neuralbench_score"])

    body: list[str] = []
    for m_idx, mk in enumerate(mods):
        m = summary["modalities"][mk]
        if m_idx > 0:
            body.append(r"\midrule")

        for t in m["tasks"]:
            md = t["models"]
            vals = [
                (float(md[key]["norm_score"]) if key in md and md[key].get("norm_score") is not None else None)
                for _, key, _ in MODEL_COLUMNS
            ]
            label = f"{_tex(m['label'])} / {_tex(t['task'])}"
            cells = [label] + _format_row_cells(vals, is_ibm_flags)
            body.append(" & ".join(cells) + r" \\")

        if len(m["tasks"]) > 1:
            m_vals = [mod_lb.get((mk, key)) for _, key, _ in MODEL_COLUMNS]
            m_label = f"\\textit{{{_tex(m['label'])} Mean}}"
            cells = [m_label] + _format_row_cells(m_vals, is_ibm_flags)
            body.append(" & ".join(cells) + r" \\")

    overall_vals: list[float | None] = []
    for _, key, _ in MODEL_COLUMNS:
        per_m = [mod_lb.get((mk, key)) for mk in mods]
        if all(v is not None for v in per_m):
            overall_vals.append(float(statistics.mean(v for v in per_m if v is not None)))
        else:
            overall_vals.append(None)

    body.append(r"\midrule")
    ov_cells = [r"\textbf{5-Modality Mean}"] + _format_row_cells(overall_vals, is_ibm_flags)
    body.append(" & ".join(ov_cells) + r" \\")

    header_cells = [r"\textbf{Task}"]
    for name, _, is_ibm in MODEL_COLUMNS:
        if is_ibm:
            header_cells.append(f"\\cellcolor{{black!15}}\\textbf{{{_tex(name)}}}")
        else:
            header_cells.append(f"\\textbf{{{_tex(name)}}}")

    col_spec = "@{}l" + "r" * len(MODEL_COLUMNS) + "@{}"

    return rf"""\documentclass[10pt,letterpaper,landscape]{{article}}

\usepackage[margin=0.45in]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{lmodern}}
\usepackage{{booktabs}}
\usepackage[table]{{xcolor}}
\usepackage{{graphicx}}

\pagestyle{{empty}}

\begin{{document}}
\vspace*{{\fill}}
\begin{{center}}
\scriptsize
\setlength{{\tabcolsep}}{{4.5pt}}
\setlength{{\aboverulesep}}{{0pt}}
\setlength{{\belowrulesep}}{{0pt}}
\setlength{{\extrarowheight}}{{2pt}}
\renewcommand{{\arraystretch}}{{1.25}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{{col_spec}}}
\toprule
{" & ".join(header_cells)} \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}%
}}
\end{{center}}
\vspace*{{\fill}}
\end{{document}}
"""


def compile_latex(tex_path: Path, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    tectonic = shutil.which("tectonic")
    if tectonic:
        cmd = [tectonic, "-X", "compile", str(tex_path.resolve()), "--outdir", str(pdf_path.parent.resolve())]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"tectonic failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        built = pdf_path.parent / (tex_path.stem + ".pdf")
        if built.resolve() != pdf_path.resolve():
            shutil.move(str(built), str(pdf_path))
        print(f"Compiled LaTeX PDF via tectonic: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
        return

    pdflatex = shutil.which("pdflatex")
    if pdflatex:
        for _ in range(2):
            cmd = [
                pdflatex,
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={pdf_path.parent.resolve()}",
                str(tex_path.resolve()),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"pdflatex failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
        print(f"Compiled LaTeX PDF via pdflatex: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
        return

    raise FileNotFoundError("Neither `tectonic` nor `pdflatex` found in PATH.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=ROOT / "out" / "neuralbench_summary.json")
    ap.add_argument("--tex-out", type=Path, default=ROOT / "paper" / "ibm1_neuralbench_report.tex")
    ap.add_argument("--pdf-out", type=Path, default=ROOT / "paper" / "ibm1_neuralbench_report.pdf")
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text())
    args.tex_out.parent.mkdir(parents=True, exist_ok=True)
    args.tex_out.write_text(build_latex(summary))
    print(f"Wrote LaTeX source: {args.tex_out}")
    compile_latex(args.tex_out, args.pdf_out)


if __name__ == "__main__":
    main()
