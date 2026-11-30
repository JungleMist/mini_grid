"""Build MiniGrid_Presentation.pptx, MiniGrid_Presentation.pdf, and speaker_notes.md.

Strictly preserves the official HKUST(GZ) AIAA 4220 Project 3 Presentation Template
(masters, layouts, logos, header/footer bars, 16:9 9144000x5143500 EMU geometry,
9 core slides in exact rubric order + 4 Q&A backup slides, Slide 2 template
instructions deleted) and synchronizes every metric, figure, trajectory case,
stage funnel, and provenance detail with report/course_delivery_20261130/.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import struct
import subprocess
import tempfile
import uuid
import xml.sax.saxutils as saxutils
import zipfile
from pathlib import Path

SLIDE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SLIDE_DIR.parent.parent
TEMPLATE_PPTX = REPO_ROOT / "docs" / "AIAA4220 Project 3 Presentation Template.pptx"
REPORT_DIR = REPO_ROOT / "report" / "course_delivery_20261130"

PDFLATEX = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
PDFTOPPM = shutil.which("pdftoppm") or "/opt/homebrew/bin/pdftoppm"
SOFFICE = shutil.which("soffice") or "/opt/homebrew/bin/soffice"

EMU_PER_INCH = 914400  # Slide: 10.0 in x 5.625 in -> 9144000 x 5143500 EMU


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


def esc(text: str) -> str:
    return saxutils.escape(str(text))


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    return struct.unpack(">II", data[16:24])


def generate_figures(asset_dir: Path) -> dict[str, Path]:
    """Render report PDFs and standalone TikZ vector diagrams to high-DPI PNGs."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    out = {}

    # 1. Validation learning curves from report vector PDF
    val_pdf = REPORT_DIR / "figures" / "validation_primary.pdf"
    subprocess.run(
        [PDFTOPPM, "-png", "-r", "350", "-singlefile", str(val_pdf), str(asset_dir / "mg_validation_primary")],
        check=True,
    )
    out["mg_validation_primary"] = asset_dir / "mg_validation_primary.png"

    def compile_tex(name: str, tex_src: str, dpi: int = 330) -> Path:
        tex_path = asset_dir / f"{name}.tex"
        tex_path.write_text(tex_src, encoding="utf-8")
        subprocess.run(
            [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
            cwd=asset_dir,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        subprocess.run(
            [PDFTOPPM, "-png", "-r", str(dpi), "-singlefile", str(asset_dir / f"{name}.pdf"), str(asset_dir / name)],
            check=True,
        )
        return asset_dir / f"{name}.png"

    # 2. Slide 2 Task Diagram (~1.16:1 vertical aspect ratio matching right-column box, forward-facing view, auto-sized bottom pill)
    out["mg_task_diagram"] = compile_tex(
        "mg_task_diagram",
        r"""\documentclass[border=5pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}

\definecolor{Wall}{HTML}{556271}
\definecolor{Floor}{HTML}{F6F8FA}
\definecolor{GridLine}{HTML}{CBD5E1}
\definecolor{KeyCell}{HTML}{FBEBAD}
\definecolor{DoorCell}{HTML}{F0C386}
\definecolor{GoalCell}{HTML}{B9DFC6}
\definecolor{Navy}{HTML}{162D46}
\definecolor{Blue}{HTML}{25628C}
\definecolor{Orange}{HTML}{AA4D21}
\definecolor{Slate}{HTML}{334155}
\definecolor{CardBg}{HTML}{F8FAFC}

\begin{document}
\begin{tikzpicture}[scale=0.72, every node/.style={font=\sffamily}]
  % Title
  \node[font=\bfseries\small, text=Navy] at (5.2,6.55) {DoorKey-6$\times$6 Task \& Forward View};

  % 6x6 Grid x=0..6, y=0..6
  \foreach \x in {0,...,5} {
    \foreach \y in {0,...,5} {
      \fill[Floor] (\x,\y) rectangle ++(1,1);
      \draw[GridLine, line width=0.45pt] (\x,\y) rectangle ++(1,1);
    }
  }
  \foreach \x in {0,...,5} {
    \fill[Wall] (\x,0) rectangle ++(1,1);
    \fill[Wall] (\x,5) rectangle ++(1,1);
  }
  \foreach \y in {0,...,5} {
    \fill[Wall] (0,\y) rectangle ++(1,1);
    \fill[Wall] (5,\y) rectangle ++(1,1);
  }
  \foreach \y in {1,2,4} {
    \fill[Wall] (3,\y) rectangle ++(1,1);
  }

  % Key (1,4), Locked Door (3,3), Goal (4,1)
  \fill[KeyCell] (1,4) rectangle ++(1,1);
  \draw[GridLine, line width=0.5pt] (1,4) rectangle ++(1,1);
  \node[font=\bfseries\small, text=Navy] at (1.5,4.5) {K};

  \fill[DoorCell] (3,3) rectangle ++(1,1);
  \draw[GridLine, line width=0.5pt] (3,3) rectangle ++(1,1);
  \node[font=\bfseries\small, text=Navy] at (3.5,3.5) {D};

  \fill[GoalCell] (4,1) rectangle ++(1,1);
  \draw[GridLine, line width=0.5pt] (4,1) rectangle ++(1,1);
  \node[font=\bfseries\small, text=Navy] at (4.5,1.5) {G};

  % Forward-facing 3x7x7 egocentric view clipped to map bounds for agent at (1,1) facing north
  \draw[Blue, dashed, line width=1.25pt, fill=Blue, fill opacity=0.10]
    (0.06,1.04) rectangle (4.94,5.94);

  % Causal route arrows from (1,1) -> K(1,4) -> D(3,3) -> G(4,1)
  \draw[-{Latex[length=2.2mm]}, Orange, line width=1.25pt] (1.5,1.88) -- (1.5,4.12);
  \draw[-{Latex[length=2.2mm]}, Orange, line width=1.25pt] (1.82,4.35) -- (2.5,3.5) -- (3.12,3.5);
  \draw[-{Latex[length=2.2mm]}, Orange, line width=1.25pt] (3.88,3.5) -- (4.5,3.5) -- (4.5,1.92);

  % Agent at (1,1) facing north (up)
  \fill[Blue] (1.5,1.82) -- (1.20,1.20) -- (1.80,1.20) -- cycle;

  % Right-side stage callouts
  \node[anchor=west, font=\footnotesize\bfseries, text=Navy] at (6.30,5.50) {3-Stage Causal Chain};
  \node[anchor=west, font=\scriptsize, text=Slate, align=left] at (6.30,4.30)
    {\textbf{1. Key (K):} find \& \texttt{pickup}\\[2pt]
     \textbf{2. Door (D):} align \& \texttt{toggle}\\[2pt]
     \textbf{3. Goal (G):} cross \& reach G};

  \draw[Blue, dashed, line width=1.1pt, fill=Blue, fill opacity=0.10] (6.35,2.70) rectangle (6.88,3.15);
  \node[anchor=west, font=\scriptsize\bfseries, text=Blue, align=left] at (7.02,2.92) {Forward $3{\times}7{\times}7$\\symbolic view};

  \node[anchor=west, font=\scriptsize, text=Slate, align=left] at (6.30,1.20)
    {\textbf{Native sparse reward:}\\[1pt]
     $R = 1 - 0.9\,t/H$ on goal\\[1pt]
     $R = 0$ on timeout};

  % Self-sizing bottom summary box (zero border overflow!)
  \node[draw=GridLine, fill=CardBg, rounded corners=3.5pt, inner xsep=8pt, inner ysep=5pt,
        text width=7.1cm, align=center, font=\scriptsize, text=Navy] at (5.25,-1.05)
    {\textbf{Horizons:} $H{=}360$ ($6{\times}6$ train \& test)\\[1pt]
     $H{=}640$ ($8{\times}8$ zero-shot transfer, no fine-tuning)};
\end{tikzpicture}
\end{document}
""",
    )

    # 3. Slide 3 Pipeline Diagram (balanced vertical spacing on Actor/Critic heads, explicit transpose)
    out["mg_pipeline"] = compile_tex(
        "mg_pipeline",
        r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning}

\definecolor{Navy}{HTML}{162D46}
\definecolor{Blue}{HTML}{25628C}
\definecolor{LightBlue}{HTML}{EBF3F9}
\definecolor{LightSlate}{HTML}{F1F5F9}
\definecolor{Border}{HTML}{94A3B8}
\definecolor{GoldBg}{HTML}{FEF6E7}
\definecolor{GoldBd}{HTML}{B7811F}

\begin{document}
\begin{tikzpicture}[
  every node/.style={font=\sffamily},
  box/.style={draw=Border, rounded corners=3pt, fill=LightSlate, minimum height=1.22cm, inner xsep=7pt, inner ysep=4pt, align=center, text=Navy, font=\scriptsize},
  enc/.style={draw=Blue, line width=0.85pt, rounded corners=3pt, fill=LightBlue, minimum height=1.22cm, inner xsep=8pt, inner ysep=4pt, align=center, text=Navy, font=\scriptsize},
  head/.style={draw=GoldBd, line width=0.85pt, rounded corners=3pt, fill=GoldBg, minimum height=0.52cm, minimum width=4.45cm, inner xsep=7pt, inner ysep=2pt, align=center, text=Navy, font=\scriptsize},
  arr/.style={-{Latex[length=2.1mm]}, line width=0.95pt, draw=Navy}
]
  \node[box] (obs) {\textbf{Raw Observation}\\$7{\times}7$ local dict\\(no mission / dir)};
  \node[box, right=0.40cm of obs] (wrap) {\textbf{Wrapper + Transpose}\\\texttt{ImgObsWrapper} $\to$\\$3{\times}7{\times}7$ codes (no $/255$)};
  \node[enc, right=0.40cm of wrap] (cnn) {\textbf{Tutorial CNN}\\$3{\times}\mathrm{Conv}\;2{\times}2$ ($s{=}1$)\\$16 \to 32 \to 64$, ReLU};
  \node[enc, right=0.40cm of cnn] (fc) {\textbf{Shared Latent}\\Flatten $1024 \to$\\Linear $128$, ReLU};

  \node[head, anchor=west] (actor) at ([xshift=0.52cm, yshift=0.33cm]fc.east) {\textbf{Actor} $[64,64]$ Tanh $\to 7$ actions};
  \node[head, anchor=west] (critic) at ([xshift=0.52cm, yshift=-0.33cm]fc.east) {\textbf{Critic} $[64,64]$ Tanh $\to V(s)$};

  \draw[arr] (obs) -- (wrap);
  \draw[arr] (wrap) -- (cnn);
  \draw[arr] (cnn) -- (fc);
  \draw[arr] (fc.east) -- ++(0.22,0) |- (actor.west);
  \draw[arr] (fc.east) -- ++(0.22,0) |- (critic.west);
\end{tikzpicture}
\end{document}
""",
    )

    # 4. Slide 5 Modification Diagram (~1.39:1 aspect ratio matching 5.12" x 3.68" directly, clean Conv1 & Reset margins)
    out["mg_modification"] = compile_tex(
        "mg_modification",
        r"""\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}

\definecolor{Navy}{HTML}{162D46}
\definecolor{Blue}{HTML}{25628C}
\definecolor{LightBlue}{HTML}{EBF3FA}
\definecolor{Orange}{HTML}{AA4D21}
\definecolor{LightOrange}{HTML}{FDF2EA}
\definecolor{Slate}{HTML}{475569}
\definecolor{GrayBg}{HTML}{F8FAFC}
\definecolor{GrayBd}{HTML}{CBD5E1}

\begin{document}
\begin{tikzpicture}[every node/.style={font=\sffamily}, scale=0.92]
  % Top panel: K=1 Baseline (y = 3.65 .. 6.88, h = 3.23)
  \draw[Blue, fill=GrayBg, rounded corners=5pt, line width=0.8pt] (0,3.65) rectangle (9.65,6.88);
  \node[anchor=west, font=\small\bfseries, text=Blue] at (0.32,6.42) {Baseline ($K=1$): Single Current Symbolic Frame};

  \draw[Blue, fill=LightBlue, line width=0.95pt] (0.45,4.18) rectangle (1.98,5.88);
  \node[font=\footnotesize\bfseries, text=Navy, align=center] at (1.21,5.03) {$I_t$\\[2pt]$3{\times}7{\times}7$};
  \draw[-{Latex[length=2.3mm]}, Blue, line width=1.1pt] (2.06,5.03) -- (2.70,5.03);

  \draw[Blue, fill=white, rounded corners=3.5pt, line width=0.85pt] (2.76,4.18) rectangle (6.46,5.88);
  \node[font=\footnotesize, text=Navy, align=center] at (4.61,5.03) {\textbf{Conv1:} $3 \to 16$ ($2{\times}2$)\\[2pt]{\scriptsize $192$ weights + $16$ bias}};
  \draw[-{Latex[length=2.3mm]}, Navy, line width=1.0pt] (6.52,5.03) -- (7.00,5.03);

  \draw[GrayBd, fill=white, rounded corners=3.5pt, line width=0.8pt] (7.06,4.18) rectangle (9.40,5.88);
  \node[font=\footnotesize, text=Navy, align=center] at (8.23,5.03) {Shared CNN +\\PPO Heads\\[2pt]\textbf{167,096 params}};

  % Bottom panel: K=4 Modification (y = 0.00 .. 3.28, h = 3.28)
  \draw[Orange, fill=GrayBg, rounded corners=5pt, line width=0.8pt] (0,0.00) rectangle (9.65,3.28);
  \node[anchor=west, font=\small\bfseries, text=Orange] at (0.32,2.82) {Modified ($K=4$): Four-Frame Stack (Oldest $\to$ Newest)};

  \foreach \i/\op in {0/0.35, 1/0.55, 2/0.75, 3/1.0} {
    \pgfmathsetmacro{\xx}{0.32 + \i*0.32}
    \pgfmathsetmacro{\yy}{0.72 + \i*0.13}
    \fill[LightOrange] (\xx,\yy) rectangle ++(1.02,1.18);
    \draw[Orange, line width=0.85pt, opacity=\op] (\xx,\yy) rectangle ++(1.02,1.18);
  }
  \node[font=\tiny\bfseries, text=Slate] at (0.56,1.74) {$t{-}3$};
  \node[font=\footnotesize\bfseries, text=Orange, align=center] at (1.79,1.70) {$I_t$\\[1pt]{\scriptsize $12{\times}7{\times}7$}};
  \node[anchor=west, font=\scriptsize, text=Slate] at (0.32,0.34) {Reset clears \& zero-pads};

  \draw[-{Latex[length=2.3mm]}, Orange, line width=1.1pt] (2.38,1.47) -- (2.70,1.47);

  \draw[Orange, fill=white, rounded corners=3.5pt, line width=0.9pt] (2.76,0.62) rectangle (6.46,2.32);
  \node[font=\footnotesize, text=Navy, align=center] at (4.61,1.47) {\textbf{Conv1:} $12 \to 16$ ($2{\times}2$)\\[2pt]{\scriptsize $768$ weights + $16$ bias (\textcolor{Orange}{\textbf{+576}})}};
  \draw[-{Latex[length=2.3mm]}, Navy, line width=1.0pt] (6.52,1.47) -- (7.00,1.47);

  \draw[GrayBd, fill=white, rounded corners=3.5pt, line width=0.8pt] (7.06,0.62) rectangle (9.40,2.32);
  \node[font=\footnotesize, text=Navy, align=center] at (8.23,1.47) {Identical CNN +\\PPO Heads\\[2pt]\textbf{167,672 params}};
\end{tikzpicture}
\end{document}
""",
    )

    # 5. Slide 7 Results Summary Chart (~1.62:1 aspect ratio matching 4.54" x 2.80", large readable labels!)
    per_seed = {}
    with (REPORT_DIR / "data" / "linux_per_seed.csv").open() as f:
        for r in csv.DictReader(f):
            if r["split"] in ("6x6", "8x8"):
                per_seed[(r["experiment"], int(r["training_seed"]), r["split"])] = 100.0 * float(r["success_rate"])

    lines_6x6, lines_8x8 = [], []
    for s in range(10):
        b6, i6 = per_seed[("baseline", s, "6x6")], per_seed[("improved", s, "6x6")]
        b8, i8 = per_seed[("baseline", s, "8x8")], per_seed[("improved", s, "8x8")]
        style = "solid, line width=1.05pt, opacity=0.88" if s < 3 else "densely dashed, line width=0.75pt, opacity=0.55"
        col = "Navy" if s < 3 else "Slate"
        if s == 7:
            style = "solid, line width=1.25pt, opacity=0.95"
            col = "AlertRed"
        # y height 0..4.2 (0.042 cm per %)
        lines_6x6.append(f"\\draw[{col}, {style}] (0.48,{b6*0.042:.3f}) -- (1.82,{i6*0.042:.3f});")
        lines_6x6.append(f"\\fill[Blue] (0.48,{b6*0.042:.3f}) circle (1.6pt); \\fill[Orange] (1.82,{i6*0.042:.3f}) circle (1.6pt);")
        lines_8x8.append(f"\\draw[{col}, {style}] (2.75,{b8*0.042:.3f}) -- (4.09,{i8*0.042:.3f});")
        lines_8x8.append(f"\\fill[Blue] (2.75,{b8*0.042:.3f}) circle (1.6pt); \\fill[Orange] (4.09,{i8*0.042:.3f}) circle (1.6pt);")

    def fx(val: float) -> float:
        return 6.85 + (val + 40.0) * 0.048

    forest_items = [
        (3.72, r"0--2, $6{\times}6$", 1.7, 1.7 - 8.1, 1.7 + 8.1),
        (2.96, r"0--9, $6{\times}6$ (100)", -7.0, -27.2, 5.3),
        (2.20, r"0--9, $6{\times}6$ (500)", -8.2, -29.3, 4.5),
        (1.36, r"0--9, $8{\times}8$ (100)", -19.3, -35.1, -3.6),
        (0.60, r"0--9, $8{\times}8$ (500)", -16.2, -33.3, 1.0),
    ]
    forest_cmds = []
    for y, lbl, m, lo, hi in forest_items:
        lo_c, hi_c = max(lo, -40.0), min(hi, 15.0)
        col = "Blue" if m >= 0 else "Orange"
        sign = "+" if m > 0 else "$-$"
        forest_cmds.extend([
            f"\\node[anchor=east, font=\\scriptsize, text=Navy] at (6.75,{y:.2f}) {{{lbl}}};",
            f"\\draw[{col}, line width=1.35pt] ({fx(lo_c):.3f},{y:.2f}) -- ({fx(hi_c):.3f},{y:.2f});",
            f"\\draw[{col}, line width=1.0pt] ({fx(lo_c):.3f},{y-0.09:.2f}) -- ({fx(lo_c):.3f},{y+0.09:.2f});",
            f"\\draw[{col}, line width=1.0pt] ({fx(hi_c):.3f},{y-0.09:.2f}) -- ({fx(hi_c):.3f},{y+0.09:.2f});",
            f"\\fill[{col}] ({fx(m):.3f},{y:.2f}) circle (2.3pt);",
            f"\\node[anchor=west, font=\\scriptsize\\bfseries, text={col}] at (9.55,{y:.2f}) {{{sign}{abs(m):.1f}}};",
        ])

    res_tex = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{tikz}

\definecolor{Navy}{HTML}{162D46}
\definecolor{Blue}{HTML}{25628C}
\definecolor{Orange}{HTML}{AA4D21}
\definecolor{Slate}{HTML}{475569}
\definecolor{AlertRed}{HTML}{B91C1C}
\definecolor{Grid}{HTML}{E2E8F0}

\begin{document}
\begin{tikzpicture}[every node/.style={font=\sffamily}, scale=0.95]
  \node[font=\footnotesize\bfseries, text=Navy] at (1.15,4.68) {$6{\times}6$ Seeds};
  \node[font=\footnotesize\bfseries, text=Navy] at (3.42,4.68) {$8{\times}8$ Transfer};

  \foreach \yv/\ylbl in {0/0, 0.84/20, 1.68/40, 2.52/60, 3.36/80, 4.20/100} {
    \draw[Grid, line width=0.45pt] (0.28,\yv) -- (2.00,\yv);
    \draw[Grid, line width=0.45pt] (2.55,\yv) -- (4.28,\yv);
    \node[anchor=east, font=\scriptsize, text=Slate] at (0.24,\yv) {\ylbl\%};
  }
  \draw[Navy, line width=0.7pt] (0.28,0) -- (0.28,4.30);
  \draw[Navy, line width=0.7pt] (0.28,0) -- (2.00,0);
  \draw[Navy, line width=0.7pt] (2.55,0) -- (2.55,4.30);
  \draw[Navy, line width=0.7pt] (2.55,0) -- (4.28,0);

  \node[font=\scriptsize\bfseries, text=Blue] at (0.48,-0.28) {$K{=}1$};
  \node[font=\scriptsize\bfseries, text=Orange] at (1.82,-0.28) {$K{=}4$};
  \node[font=\scriptsize\bfseries, text=Blue] at (2.75,-0.28) {$K{=}1$};
  \node[font=\scriptsize\bfseries, text=Orange] at (4.09,-0.28) {$K{=}4$};

  __JOINED_6__
  __JOINED_8__

  \node[font=\scriptsize\bfseries, text=AlertRed, anchor=west] at (1.86,0.16) {s7};
  \node[font=\scriptsize\bfseries, text=AlertRed, anchor=west] at (4.12,0.16) {s7};
  \node[font=\scriptsize, text=Slate, anchor=west] at (-0.35,-0.72) {Solid: 0--2 \enspace Dashed: 3--9 (\textcolor{AlertRed}{\textbf{s7 = 0\%}})};

  \draw[Grid, line width=0.8pt] (4.65,-0.75) -- (4.65,4.78);

  \node[font=\footnotesize\bfseries, text=Navy] at (8.10,4.68) {Paired $\Delta$ ($K{=}4 - K{=}1$, pp)};
  \draw[Grid, line width=0.45pt] (__XM30__,0.15) -- (__XM30__,4.15);
  \draw[Grid, line width=0.45pt] (__XM15__,0.15) -- (__XM15__,4.15);
  \draw[Navy, densely dashed, line width=0.85pt] (__X0__,0.15) -- (__X0__,4.15);
  \draw[Grid, line width=0.45pt] (__XP15__,0.15) -- (__XP15__,4.15);
  \draw[Navy, line width=0.7pt] (6.85,0.15) -- (9.49,0.15);

  \node[font=\scriptsize, text=Slate] at (__XM30__,-0.20) {$-30$};
  \node[font=\scriptsize, text=Slate] at (__XM15__,-0.20) {$-15$};
  \node[font=\scriptsize\bfseries, text=Navy] at (__X0__,-0.20) {$0$};
  \node[font=\scriptsize, text=Slate] at (__XP15__,-0.20) {$+15$};
  \node[font=\scriptsize, text=Slate] at (8.20,-0.72) {95\% CI (0--9) / $\pm$SD (0--2)};

  __JOINED_F__
\end{tikzpicture}
\end{document}
"""
    res_tex = (
        res_tex.replace("__JOINED_6__", "\n  ".join(lines_6x6))
        .replace("__JOINED_8__", "\n  ".join(lines_8x8))
        .replace("__JOINED_F__", "\n  ".join(forest_cmds))
        .replace("__XM30__", f"{fx(-30):.3f}")
        .replace("__XM15__", f"{fx(-15):.3f}")
        .replace("__X0__", f"{fx(0):.3f}")
        .replace("__XP15__", f"{fx(15):.3f}")
    )
    out["mg_results_summary"] = compile_tex("mg_results_summary", res_tex)

    # 6. Slide 8 Paired 8x8 Trajectory Cases from paired_8x8_cases.json with non-overlapping K/D/G corner labels + symbol legend!
    cases = json.loads((REPORT_DIR / "data" / "paired_8x8_cases.json").read_text())
    panel_cmds = []
    obj_fill = {2: "Wall", 4: "DoorCell", 5: "KeyCell", 8: "GoalCell"}
    obj_lbl = {4: "D", 5: "K", 8: "G"}
    for idx_p, (row, letter) in enumerate(zip(cases, "ABCD")):
        ox = idx_p * 3.05  # each 8x8 panel scaled by 0.33 -> 2.64 cm wide
        sc = 0.33
        grid = row["initial_grid"]
        w, h = len(grid), len(grid[0])
        label_cmds = []
        for gx in range(w):
            for gy in range(h):
                kind = int(grid[gx][gy][0])
                fc = obj_fill.get(kind, "Floor")
                px = ox + gx * sc
                py = (h - 1 - gy) * sc
                panel_cmds.append(f"\\fill[{fc}] ({px:.3f},{py:.3f}) rectangle ++({sc:.3f},{sc:.3f});")
                panel_cmds.append(f"\\draw[GridLine, line width=0.28pt] ({px:.3f},{py:.3f}) rectangle ++({sc:.3f},{sc:.3f});")
                if kind in obj_lbl:
                    # Place G in top-right corner (away from horizontal entry on left & centered circle), K/D in top-left with cell-colored halo!
                    lx = px + (0.76 * sc if kind == 8 else 0.25 * sc)
                    ly = py + 0.77 * sc
                    label_cmds.append(
                        f"\\node[font=\\tiny\\bfseries, text=Navy, fill={fc}, inner sep=0.45pt] at ({lx:.3f},{ly:.3f}) {{{obj_lbl[kind]}}};"
                    )
        pts = [(ox + (px + 0.5) * sc, (h - 1 - py + 0.5) * sc) for px, py in row["path"]]
        col = "Blue" if row["experiment"] == "baseline" else "Orange"
        coords = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts)
        panel_cmds.append(f"\\draw[{col}, line width=1.15pt, line join=round] {coords};")
        sx, sy = pts[0]
        ex, ey = pts[-1]
        panel_cmds.append(f"\\fill[StartDot] ({sx:.3f},{sy:.3f}) circle (1.45pt);")
        if row["success"]:
            panel_cmds.append(f"\\draw[{col}, line width=1.05pt, fill=white, fill opacity=0.60] ({ex:.3f},{ey:.3f}) circle (1.65pt);")
        else:
            panel_cmds.append(
                f"\\draw[AlertRed, line width=1.15pt] ({ex-0.065:.3f},{ey-0.065:.3f}) -- ({ex+0.065:.3f},{ey+0.065:.3f}) "
                f"({ex-0.065:.3f},{ey+0.065:.3f}) -- ({ex+0.065:.3f},{ey-0.065:.3f});"
            )
        # Draw K/D/G badges AFTER path and markers so they are never crossed out!
        panel_cmds.extend(label_cmds)
        k_val = 1 if row["experiment"] == "baseline" else 4
        status = f"Goal, {row['steps']} steps" if row["success"] else f"Timeout, {row['steps']} steps"
        pair_tag = "s0, r20022" if idx_p < 2 else "s2, r20002"
        panel_cmds.append(
            f"\\node[font=\\scriptsize\\bfseries, text=Navy, align=center] at ({ox + 4*sc:.3f},{h*sc + 0.36:.3f}) "
            f"{{{letter} ($K{{=}}{k_val}$, {pair_tag})\\\\{{\\tiny {status}}}}};"
        )

    cases_tex = r"""\documentclass[border=3pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{tikz}

\definecolor{Wall}{HTML}{556271}
\definecolor{Floor}{HTML}{F6F8FA}
\definecolor{GridLine}{HTML}{CBD5E1}
\definecolor{KeyCell}{HTML}{FBEBAD}
\definecolor{DoorCell}{HTML}{F0C386}
\definecolor{GoalCell}{HTML}{B9DFC6}
\definecolor{Navy}{HTML}{162D46}
\definecolor{Blue}{HTML}{25628C}
\definecolor{Orange}{HTML}{AA4D21}
\definecolor{Slate}{HTML}{475569}
\definecolor{StartDot}{HTML}{121B26}
\definecolor{AlertRed}{HTML}{991B1B}

\begin{document}
\begin{tikzpicture}[every node/.style={font=\sffamily}, scale=1.0]
  __PANELS__

  % Crisp symbol legend bar underneath
  \fill[StartDot] (1.35,-0.32) circle (1.5pt);
  \node[anchor=west, font=\scriptsize, text=Slate] at (1.48,-0.32) {Start};

  \draw[Blue, line width=1.05pt] (3.00,-0.32) circle (2.0pt);
  \node[anchor=west, font=\scriptsize, text=Slate] at (3.15,-0.32) {Goal reached};

  \draw[AlertRed, line width=1.1pt] (5.35,-0.38) -- (5.47,-0.26) (5.35,-0.26) -- (5.47,-0.38);
  \node[anchor=west, font=\scriptsize, text=Slate] at (5.56,-0.32) {Timeout ($H{=}640$)};

  \node[anchor=west, font=\scriptsize\bfseries, text=Navy] at (8.30,-0.32) {K / D / G:};
  \node[anchor=west, font=\scriptsize, text=Slate] at (9.45,-0.32) {Key / Door / Goal};
\end{tikzpicture}
\end{document}
""".replace("__PANELS__", "\n  ".join(panel_cmds))
    out["mg_paired_cases"] = compile_tex("mg_paired_cases", cases_tex)

    return out


# ---------------- OOXML Builders ---------------- #

class ShapeIdCounter:
    def __init__(self, start: int = 100):
        self.val = start

    def next(self) -> int:
        self.val += 1
        return self.val


def xml_runs(runs: list[tuple[str, float, str, bool]], default_font: str = "Arial", ea_font: str = "Hiragino Sans GB") -> str:
    """runs: [(text, pt_size, hex_color, bold), ...] — splits '\\n' into <a:br/> and CJK substrings into dedicated zh-CN runs."""
    parts = []
    for text, pt, color, bold in runs:
        sz = int(round(pt * 100))
        b_attr = ' b="1"' if bold else ' b="0"'
        rpr_en = (
            f'<a:rPr lang="en-US" altLang="zh-CN" sz="{sz}"{b_attr} dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="{default_font}"/><a:ea typeface="{ea_font}"/><a:cs typeface="{default_font}"/>'
            f'</a:rPr>'
        )
        rpr_zh = (
            f'<a:rPr lang="zh-CN" altLang="en-US" sz="{sz}"{b_attr} dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="{ea_font}"/><a:ea typeface="{ea_font}"/><a:cs typeface="{ea_font}"/>'
            f'</a:rPr>'
        )
        segments = str(text).split("\n")
        for s_idx, seg in enumerate(segments):
            if s_idx > 0:
                parts.append(f"<a:br>{rpr_en}</a:br>")
            if seg != "":
                for chunk in re.split(r"([\u4e00-\u9fff]+)", seg):
                    if not chunk:
                        continue
                    is_cjk = bool(re.search(r"[\u4e00-\u9fff]", chunk))
                    parts.append(f"<a:r>{rpr_zh if is_cjk else rpr_en}<a:t>{esc(chunk)}</a:t></a:r>")
    return "".join(parts)


def xml_para(
    runs: list[tuple[str, float, str, bool]],
    align: str = "l",
    space_before_pt: float = 0.0,
    space_after_pt: float = 3.0,
    line_pct: int = 114000,
    bullet: bool = False,
    bullet_color: str = "25628C",
) -> str:
    sb = int(round(space_before_pt * 100))
    sa = int(round(space_after_pt * 100))
    if bullet:
        mar_l = 165000
        indent = -165000
        bu_xml = (
            f'<a:buClr><a:srgbClr val="{bullet_color}"/></a:buClr>'
            f'<a:buSzPct val="100000"/>'
            f'<a:buFont typeface="Arial"/>'
            f'<a:buChar char="•"/>'
        )
    else:
        mar_l = 0
        indent = 0
        bu_xml = "<a:buNone/>"
    return (
        f'<a:p>'
        f'<a:pPr marL="{mar_l}" indent="{indent}" algn="{align}">'
        f'<a:lnSpc><a:spcPct val="{line_pct}"/></a:lnSpc>'
        f'<a:spcBef><a:spcPts val="{sb}"/></a:spcBef>'
        f'<a:spcAft><a:spcPts val="{sa}"/></a:spcAft>'
        f'{bu_xml}'
        f'</a:pPr>'
        f'{xml_runs(runs)}'
        f'</a:p>'
    )


def xml_card(
    ids: ShapeIdCounter,
    name: str,
    x: int,
    y: int,
    cx: int,
    cy: int,
    paragraphs_xml: list[str],
    fill_hex: str | None = "F8FAFC",
    border_hex: str | None = "CBD5E1",
    border_pt: float = 0.85,
    rounded: bool = True,
    pad_l_in: float = 0.13,
    pad_r_in: float = 0.13,
    pad_t_in: float = 0.09,
    pad_b_in: float = 0.09,
    anchor: str = "t",
) -> str:
    sid = ids.next()
    geom = (
        '<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val 2800"/></a:avLst></a:prstGeom>'
        if rounded
        else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
    )
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill>' if fill_hex else "<a:noFill/>"
    ln_w = int(round(border_pt * 12700))
    ln_xml = (
        f'<a:ln w="{ln_w}"><a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill></a:ln>'
        if border_hex
        else "<a:ln><a:noFill/></a:ln>"
    )
    return (
        f'<p:sp>'
        f'<p:nvSpPr><p:cNvPr id="{sid}" name="{esc(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>{geom}{fill_xml}{ln_xml}</p:spPr>'
        f'<p:txBody>'
        f'<a:bodyPr wrap="square" lIns="{emu(pad_l_in)}" tIns="{emu(pad_t_in)}" rIns="{emu(pad_r_in)}" bIns="{emu(pad_b_in)}" anchor="{anchor}"><a:noAutofit/></a:bodyPr>'
        f'<a:lstStyle/>'
        f'{"".join(paragraphs_xml)}'
        f'</p:txBody>'
        f'</p:sp>'
    )


def xml_table(
    ids: ShapeIdCounter,
    name: str,
    x: int,
    y: int,
    col_widths_in: list[float],
    row_heights_in: list[float],
    rows: list[list[str]],
    col_aligns: list[str] | None = None,
    font_pt: float = 10.2,
    header_pt: float | None = None,
    header_bg: str = "162D46",
    stripe_bg: str = "F4F7FA",
    highlight_rows: dict[int, str] | None = None,
    bold_rows: set[int] | None = None,
    bold_cols: set[int] | None = None,
) -> str:
    sid = ids.next()
    col_emus = [emu(w) for w in col_widths_in]
    row_emus = [emu(h) for h in row_heights_in]
    total_cx = sum(col_emus)
    total_cy = sum(row_emus)
    aligns = col_aligns or ["l"] + ["ctr"] * (len(col_widths_in) - 1)
    h_pt = header_pt or font_pt
    highlight_rows = highlight_rows or {}
    bold_rows = bold_rows or set()
    bold_cols = bold_cols or set()

    grid_xml = "".join(f'<a:gridCol w="{w}"/>' for w in col_emus)
    border_w = 6350  # 0.5 pt
    bdr_color = "CBD5E1"
    ln_xml = (
        f'<a:lnL w="{border_w}" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:srgbClr val="{bdr_color}"/></a:solidFill></a:lnL>'
        f'<a:lnR w="{border_w}" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:srgbClr val="{bdr_color}"/></a:solidFill></a:lnR>'
        f'<a:lnT w="{border_w}" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:srgbClr val="{bdr_color}"/></a:solidFill></a:lnT>'
        f'<a:lnB w="{border_w}" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:srgbClr val="{bdr_color}"/></a:solidFill></a:lnB>'
    )

    tr_list = []
    for r_idx, row in enumerate(rows):
        is_hdr = r_idx == 0
        rh = row_emus[r_idx]
        if is_hdr:
            bg = header_bg
            fg = "FFFFFF"
        elif r_idx in highlight_rows:
            bg = highlight_rows[r_idx]
            fg = "162D46"
        else:
            bg = "FFFFFF" if r_idx % 2 == 1 else stripe_bg
            fg = "1E293B"

        tc_list = []
        for c_idx, cell_text in enumerate(row):
            al = aligns[c_idx]
            pt = h_pt if is_hdr else font_pt
            is_bold = is_hdr or (r_idx in bold_rows) or (c_idx in bold_cols)
            cell_fg = fg
            if not is_hdr and "/ 0.0" in cell_text:
                cell_fg = "B91C1C"
                is_bold = True
            p_xml = xml_para(
                [(cell_text, pt, cell_fg, is_bold)],
                align=al,
                space_before_pt=0,
                space_after_pt=0,
                line_pct=108000,
            )
            tc_list.append(
                f'<a:tc>'
                f'<a:txBody><a:bodyPr/><a:lstStyle/>{p_xml}</a:txBody>'
                f'<a:tcPr marL="64000" marR="64000" marT="32000" marB="32000" anchor="ctr">'
                f'{ln_xml}'
                f'<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>'
                f'</a:tcPr>'
                f'</a:tc>'
            )
        tr_list.append(f'<a:tr h="{rh}">{"".join(tc_list)}</a:tr>')

    return (
        f'<p:graphicFrame>'
        f'<p:nvGraphicFramePr>'
        f'<p:cNvPr id="{sid}" name="{esc(name)}"/>'
        f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr>'
        f'<p:nvPr/>'
        f'</p:nvGraphicFramePr>'
        f'<p:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{total_cx}" cy="{total_cy}"/></p:xfrm>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
        f'<a:tbl>'
        f'<a:tblPr firstRow="0" bandRow="0"/>'
        f'<a:tblGrid>{grid_xml}</a:tblGrid>'
        f'{"".join(tr_list)}'
        f'</a:tbl>'
        f'</a:graphicData></a:graphic>'
        f'</p:graphicFrame>'
    )


def xml_fitted_pic(
    ids: ShapeIdCounter,
    name: str,
    rid: str,
    img_path: Path,
    box_x: int,
    box_y: int,
    box_cx: int,
    box_cy: int,
) -> str:
    pw, ph = png_size(img_path)
    scale = min(box_cx / pw, box_cy / ph)
    cx = int(round(pw * scale))
    cy = int(round(ph * scale))
    x = box_x + (box_cx - cx) // 2
    y = box_y + (box_cy - cy) // 2
    sid = ids.next()
    return (
        f'<p:pic>'
        f'<p:nvPicPr><p:cNvPr id="{sid}" name="{esc(name)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:ln><a:noFill/></a:ln></p:spPr>'
        f'</p:pic>'
    )


def template_header_and_footer_shapes(ids: ShapeIdCounter, title: str, slide_num: int, title_pt: float = 24.0) -> list[str]:
    tid = ids.next()
    bar_id = ids.next()
    num_id = ids.next()
    fld_guid = "{" + str(uuid.uuid4()).upper() + "}"
    sz = int(round(title_pt * 100))

    title_sp = (
        f'<p:sp>'
        f'<p:nvSpPr><p:cNvPr id="{tid}" name="Slide Title"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="311700" y="385000"/><a:ext cx="8520600" cy="540000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        f'<p:txBody>'
        f'<a:bodyPr spcFirstLastPara="1" wrap="square" lIns="91425" tIns="45700" rIns="91425" bIns="45700" anchor="b"><a:noAutofit/></a:bodyPr>'
        f'<a:lstStyle/>'
        f'<a:p><a:pPr marL="0" lvl="0" indent="0" algn="l"><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft><a:buNone/></a:pPr>'
        f'<a:r><a:rPr lang="en-US" altLang="zh-CN" sz="{sz}" b="1" dirty="0"><a:solidFill><a:srgbClr val="162D46"/></a:solidFill>'
        f'<a:latin typeface="Arial"/><a:ea typeface="PingFang SC"/><a:cs typeface="Arial"/></a:rPr><a:t>{esc(title)}</a:t></a:r>'
        f'</a:p>'
        f'</p:txBody>'
        f'</p:sp>'
    )

    grad_bar = (
        f'<p:sp>'
        f'<p:nvSpPr><p:cNvPr id="{bar_id}" name="Template Header Bar"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="370266" y="945714"/><a:ext cx="8460300" cy="72000"/></a:xfrm>'
        f'<a:prstGeom prst="parallelogram"><a:avLst><a:gd name="adj" fmla="val 83442"/></a:avLst></a:prstGeom>'
        f'<a:gradFill><a:gsLst>'
        f'<a:gs pos="0"><a:srgbClr val="FFFFFF"/></a:gs>'
        f'<a:gs pos="2280"><a:srgbClr val="FFFFFF"/></a:gs>'
        f'<a:gs pos="37000"><a:srgbClr val="DDCEB9"/></a:gs>'
        f'<a:gs pos="65000"><a:srgbClr val="825D1C"/></a:gs>'
        f'<a:gs pos="100000"><a:srgbClr val="114CB7"/></a:gs>'
        f'</a:gsLst><a:lin ang="10800025" scaled="0"/></a:gradFill>'
        f'<a:ln><a:noFill/></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody>'
        f'</p:sp>'
    )

    sld_num = (
        f'<p:sp>'
        f'<p:nvSpPr><p:cNvPr id="{num_id}" name="Slide Number"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldNum" idx="12"/></p:nvPr></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="8472458" y="4663217"/><a:ext cx="548700" cy="393600"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        f'<p:txBody><a:bodyPr spcFirstLastPara="1" wrap="square" lIns="91425" tIns="91425" rIns="91425" bIns="91425" anchor="ctr"><a:normAutofit/></a:bodyPr><a:lstStyle/>'
        f'<a:p><a:pPr marL="0" lvl="0" indent="0" algn="r"><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft><a:buNone/></a:pPr>'
        f'<a:fld id="{fld_guid}" type="slidenum"><a:rPr lang="en-US"/><a:t>{slide_num}</a:t></a:fld><a:endParaRPr lang="en-US"/></a:p>'
        f'</p:txBody>'
        f'</p:sp>'
    )
    return [title_sp, grad_bar, sld_num]


def wrap_slide_xml(shapes_xml: list[str]) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        + "".join(shapes_xml)
        + '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )


def build_notes_xml(slide_num: int, notes_lines: list[str]) -> str:
    paras = []
    for line in notes_lines:
        paras.append(
            f'<a:p><a:r><a:rPr lang="en-US" altLang="zh-CN" sz="1200" dirty="0">'
            f'<a:latin typeface="Arial"/><a:ea typeface="PingFang SC"/></a:rPr>'
            f'<a:t>{esc(line)}</a:t></a:r></a:p>'
        )
    fld_guid = "{" + str(uuid.uuid4()).upper() + "}"
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
        f'<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>'
        f'<p:sp><p:nvSpPr><p:cNvPr id="4" name="Slide Number Placeholder 3"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldNum" idx="5"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:fld id="{fld_guid}" type="slidenum"><a:rPr lang="en-US"/><a:t>{slide_num}</a:t></a:fld><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>'
        '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
    )


def build_deck(assets: dict[str, Path], out_pptx: Path, out_notes_md: Path) -> None:
    ids = ShapeIdCounter(100)
    slides_spec = []

    # ==================== SLIDE 1: TITLE (15s) ====================
    s1_fld = "{" + str(uuid.uuid4()).upper() + "}"
    s1_shapes = [
        # ctrTitle placeholder — separate centered <a:p> paragraphs so both lines are 100% centered!
        f'<p:sp>'
        f'<p:nvSpPr><p:cNvPr id="60" name="Title 1"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="ctrTitle"/></p:nvPr></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="640000" y="960000"/><a:ext cx="7864000" cy="1860000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        f'<p:txBody><a:bodyPr spcFirstLastPara="1" wrap="square" lIns="91425" tIns="91425" rIns="91425" bIns="91425" anchor="b"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
        + xml_para(
            [("Does Four-Frame History Improve", 31.0, "162D46", True)],
            align="ctr",
            space_after_pt=2.0,
            line_pct=110000,
        )
        + xml_para(
            [("DoorKey Navigation?", 31.0, "162D46", True)],
            align="ctr",
            space_after_pt=10.0,
            line_pct=110000,
        )
        + xml_para(
            [("Baseline Reproduction and Controlled Intervention on 24GB Linux", 15.0, "25628C", False)],
            align="ctr",
            space_after_pt=0.0,
            line_pct=115000,
        )
        + '</p:txBody></p:sp>',
        # subTitle placeholder — clean member names matching MiniGrid_Report.tex
        f'<p:sp>'
        f'<p:nvSpPr><p:cNvPr id="61" name="Subtitle 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="subTitle" idx="1"/></p:nvPr></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="640000" y="3020000"/><a:ext cx="7864000" cy="1480000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        f'<p:txBody><a:bodyPr spcFirstLastPara="1" wrap="square" lIns="91425" tIns="91425" rIns="91425" bIns="91425" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
        + xml_para(
            [("Track 1: MiniGrid DoorKey   •   AIAA 4220 Project 3", 15.0, "1E293B", True)],
            align="ctr",
            space_after_pt=9.0,
        )
        + xml_para(
            [
                ("Chenhui LIU", 14.5, "162D46", True),
                ("     •     ", 14.0, "64748B", False),
                ("Junhang SU", 14.5, "162D46", True),
            ],
            align="ctr",
            space_after_pt=8.0,
        )
        + xml_para(
            [("MiniGrid 3.1.0  •  Stable-Baselines3 2.7.0  •  PyTorch 2.7.1  •  Training Revision 23673df", 10.5, "64748B", False)],
            align="ctr",
            space_after_pt=0.0,
        )
        + '</p:txBody></p:sp>',
        # Official HKUST(GZ) top-right logo preserved from template slide1.xml
        '<p:pic>'
        '<p:nvPicPr><p:cNvPr id="67" name="HKUSTGZ Logo"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        '<p:blipFill><a:blip r:embed="rId3"><a:alphaModFix/></a:blip><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        '<p:spPr><a:xfrm><a:off x="6125225" y="70875"/><a:ext cx="3018773" cy="792600"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:ln><a:noFill/></a:ln></p:spPr>'
        '</p:pic>',
        # Slide number 1
        f'<p:sp>'
        f'<p:nvSpPr><p:cNvPr id="63" name="Slide Number"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldNum" idx="12"/></p:nvPr></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="8472458" y="4663217"/><a:ext cx="548700" cy="393600"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        f'<p:txBody><a:bodyPr spcFirstLastPara="1" wrap="square" lIns="91425" tIns="91425" rIns="91425" bIns="91425" anchor="ctr"><a:normAutofit/></a:bodyPr><a:lstStyle/>'
        f'<a:p><a:pPr marL="0" lvl="0" indent="0" algn="r"><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft><a:buNone/></a:pPr>'
        f'<a:fld id="{s1_fld}" type="slidenum"><a:rPr lang="en-US"/><a:t>1</a:t></a:fld><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>',
    ]
    slides_spec.append({
        "title": "Does Four-Frame History Improve DoorKey Navigation?",
        "layout": "slideLayout1.xml",
        "shapes": s1_shapes,
        "images": [("rId3", "../media/image2.png")],
        "timing": "15 s",
        "speaker": "Speaker 1 (Junhang SU)",
        "notes": [
            "Timing: 15 seconds (8-minute talk + 2-minute Q&A; 9 core slides + 4 backup slides).",
            "Speaker 1 (Junhang SU): Introduce our research question — whether concatenating the four most recent local observations improves sparse-reward DoorKey navigation under a controlled 1M-step PPO budget on 24GB Linux.",
            "Before final submission, append both student IDs next to Chenhui LIU and Junhang SU (matching MiniGrid_Report.tex README).",
        ],
    })

    # ==================== SLIDE 2: Task and testable hypothesis (30s) ====================
    s2_shapes = template_header_and_footer_shapes(ids, "Task and testable hypothesis", 2)
    s2_shapes.append(
        xml_card(
            ids, "Task Card", emu(0.42), emu(1.24), emu(4.74), emu(2.18),
            [
                xml_para([("Track 1 Task & Partial Observability", 12.5, "162D46", True)], space_after_pt=4.0),
                xml_para([("Environment: ", 10.8, "162D46", True), ("Train/validate on MiniGrid-DoorKey-6x6-v0; zero-shot transfer to 8x8-v0.", 10.8, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("Observation: ", 10.8, "162D46", True), ("Local 3×7×7 symbolic codes (object, color, state); no full map, direction, or mission.", 10.8, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("7 Discrete Actions: ", 10.8, "162D46", True), ("turn left/right, forward, pickup, drop, toggle, done.", 10.8, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("Primary Metric: ", 10.8, "162D46", True), ("Share of final 6×6 test episodes reaching the goal.", 10.8, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1",
        )
    )
    s2_shapes.append(
        xml_card(
            ids, "Hypothesis Card", emu(0.42), emu(3.58), emu(4.74), emu(1.34),
            [
                xml_para([("Primary Modification & Falsifiable Hypothesis", 12.0, "25628C", True)], space_after_pt=3.5),
                xml_para([("Hypothesis: ", 10.6, "162D46", True), ("Four recent frames (K=4) resolve ambiguous local views and raise mean final 6×6 success vs K=1.", 10.6, "1E293B", False)], space_after_pt=3.0),
                xml_para([("Refutation: ", 10.6, "AA4D21", True), ("Non-positive paired gain or seed-level uncertainty / 95% CI spanning zero.", 10.6, "334155", False)], space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C",
        )
    )
    s2_shapes.append(
        xml_card(
            ids, "Task Visual Frame", emu(5.32), emu(1.24), emu(4.28), emu(3.68),
            [xml_para([("", 6.0, "FFFFFF", False)], space_after_pt=0)],
            fill_hex="FFFFFF", border_hex="CBD5E1",
        )
    )
    s2_shapes.append(
        xml_fitted_pic(ids, "Task Diagram", "rId3", assets["mg_task_diagram"], emu(5.40), emu(1.31), emu(4.12), emu(3.54))
    )
    slides_spec.append({
        "title": "Task and testable hypothesis",
        "layout": "slideLayout3.xml",
        "shapes": s2_shapes,
        "images": [("rId3", "../media/mg_task_diagram.png")],
        "timing": "30 s",
        "speaker": "Speaker 1 (Junhang SU)",
        "notes": [
            "Timing: 30 seconds | Speaker 1 (Junhang SU).",
            "Explain the three sequential bottlenecks (pick up key K, toggle locked door D, reach goal G) under a forward-facing 3×7×7 symbolic view and sparse reward 1 - 0.9*t/H.",
            "State our single primary modification (K=4 frame stacking) and what evidence refutes the hypothesis (non-positive paired 6×6 gain or seed-level uncertainty / 95% CI spanning zero).",
            "Source: MiniGrid_Report.tex §1; Farama DoorKeyEnv documentation.",
        ],
    })

    # ==================== SLIDE 3: Exact baseline and technical understanding (60s) ====================
    s3_shapes = template_header_and_footer_shapes(ids, "Exact baseline and technical understanding", 3)
    s3_shapes.append(
        xml_card(
            ids, "Pipeline Frame", emu(0.42), emu(1.24), emu(9.18), emu(1.36),
            [xml_para([("", 6.0, "FFFFFF", False)], space_after_pt=0)],
            fill_hex="FFFFFF", border_hex="CBD5E1",
        )
    )
    s3_shapes.append(
        xml_fitted_pic(ids, "Pipeline Diagram", "rId3", assets["mg_pipeline"], emu(0.50), emu(1.29), emu(9.02), emu(1.26))
    )
    s3_shapes.append(
        xml_card(
            ids, "PPO Mechanics Card", emu(0.42), emu(2.76), emu(4.50), emu(2.16),
            [
                xml_para([("PPO Optimization & Native Task Logic", 12.0, "162D46", True)], space_after_pt=4.0),
                xml_para([("Symbolic encoding: ", 10.5, "162D46", True), ("Raw integer object/color/state codes passed without /255 scaling; 167,096 policy parameters.", 10.5, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("Hyperparameters: ", 10.5, "162D46", True), ("lr = 3×10⁻⁴, γ = 0.99, GAE λ = 0.95, clip = 0.2, 10 epochs/rollout, ent_coef = 0, vf_coef = 0.5.", 10.5, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("Reward purity: ", 10.5, "162D46", True), ("Sparse native reward 1 − 0.9 t/H on goal (0 on failure); no shaping or normalization.", 10.5, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1",
        )
    )
    s3_shapes.append(
        xml_card(
            ids, "Setup Attribution Card", emu(5.08), emu(2.76), emu(4.52), emu(2.16),
            [
                xml_para([("24GB Linux Setup & Disclosed Adaptation", 12.0, "25628C", True)], space_after_pt=4.0),
                xml_para([("Source: ", 10.5, "162D46", True), ("Official Farama MiniGrid SB3 tutorial + SB3 2.7.0 PPO.", 10.5, "334155", False)], bullet=True, space_after_pt=3.2),
                xml_para([("Budget alignment: ", 10.5, "AA4D21", True), ("n_steps = 2,000, batch_size = 100 (vs 2,048/64) align complete updates with 50k ckpts & 1M steps.", 10.5, "334155", False)], bullet=True, space_after_pt=3.2),
                xml_para([("Freeze & Hardware: ", 10.5, "162D46", True), ("24GB Xeon Platinum 8352V (Linux, 1 thread/job); Python 3.11.18, MiniGrid 3.1.0, Gymnasium 1.2.0, PyTorch 2.7.1, NumPy 2.2.6, rev 23673df.", 10.2, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C",
        )
    )
    slides_spec.append({
        "title": "Exact baseline and technical understanding",
        "layout": "slideLayout3.xml",
        "shapes": s3_shapes,
        "images": [("rId3", "../media/mg_pipeline.png")],
        "timing": "60 s",
        "speaker": "Speaker 1 (Junhang SU)",
        "notes": [
            "Timing: 60 seconds | Speaker 1 (Junhang SU).",
            "Walk through the exact wrapper and CNN architecture from the Farama MiniGrid tutorial: ImgObsWrapper + VecTransposeImage produce 3×7×7 symbolic codes (no /255); three 2×2 stride-1 convolutions (16, 32, 64) feed 128 shared features and separate [64, 64] actor/critic heads.",
            "Highlight our disclosed implementation choice: rollout=2,000 and minibatch=100 (rather than 2,048/64) so complete PPO updates align with 50k checkpoints and exactly 1,000,000 steps.",
            "Source: MiniGrid_Report.tex §2.1–2.2; configs/baseline.yaml; src/feature_extractor.py.",
        ],
    })

    # ==================== SLIDE 4: Baseline reproduction evidence (60s) ====================
    s4_shapes = template_header_and_footer_shapes(ids, "Baseline reproduction evidence", 4)
    s4_shapes.append(
        xml_card(
            ids, "Baseline 6x6 Card", emu(0.42), emu(1.24), emu(2.94), emu(1.20),
            [
                xml_para([("Baseline Final 6×6 Success", 10.8, "25628C", True)], space_after_pt=2.0),
                xml_para([("95.0% ± 4.6%", 17.5, "162D46", True)], space_after_pt=2.0),
                xml_para([("Seeds 0–2: 99%, 96%, 90%", 9.5, "334155", False)], space_after_pt=1.0),
                xml_para([("First ≥80%: 100/100/150k | AUC 0.893", 9.2, "475569", False)], space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    s4_shapes.append(
        xml_card(
            ids, "Baseline 8x8 Card", emu(3.52), emu(1.24), emu(2.94), emu(1.20),
            [
                xml_para([("Zero-Shot 8×8 Transfer", 10.8, "162D46", True)], space_after_pt=2.0),
                xml_para([("50.7% ± 30.0%", 17.5, "162D46", True)], space_after_pt=2.0),
                xml_para([("Seeds 0–2: 50%, 81%, 21%", 9.5, "334155", False)], space_after_pt=1.0),
                xml_para([("Return: 0.494 ± 0.291 | Med. steps: 16.7 ± 2.1", 8.9, "475569", False)], space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    s4_shapes.append(
        xml_card(
            ids, "Audit Card", emu(6.62), emu(1.24), emu(2.98), emu(1.20),
            [
                xml_para([("Same-Host 24GB Rerun Audit", 10.8, "AA4D21", True)], space_after_pt=2.0),
                xml_para([("Policy, Optimizer & Trajectory", 11.4, "162D46", True)], space_after_pt=2.0),
                xml_para([("6 run pairs: 120 ckpts + 6 finals", 9.5, "334155", False)], space_after_pt=1.0),
                xml_para([("12,000 val + 1,200 test eps matched", 9.2, "475569", False)], space_after_pt=0.0),
            ],
            fill_hex="FDF3EC", border_hex="AA4D21", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    # Validation curves frame (y = 2.60 .. 4.92, gap = 0.16")
    s4_shapes.append(
        xml_card(
            ids, "Val Curve Frame", emu(0.42), emu(2.60), emu(9.18), emu(2.32),
            [xml_para([("", 6.0, "FFFFFF", False)], space_after_pt=0)],
            fill_hex="FFFFFF", border_hex="CBD5E1",
        )
    )
    s4_shapes.append(
        xml_fitted_pic(ids, "Validation Curves", "rId3", assets["mg_validation_primary"], emu(0.56), emu(2.65), emu(8.90), emu(1.94))
    )
    s4_shapes.append(
        xml_card(
            ids, "Val Caption", emu(0.56), emu(4.62), emu(8.90), emu(0.24),
            [
                xml_para(
                    [
                        ("Traceability: ", 8.8, "162D46", True),
                        ("Seeds 0–2 (dashed/dash-dot/dotted), mean ± 1 SD (100 resets/50k). Empty-16x16 tutorial; 24GB Linux archive (rev 23673df).", 8.8, "475569", False),
                    ],
                    align="ctr",
                    space_after_pt=0.0,
                )
            ],
            fill_hex=None, border_hex=None, pad_l_in=0.01, pad_r_in=0.01, pad_t_in=0.01, pad_b_in=0.01,
        )
    )
    slides_spec.append({
        "title": "Baseline reproduction evidence",
        "layout": "slideLayout3.xml",
        "shapes": s4_shapes,
        "images": [("rId3", "../media/mg_validation_primary.png")],
        "timing": "60 s",
        "speaker": "Speaker 1 (Junhang SU)",
        "notes": [
            "Timing: 60 seconds | Speaker 1 (Junhang SU).",
            "Present the 24GB Linux baseline reproduction across seeds 0–2: 99%, 96%, and 90% on 6×6 (mean 95.0% ± 4.6%), crossing 80% validation by 100k–150k steps; zero-shot 8×8 transfer is 50%, 81%, and 21% (50.7% ± 30.0%).",
            "Emphasize our sanity check: an independent same-host rerun on the 24GB Linux server matched policy parameters, optimizer states, all 120 periodic checkpoints, 12,000 validation episodes, and 1,200 final test trajectories across all 6 primary runs.",
            "Source: MiniGrid_Report.tex §2.2–2.3, Fig. 1; data/validation_primary.csv.",
        ],
    })

    # ==================== SLIDE 5: One controlled modification (60s) ====================
    s5_shapes = template_header_and_footer_shapes(ids, "One controlled modification", 5)
    # Direct crisp vector-rendered diagram without redundant outer wrapper border; top & bottom align with right column!
    s5_shapes.append(
        xml_fitted_pic(ids, "Modification Diagram", "rId3", assets["mg_modification"], emu(0.42), emu(1.24), emu(5.12), emu(3.68))
    )
    s5_shapes.append(
        xml_table(
            ids, "Modification Comparison Table",
            emu(5.70), emu(1.24),
            [1.34, 1.28, 1.28],
            [0.35, 0.42, 0.37, 0.37, 0.39],
            [
                ["Component", "K = 1 (Baseline)", "K = 4 (Modified)"],
                ["Input tensor", "3×7×7 current", "12×7×7 (4 frames)"],
                ["Episode reset", "Current frame", "Clear + zero-pad"],
                ["Policy params", "167,096", "167,672 (+576)"],
                ["Reward & PPO", "Native + PPO", "Identical"],
            ],
            col_aligns=["l", "ctr", "ctr"],
            font_pt=9.8,
            bold_cols={0},
        )
    )
    # y_table_end = 1.24 + 1.90 = 3.14; gap = 0.16" -> y_card = 3.30, h = 1.62 -> y_end = 4.92!
    s5_shapes.append(
        xml_card(
            ids, "Mod Rationale Card", emu(5.70), emu(3.30), emu(3.90), emu(1.62),
            [
                xml_para([("Mechanism, Control & Scope (Handbook §3.1)", 11.2, "162D46", True)], space_after_pt=3.5),
                xml_para([("Why K=4 helps: ", 10.2, "25628C", True), ("Ordered history (t−3 → t) exposes movement, rotation, pickup, and door-toggle transitions.", 10.2, "334155", False)], bullet=True, space_after_pt=3.0),
                xml_para([("Combined intervention: ", 10.2, "AA4D21", True), ("Wider Conv1 adds 576 weights (+0.34%); deeper layers, PPO hyperparameters, and seeds stay fixed.", 10.2, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="FDF3EC", border_hex="AA4D21",
        )
    )
    slides_spec.append({
        "title": "One controlled modification",
        "layout": "slideLayout3.xml",
        "shapes": s5_shapes,
        "images": [("rId3", "../media/mg_modification.png")],
        "timing": "60 s",
        "speaker": "Speaker 1 (Junhang SU) → handoff to Speaker 2 (Chenhui LIU)",
        "notes": [
            "Timing: 60 seconds | Speaker 1 (Junhang SU), then hand off to Speaker 2 (Chenhui LIU) for protocol & results.",
            "Show how K=4 concatenates the four most recent 3×7×7 observations along the channel axis from oldest to newest, clearing history and zero-padding on episode reset.",
            "Explicitly note the handbook option (§3.1 Memory: frame stacking) and disclose the 576 extra Conv1 weights (167,096 → 167,672), so we interpret K=4 as a bounded combined intervention.",
            "Source: MiniGrid_Report.tex §3; configs/frame_stack.yaml; src/environments.py.",
        ],
    })

    # ==================== SLIDE 6: Controlled experimental protocol (60s) ====================
    s6_shapes = template_header_and_footer_shapes(ids, "Controlled experimental protocol", 6)
    # Left table: y=1.24, heights sum = 2.18 -> y_end = 3.42
    s6_shapes.append(
        xml_table(
            ids, "Evaluation Splits Table",
            emu(0.42), emu(1.24),
            [1.50, 1.28, 2.14],
            [0.36, 0.62, 0.58, 0.62],
            [
                ["Evaluation Set", "Reset Seeds", "Episodes & Scope"],
                ["Validation", "10000–10099", "100 eps on 6×6 / 50k steps (RNG-isolated, outside budget)"],
                ["Original Final Test", "20000–20099", "100 eps per policy & map size at 1M endpoint"],
                ["Reserved Final Test", "40000–40499", "500 eps per policy & map size on same 20 frozen finals"],
            ],
            col_aligns=["l", "ctr", "l"],
            font_pt=10.0,
            bold_cols={0},
        )
    )
    # Left bottom card: y = 3.42 + 0.16 = 3.58, h = 1.34 -> y_end = 4.92
    s6_shapes.append(
        xml_card(
            ids, "Protocol Endpoint Note", emu(0.42), emu(3.58), emu(4.92), emu(1.34),
            [
                xml_para([("Strict Endpoint & Shared Reset Control", 11.5, "25628C", True)], space_after_pt=3.5),
                xml_para([("Matched budget & resets: ", 10.3, "162D46", True), ("1,000,000 steps/seed on 6×6; seeds 0–2 (required) + 3–9 (extension) share identical reset lists.", 10.3, "334155", False)], bullet=True, space_after_pt=3.0),
                xml_para([("No cherry-picking: ", 10.3, "AA4D21", True), ("Final claims load final.zip deterministically (never validation-best); 8×8 is pure zero-shot.", 10.3, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C",
        )
    )
    # Right top card: y = 1.24, h = 1.88 -> y_end = 3.12
    s6_shapes.append(
        xml_card(
            ids, "Metrics Card", emu(5.50), emu(1.24), emu(4.10), emu(1.88),
            [
                xml_para([("Primary & Secondary Metrics", 11.8, "162D46", True)], space_after_pt=4.0),
                xml_para([("Primary metric: ", 10.4, "162D46", True), ("Final 6×6 goal success rate (%).", 10.4, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("Transfer & efficiency: ", 10.4, "162D46", True), ("Zero-shot 8×8 success (%), mean return, mean of per-policy successful-step medians.", 10.4, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("Training dynamics: ", 10.4, "162D46", True), ("Normalized val AUC (50k–1M), first checkpoint ≥80% (10³ steps), wall time (min).", 10.4, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1",
        )
    )
    # Right bottom card: y = 3.12 + 0.16 = 3.28, h = 1.64 -> y_end = 4.92 (exact bottom alignment!)
    s6_shapes.append(
        xml_card(
            ids, "Statistical Units Card", emu(5.50), emu(3.28), emu(4.10), emu(1.64),
            [
                xml_para([("Statistical Units & Resampling", 11.8, "25628C", True)], space_after_pt=4.0),
                xml_para([("Independent unit = training seed: ", 10.4, "162D46", True), ("Evaluation episodes are nested within policies; periodic checkpoints are correlated.", 10.4, "334155", False)], bullet=True, space_after_pt=3.5),
                xml_para([("Uncertainty: ", 10.4, "162D46", True), ("Sample SD over seeds 0–2; 20,000 paired percentile bootstrap draws over seeds 0–9 (seed 20261101).", 10.4, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1",
        )
    )
    slides_spec.append({
        "title": "Controlled experimental protocol",
        "layout": "slideLayout3.xml",
        "shapes": s6_shapes,
        "images": [],
        "timing": "60 s",
        "speaker": "Speaker 2 (Chenhui LIU)",
        "notes": [
            "Timing: 60 seconds | Speaker 2 (Chenhui LIU).",
            "Explain how training, validation, and final testing are strictly separated: validation runs in an isolated env preserving training RNG states and outside the 1M step budget; final claims use only final.zip.",
            "Highlight the two-tier design in the latest report: required paired seeds 0–2 plus extension seeds 0–9, tested on both the 100 original resets (20000–20099) and 500 reserved resets (40000–40499) per policy and map size.",
            "Source: MiniGrid_Report.tex §4.",
        ],
    })

    # ==================== SLIDE 7: Quantitative results and interpretation (90s) ====================
    s7_shapes = template_header_and_footer_shapes(ids, "Quantitative results and interpretation", 7)
    # Complete 7-data-row table (3-seed 6x6, 3-seed 8x8, 3-seed Val AUC + ALL 4 10-seed rows from Report Table 2!)
    # y=1.24, heights: 0.32 + 7 * 0.35 = 2.77 -> y_end = 4.01
    s7_shapes.append(
        xml_table(
            ids, "Quantitative Summary Table",
            emu(0.42), emu(1.24),
            [1.46, 0.74, 0.74, 1.54],
            [0.32, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35],
            [
                ["Cohort / Split", "K = 1", "K = 4", "Paired Δ (SD / 95% CI)"],
                ["Seeds 0–2, 6×6 (100)", "95.0%", "96.7%", "+1.7 ± 8.1 pp"],
                ["Seeds 0–2, 8×8 (100)", "50.7%", "44.0%", "−6.7 ± 29.5 pp"],
                ["Seeds 0–2, Val AUC", "0.893", "0.634", "−0.258 ± 0.373"],
                ["Seeds 0–9, 6×6 (100)", "92.5%", "85.5%", "−7.0 [−27.2, +5.3] pp"],
                ["Seeds 0–9, 8×8 (100)", "58.1%", "38.8%", "−19.3 [−35.1, −3.6] pp"],
                ["Seeds 0–9, 6×6 (500)", "94.3%", "86.1%", "−8.2 [−29.3, +4.5] pp"],
                ["Seeds 0–9, 8×8 (500)", "56.5%", "40.2%", "−16.2 [−33.3, +1.0] pp"],
            ],
            col_aligns=["l", "ctr", "ctr", "ctr"],
            font_pt=8.9,
            header_pt=9.1,
            highlight_rows={1: "EFF5FA", 5: "FDF3EC", 7: "FDF3EC"},
            bold_cols={0},
        )
    )
    # Right chart frame: x = 0.42 + 4.48 + 0.16 = 5.06, w = 4.54, y = 1.24, h = 2.77 -> y_end = 4.01!
    s7_shapes.append(
        xml_card(
            ids, "Results Chart Frame", emu(5.06), emu(1.24), emu(4.54), emu(2.77),
            [xml_para([("", 6.0, "FFFFFF", False)], space_after_pt=0)],
            fill_hex="FFFFFF", border_hex="CBD5E1",
        )
    )
    s7_shapes.append(
        xml_fitted_pic(ids, "Results Summary Chart", "rId3", assets["mg_results_summary"], emu(5.12), emu(1.29), emu(4.42), emu(2.67))
    )
    # Bottom banner: y = 4.01 + 0.15 = 4.16, h = 0.78 -> y_end = 4.94
    s7_shapes.append(
        xml_card(
            ids, "Results Interpretation Banner", emu(0.42), emu(4.16), emu(9.18), emu(0.78),
            [
                xml_para(
                    [
                        ("Hypothesis Test: ", 10.6, "162D46", True),
                        ("On seeds 0–2, the +1.7 pp 6×6 gain is small vs 8.1 pp SD and comes with slower 80% crossing (450.0k vs 116.7k) and longer paths (8×8: 27.8 vs 16.7 steps). ", 10.1, "1E293B", False),
                        ("Over 10 seeds, K=4 improves 7/10 original 6×6 pairs but seed 7 reaches 0%, while 8×8 transfer drops −19.3 pp (100) and −16.2 pp (500 reserved).", 10.1, "AA4D21", True),
                    ],
                    space_after_pt=0.0,
                    line_pct=112000,
                )
            ],
            fill_hex="F8FAFC", border_hex="25628C", pad_t_in=0.06, pad_b_in=0.06, anchor="ctr",
        )
    )
    slides_spec.append({
        "title": "Quantitative results and interpretation",
        "layout": "slideLayout3.xml",
        "shapes": s7_shapes,
        "images": [("rId3", "../media/mg_results_summary.png")],
        "timing": "90 s",
        "speaker": "Speaker 2 (Chenhui LIU)",
        "notes": [
            "Timing: 90 seconds | Speaker 2 (Chenhui LIU).",
            "Compare effect size against seed variation: on the prescribed 3 seeds, K=4 edges K=1 by +1.7 pp on 6×6 (96.7% vs 95.0%, paired diffs −7, +3, +9 pp, SD 8.1 pp), while losing −6.7 pp on 8×8 (−36, −7, +23 pp) and taking longer to cross 80% validation (450.0k vs 116.7k steps).",
            "Include all four 10-seed comparisons from Table 2: on 6×6, K=4 wins 7/10 original and 6/10 reserved pairs, but seed 7 reaches 0% throughout, making mean Δ −7.0 pp and −8.2 pp (both CIs span zero). On 8×8, K=4 loses 8/10 original (−19.3 pp, CI [−35.1, −3.6]) and 7/10 reserved pairs (−16.2 pp, CI [−33.3, +1.0]).",
            "Source: MiniGrid_Report.tex §5.1–5.2, Tables 1–3; data/linux_paired_summary.csv.",
        ],
    })

    # ==================== SLIDE 8: Successes, failures and limitations (90s) ====================
    s8_shapes = template_header_and_footer_shapes(ids, "Successes, failures and limitations", 8)
    # Top row: BOTH Cases Frame and Stage Funnel Table span y = 1.24 .. 3.52 (h = 2.28")!
    s8_shapes.append(
        xml_card(
            ids, "Cases Frame", emu(0.42), emu(1.24), emu(6.02), emu(2.28),
            [
                xml_para(
                    [("Paired 8×8 Transfer Outcomes at 1M Endpoint (Same Layout & Start per Pair)", 9.6, "162D46", True)],
                    align="ctr",
                    space_after_pt=0.0,
                )
            ],
            fill_hex="FFFFFF", border_hex="CBD5E1", pad_t_in=0.05,
        )
    )
    s8_shapes.append(
        xml_fitted_pic(ids, "Paired Transfer Cases", "rId3", assets["mg_paired_cases"], emu(0.50), emu(1.48), emu(5.86), emu(1.98))
    )
    # Stage Funnel Table: x = 6.60 (gap 0.16"), w = 3.00, heights: 0.36 + 4 * 0.48 = 2.28 -> y_end = 3.52!
    s8_shapes.append(
        xml_table(
            ids, "Stage Funnel Table",
            emu(6.60), emu(1.24),
            [1.56, 0.72, 0.72],
            [0.36, 0.48, 0.48, 0.48, 0.48],
            [
                ["8×8 Stage (300 eps)", "K = 1", "K = 4"],
                ["Picked up key", "278", "239"],
                ["Opened door", "217", "192"],
                ["Crossed doorway", "161", "156"],
                ["Reached goal", "152", "132"],
            ],
            col_aligns=["l", "ctr", "ctr"],
            font_pt=10.0,
            highlight_rows={1: "FDF3EC", 4: "EFF5FA"},
            bold_cols={0},
        )
    )
    # Bottom row: y = 3.52 + 0.16 = 3.68, h = 1.25 -> y_end = 4.93; horizontal gap 0.16"
    s8_shapes.append(
        xml_card(
            ids, "Diagnosis Card", emu(0.42), emu(3.68), emu(4.51), emu(1.25),
            [
                xml_para([("Failure Modes & Demo Video Scope", 11.0, "162D46", True)], space_after_pt=2.5),
                xml_para([("Pre-pickup timeout: ", 9.8, "AA4D21", True), ("B stalls at start; across 300 eps, K=4 reaches pickup less often (239 vs 278).", 9.8, "334155", False)], bullet=True, space_after_pt=2.0),
                xml_para([("Post-door & demo note: ", 9.8, "25628C", True), ("C opens D then stalls before crossing (goal|cross: 94.4% vs 84.6%). 58s clip replays historical-cohort 8×8 pairs.", 9.6, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1", pad_t_in=0.06, pad_b_in=0.06,
        )
    )
    s8_shapes.append(
        xml_card(
            ids, "Limitations Card", emu(5.09), emu(3.68), emu(4.51), emu(1.25),
            [
                xml_para([("Limitations & Concrete Next Diagnostics", 11.0, "25628C", True)], space_after_pt=2.5),
                xml_para([("Next diagnostics: ", 9.8, "162D46", True), ("Count near-key visits & pickup attempts before K; measure doorway entry & goal progress after D.", 9.8, "334155", False)], bullet=True, space_after_pt=2.0),
                xml_para([("Confounds: ", 9.8, "162D46", True), ("Wide 10-seed CIs, +576 Conv1 weights, coupled 8×8 layout + horizon shift, finite layout overlap.", 9.8, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C", pad_t_in=0.06, pad_b_in=0.06,
        )
    )
    slides_spec.append({
        "title": "Successes, failures and limitations",
        "layout": "slideLayout3.xml",
        "shapes": s8_shapes,
        "images": [("rId3", "../media/mg_paired_cases.png")],
        "timing": "90 s (incl. 58s demo clip)",
        "speaker": "Speaker 2 (Chenhui LIU)",
        "notes": [
            "Timing: 90 seconds (including the 58s recorded replay MiniGrid_DoorKey_Demo.mp4 when shown) | Speaker 2 (Chenhui LIU).",
            "Walk through the two opposing 8×8 pairs from Fig. 2: on seed 0 / reset 20022, K=1 reaches the goal in 17 steps (A) while K=4 stays at start and times out before pickup (B). On seed 2 / reset 20002, K=1 picks up K and opens D but stalls in front of D without crossing (C), whereas K=4 crosses and reaches G in 27 steps (D).",
            "Note clearly if playing MiniGrid_DoorKey_Demo.mp4: that 58s video was rendered from the earlier historical cohort (seed 0, resets 20000 & 20008; historical summary table at 0:41), whereas the slide figures and funnel show the audited 24GB Linux cohort.",
            "Source: MiniGrid_Report.tex §6, Fig. 2, Table 4; data/paired_8x8_cases.json; data/linux_funnel.json.",
        ],
    })

    # ==================== SLIDE 9: Conclusion and questions (15s + 2m Q&A) ====================
    s9_shapes = template_header_and_footer_shapes(ids, "Conclusion and questions", 9)
    # Top 3 KPI callout cards (y = 1.24 .. 2.34, h = 1.10", gaps = 0.16")
    s9_shapes.append(
        xml_card(
            ids, "KPI 1", emu(0.42), emu(1.24), emu(2.95), emu(1.10),
            [
                xml_para([("24GB Linux Audit", 10.5, "25628C", True)], space_after_pt=2.0),
                xml_para([("6 / 6 Pairs Reproduced", 14.5, "162D46", True)], space_after_pt=2.0),
                xml_para([("120 ckpts, 12k val & 1.2k test eps", 9.4, "475569", False)], space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    s9_shapes.append(
        xml_card(
            ids, "KPI 2", emu(3.53), emu(1.24), emu(2.95), emu(1.10),
            [
                xml_para([("Required 3-Seed 6×6", 10.5, "162D46", True)], space_after_pt=2.0),
                xml_para([("+1.7 ± 8.1 pp", 15.5, "162D46", True)], space_after_pt=2.0),
                xml_para([("96.7% vs 95.0% (8×8: −6.7 ± 29.5 pp)", 9.3, "475569", False)], space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    s9_shapes.append(
        xml_card(
            ids, "KPI 3", emu(6.64), emu(1.24), emu(2.96), emu(1.10),
            [
                xml_para([("10-Seed Extension (0–9)", 10.5, "AA4D21", True)], space_after_pt=2.0),
                xml_para([("No Persistent Gain", 14.5, "AA4D21", True)], space_after_pt=2.0),
                xml_para([("6×6: −7.0 / −8.2 pp | 8×8: −19.3 / −16.2", 9.2, "475569", False)], space_after_pt=0.0),
            ],
            fill_hex="FDF3EC", border_hex="AA4D21", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    # Middle card: y = 2.50 .. 3.64 (h = 1.14")
    s9_shapes.append(
        xml_card(
            ids, "Takeaway & Next Step Card", emu(0.42), emu(2.50), emu(9.18), emu(1.14),
            [
                xml_para([("What the Comparison Establishes & Next Controlled Diagnostic", 11.8, "162D46", True)], space_after_pt=3.0),
                xml_para([("10-seed 95% CIs: ", 10.2, "162D46", True), ("6×6 is [−27.2, +5.3] pp (100) & [−29.3, +4.5] pp (500 reserved); 8×8 is [−35.1, −3.6] pp (100) & [−33.3, +1.0] pp (500 reserved).", 10.2, "334155", False)], bullet=True, space_after_pt=2.5),
                xml_para([("Next control: ", 10.2, "AA4D21", True), ("Evaluate a 12×7×7 repeated-current-frame stack (4 × Iₜ) to isolate temporal history from the +576 Conv1 parameter increase.", 10.2, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    # Bottom card: y = 3.80 .. 4.93 (h = 1.13")
    s9_shapes.append(
        xml_card(
            ids, "Team & Q&A Card", emu(0.42), emu(3.80), emu(9.18), emu(1.13),
            [
                xml_para([("Team Contributions & Technical Q&A (2 Minutes — Both Members Ready Across Full Project)", 11.4, "25628C", True)], space_after_pt=3.0),
                xml_para([("Junhang SU: ", 10.2, "162D46", True), ("Set up the code repository structure; conducted and optimized baseline run; drafted the report; crafted the presentation.  (See Backups 10–13.)", 10.2, "334155", False)], bullet=True, space_after_pt=2.0),
                xml_para([("Chenhui LIU: ", 10.2, "162D46", True), ("Reran the whole experiments and analyzed the results; revised and finalized the report.", 10.2, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C", pad_t_in=0.07, pad_b_in=0.07,
        )
    )
    slides_spec.append({
        "title": "Conclusion and questions",
        "layout": "slideLayout3.xml",
        "shapes": s9_shapes,
        "images": [],
        "timing": "15 s (+ 2 min Q&A)",
        "speaker": "Both Speakers (Chenhui LIU & Junhang SU)",
        "notes": [
            "Timing: 15 seconds conclusion + 2 minutes Q&A | Both team members.",
            "State the calibrated conclusion clearly: exact reproducibility on 24GB Linux, no persistent endpoint or transfer gain from 4-frame history across 10 seeds, and a concrete repeated-frame (4 × Iₜ) control to isolate the +576 first-layer weights.",
            "Source: MiniGrid_Report.tex §7 & Appendix A.",
        ],
    })

    # ==================== SLIDE 10: Backup — 3-seed primary table & funnel ====================
    s10_shapes = template_header_and_footer_shapes(ids, "Backup: three-seed primary metrics and 8×8 stage funnel", 10, title_pt=21.5)
    # Left table: y = 1.24, heights: 0.36 + 9 * 0.37 = 3.69 -> y_end = 4.93!
    s10_shapes.append(
        xml_table(
            ids, "Report Table 1 Full",
            emu(0.42), emu(1.24),
            [2.52, 1.36, 1.36],
            [0.36] + [0.37] * 9,
            [
                ["Metric (Seeds 0–2, mean ± SD)", "K = 1", "K = 4"],
                ["6×6 success (%)", "95.0 ± 4.6", "96.7 ± 4.0"],
                ["8×8 success (%)", "50.7 ± 30.0", "44.0 ± 30.0"],
                ["6×6 mean return", "0.920 ± 0.044", "0.927 ± 0.050"],
                ["8×8 mean return", "0.494 ± 0.291", "0.425 ± 0.293"],
                ["6×6 median successful steps", "12.0 ± 0.0", "15.2 ± 3.8"],
                ["8×8 median successful steps", "16.7 ± 2.1", "27.8 ± 13.2"],
                ["Normalized validation AUC", "0.893 ± 0.031", "0.634 ± 0.365"],
                ["First ≥80% (10³ steps, 3/3)", "116.7 ± 28.9", "450.0 ± 346.4"],
                ["Wall-clock time (min, shared)", "39.6 ± 0.6", "41.6 ± 4.1"],
            ],
            col_aligns=["l", "ctr", "ctr"],
            font_pt=9.5,
            bold_cols={0},
        )
    )
    # Right table: x = 5.82 (gap 0.16"), y = 1.24, heights: 0.36 + 5 * 0.39 = 2.31 -> y_end = 3.55
    s10_shapes.append(
        xml_table(
            ids, "Stage & Conditional Funnel Breakdown",
            emu(5.82), emu(1.24),
            [1.96, 0.91, 0.91],
            [0.36, 0.39, 0.39, 0.39, 0.39, 0.39],
            [
                ["8×8 Stage & Cond. Rate", "K = 1", "K = 4"],
                ["Key pickup (of 300)", "92.7%", "79.7%"],
                ["Open | picked key", "78.1%", "80.3%"],
                ["Cross | opened door", "74.2%", "81.3%"],
                ["Goal | crossed door", "94.4%", "84.6%"],
                ["Overall goal (of 300)", "50.7%", "44.0%"],
            ],
            col_aligns=["l", "ctr", "ctr"],
            font_pt=9.5,
            bold_cols={0},
        )
    )
    # Right bottom card: y = 3.55 + 0.16 = 3.71, h = 1.22 -> y_end = 4.93 (exact bottom alignment!)
    s10_shapes.append(
        xml_card(
            ids, "Seed 0-2 Detail Note", emu(5.82), emu(3.71), emu(3.78), emu(1.22),
            [
                xml_para([("Seed-Level Values (Seeds 0, 1, 2)", 10.8, "162D46", True)], space_after_pt=3.0),
                xml_para([("6×6 K=1 vs K=4: ", 9.6, "162D46", True), ("99/96/90% vs 92/99/99%.", 9.6, "334155", False)], bullet=True, space_after_pt=2.0),
                xml_para([("8×8 K=1 vs K=4: ", 9.6, "162D46", True), ("50/81/21% vs 14/74/44%.", 9.6, "334155", False)], bullet=True, space_after_pt=2.0),
                xml_para([("First ≥80% (10³ steps): ", 9.6, "162D46", True), ("100/100/150 vs 850/250/250.", 9.6, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C", pad_t_in=0.06, pad_b_in=0.06,
        )
    )
    slides_spec.append({
        "title": "Backup: three-seed primary metrics and 8×8 stage funnel",
        "layout": "slideLayout3.xml",
        "shapes": s10_shapes,
        "images": [],
        "timing": "Backup",
        "speaker": "Q&A Reference",
        "notes": [
            "Backup Slide 10: Complete Table 1 (required 3-seed Linux metrics) and Table 4 stage & conditional transition rates.",
            "Source: MiniGrid_Report.tex Tables 1 & 4; data/linux_paired_summary.csv; data/linux_funnel.json.",
        ],
    })

    # ==================== SLIDE 11: Backup — 10-seed per-seed breakdown & reserved test ====================
    s11_shapes = template_header_and_footer_shapes(ids, "Backup: ten-seed per-seed breakdown and reserved test", 11, title_pt=21.5)
    # Left table: header + 10 seeds + Mean (0-9) row = 12 rows! y=1.24, 0.33 + 11 * 0.305 = 3.685 -> y_end = 4.925!
    s11_shapes.append(
        xml_table(
            ids, "Report Table 3 Seeds",
            emu(0.42), emu(1.24),
            [0.84, 1.21, 1.21, 1.21, 1.21],
            [0.33] + [0.305] * 11,
            [
                ["Seed", "Orig 6×6 (100)", "Orig 8×8 (100)", "Res 6×6 (500)", "Res 8×8 (500)"],
                ["0 *", "99.0 / 92.0", "50.0 / 14.0", "99.2 / 91.4", "49.6 / 15.4"],
                ["1 *", "96.0 / 99.0", "81.0 / 74.0", "96.4 / 98.6", "73.0 / 69.0"],
                ["2 *", "90.0 / 99.0", "21.0 / 44.0", "89.2 / 99.2", "24.2 / 57.4"],
                ["3", "83.0 / 73.0", "43.0 / 41.0", "89.2 / 79.0", "34.8 / 43.8"],
                ["4", "95.0 / 96.0", "70.0 / 30.0", "94.2 / 97.8", "65.0 / 28.8"],
                ["5", "93.0 / 97.0", "65.0 / 36.0", "90.4 / 98.4", "69.4 / 32.6"],
                ["6", "96.0 / 99.0", "63.0 / 52.0", "98.6 / 98.2", "59.6 / 52.8"],
                ["7", "91.0 / 0.0", "64.0 / 0.0", "96.4 / 0.0", "62.8 / 0.0"],
                ["8", "93.0 / 100.0", "65.0 / 77.0", "96.0 / 99.2", "65.2 / 75.8"],
                ["9", "89.0 / 100.0", "59.0 / 20.0", "93.4 / 99.4", "61.0 / 26.6"],
                ["Mean", "92.5 / 85.5", "58.1 / 38.8", "94.3 / 86.1", "56.5 / 40.2"],
            ],
            col_aligns=["ctr", "ctr", "ctr", "ctr", "ctr"],
            font_pt=8.7,
            header_pt=8.9,
            highlight_rows={8: "FDF3EC", 11: "EFF5FA"},
            bold_rows={11},
            bold_cols={0},
        )
    )
    # Right column split into two balanced cards ending at y = 4.925 (gap 0.16")
    s11_shapes.append(
        xml_card(
            ids, "Extension Sign Card", emu(6.26), emu(1.24), emu(3.34), emu(1.94),
            [
                xml_para([("Pairwise Outcomes (K=1 / K=4 %)", 11.2, "162D46", True)], space_after_pt=3.5),
                xml_para([("Cohort: ", 9.8, "25628C", True), ("* marks required seeds 0–2; seeds 3–9 extend under the identical protocol.", 9.8, "334155", False)], bullet=True, space_after_pt=3.0),
                xml_para([("6×6 pairs: ", 9.8, "162D46", True), ("K=4 improves 7/10 original & 6/10 reserved pairs, but seed 7 stays at 0.0% on all splits.", 9.8, "334155", False)], bullet=True, space_after_pt=3.0),
                xml_para([("8×8 pairs: ", 9.8, "AA4D21", True), ("K=4 loses on 8/10 original and 7/10 reserved pairs.", 9.8, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1",
        )
    )
    s11_shapes.append(
        xml_card(
            ids, "Extension Efficiency Card", emu(6.26), emu(3.34), emu(3.34), emu(1.585),
            [
                xml_para([("10-Seed Validation Efficiency", 11.2, "25628C", True)], space_after_pt=3.5),
                xml_para([("Normalized AUC: ", 9.8, "162D46", True), ("0.834 (K=1) vs 0.677 (K=4); paired Δ = −0.157, 95% CI [−0.389, +0.035].", 9.8, "334155", False)], bullet=True, space_after_pt=3.0),
                xml_para([("Threshold reach: ", 9.8, "162D46", True), ("10/10 baseline vs 9/10 four-frame seeds crossed ≥80% validation.", 9.8, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C",
        )
    )
    slides_spec.append({
        "title": "Backup: ten-seed per-seed breakdown and reserved test",
        "layout": "slideLayout3.xml",
        "shapes": s11_shapes,
        "images": [],
        "timing": "Backup",
        "speaker": "Q&A Reference",
        "notes": [
            "Backup Slide 11: Exact seed-by-seed table from Report Table 3 plus cohort means from Table 2 across both 100 original resets (20000–20099) and 500 reserved resets (40000–40499).",
            "Source: MiniGrid_Report.tex Tables 2–3; data/linux_per_seed.csv; data/linux_reserved_per_seed.csv.",
        ],
    })

    # ==================== SLIDE 12: Backup — Exploratory CNN+LSTM (Historical Cohort) ====================
    s12_shapes = template_header_and_footer_shapes(ids, "Backup: exploratory CNN+LSTM comparison (historical cohort)", 12, title_pt=20.5)
    # Complete 8-row table (including ± SD, native returns, and policy parameters) spanning y = 1.24 .. 4.92 (0.36 + 7 * 0.474 = 3.68)!
    s12_shapes.append(
        xml_table(
            ids, "Historical LSTM Table",
            emu(0.42), emu(1.24),
            [2.08, 1.22, 1.22, 1.32],
            [0.36] + [0.474] * 7,
            [
                ["Historical 10-Seed Metric", "K = 1 PPO", "K = 4 PPO", "CNN + LSTM"],
                ["Final 6×6 success (%)", "81.1 ± 31.6", "87.2 ± 30.8", "57.7 ± 49.8"],
                ["Zero-shot 8×8 success (%)", "46.5 ± 21.8", "44.7 ± 21.2", "39.9 ± 37.0"],
                ["6×6 / 8×8 mean return", "0.785 / 0.454", "0.839 / 0.431", "0.557 / 0.383"],
                ["Normalized val AUC", "0.715 ± 0.265", "0.610 ± 0.297", "0.425 ± 0.416"],
                ["Seeds reaching ≥80% val", "9 / 10", "9 / 10", "6 / 10"],
                ["Wall-clock min / seed", "31.2", "32.4", "113.4"],
                ["Policy parameters", "167,096", "167,672", "431,288"],
            ],
            col_aligns=["l", "ctr", "ctr", "ctr"],
            font_pt=9.4,
            bold_cols={0},
        )
    )
    # Right card matching exact height y = 1.24 .. 4.92 (h = 3.68", gap = 0.16")
    s12_shapes.append(
        xml_card(
            ids, "LSTM Boundary Note", emu(6.42), emu(1.24), emu(3.18), emu(3.68),
            [
                xml_para([("Scope & Cohort Boundary", 11.5, "AA4D21", True)], space_after_pt=4.5),
                xml_para([("Separate historical cohort: ", 9.8, "162D46", True), ("Documented in README.md & report/LSTM_RESULTS_20261103.md; never mixed with the 24GB Linux K=1 vs K=4 report.", 9.8, "334155", False)], bullet=True, space_after_pt=4.0),
                xml_para([("Architecture: ", 9.8, "162D46", True), ("Single-frame CNN + separate actor/critic 1-layer LSTMs (hidden width 128, sb3-contrib 2.7.0 RecurrentPPO, 2.58× parameters).", 9.8, "334155", False)], bullet=True, space_after_pt=4.0),
                xml_para([("Optimization bottleneck: ", 9.8, "25628C", True), ("4 of 10 LSTM seeds stayed at 0% across all 20 validation checkpoints despite sparse positive training episodes (~3.6× wall time).", 9.8, "334155", False)], bullet=True, space_after_pt=4.0),
                xml_para([("Takeaway: ", 9.8, "162D46", True), ("Reflects sequence-optimization sensitivity under default PPO settings, not a general refutation of memory.", 9.8, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="FDF3EC", border_hex="AA4D21",
        )
    )
    slides_spec.append({
        "title": "Backup: exploratory CNN+LSTM comparison (historical cohort)",
        "layout": "slideLayout3.xml",
        "shapes": s12_shapes,
        "images": [],
        "timing": "Backup",
        "speaker": "Q&A Reference",
        "notes": [
            "Backup Slide 12: Exploratory 10-seed RecurrentPPO (CNN+LSTM) comparison from report/LSTM_RESULTS_20261103.md and README.md.",
            "Keep cohorts strictly distinct from the 24GB Linux K=1 vs K=4 report.",
            "Source: README.md §历史结果与课程交付; report/LSTM_RESULTS_20261103.md; docs/LSTM_EXPERIMENT.md.",
        ],
    })

    # ==================== SLIDE 13: Backup — Reproducibility, Audit, Sources & Disclosure ====================
    s13_shapes = template_header_and_footer_shapes(ids, "Backup: reproducibility, audit, sources and AI disclosure", 13, title_pt=20.5)
    s13_shapes.append(
        xml_card(
            ids, "Repro Archive Card", emu(0.42), emu(1.24), emu(4.51), emu(3.68),
            [
                xml_para([("24GB Linux Reproducibility & Audit Chain", 11.4, "162D46", True)], space_after_pt=4.0),
                xml_para([("Evidence archive: ", 9.8, "25628C", True), ("24GB Linux reproduction & reserved-test archive (.zip; 20 final.zip weights, per-episode CSV/JSON, runtime.json, environment.freeze.txt).", 9.5, "334155", False)], bullet=True, space_after_pt=3.2),
                xml_para([("Archive SHA-256:\n", 9.6, "162D46", True), ("a02ee4b6037c1358a7be0a93e788952ed95536a691971e0bd23852671c48d97b", 7.4, "334155", False)], bullet=True, space_after_pt=3.2),
                xml_para([("Configs & snapshot: ", 9.8, "162D46", True), ("Git commit 23673df; configs/baseline.yaml, frame_stack.yaml, extension_baseline.yaml, extension_improved.yaml.", 9.6, "334155", False)], bullet=True, space_after_pt=3.2),
                xml_para([("Audit & media: ", 9.8, "162D46", True), ("Same-seed audit verified 6 pairs (120 ckpts, 12k val, 1.2k test) + 500-reset holdout. Separate 58s demo video replays historical-cohort 8×8 pairs.", 9.5, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="F8FAFC", border_hex="CBD5E1",
        )
    )
    s13_shapes.append(
        xml_card(
            ids, "Sources & AI Disclosure Card", emu(5.09), emu(1.24), emu(4.51), emu(3.68),
            [
                xml_para([("References & Generative-AI Disclosure", 11.4, "25628C", True)], space_after_pt=4.0),
                xml_para([("Official sources: ", 9.8, "162D46", True), ("Farama Foundation MiniGrid DoorKeyEnv & SB3 Training Tutorial; Schulman et al. (2017) PPO (arXiv:1707.06347); Stable-Baselines3 v2.7.0 docs.", 9.6, "334155", False)], bullet=True, space_after_pt=3.8),
                xml_para([("Report AI disclosure (Appendix A): ", 9.8, "AA4D21", True), ("OpenAI Codex assisted implementation, debugging, 24GB Linux audit execution, analysis, figure generation, drafting, and LaTeX typesetting; Antigravity assisted slide synchronization.", 9.6, "334155", False)], bullet=True, space_after_pt=3.8),
                xml_para([("Verification & review status: ", 9.8, "162D46", True), ("Automated checks recomputed metrics from episode records, matched checkpoint hashes, and verified same-seed states/trajectories; final team sign-off on Appendix A & student IDs is completed prior to submission.", 9.5, "334155", False)], bullet=True, space_after_pt=0.0),
            ],
            fill_hex="EFF5FA", border_hex="25628C",
        )
    )
    slides_spec.append({
        "title": "Backup: reproducibility, audit, sources and AI disclosure",
        "layout": "slideLayout3.xml",
        "shapes": s13_shapes,
        "images": [],
        "timing": "Backup",
        "speaker": "Q&A Reference",
        "notes": [
            "Backup Slide 13: Complete untruncated SHA-256, config list, official citations, and generative-AI disclosure aligned with Report Appendix A and Handbook §7.",
            "Source: MiniGrid_Report.tex References & Appendix A; report/course_delivery_20261130/README.md; README.md.",
        ],
    })

    # ---------------- Assemble PPTX from Official Template ---------------- #
    with tempfile.TemporaryDirectory() as tmp:
        unpack_dir = Path(tmp) / "unpacked"
        with zipfile.ZipFile(TEMPLATE_PPTX, "r") as zf:
            zf.extractall(unpack_dir)

        media_dir = unpack_dir / "ppt" / "media"
        for key, png_path in assets.items():
            shutil.copy2(png_path, media_dir / f"{key}.png")

        for old in (unpack_dir / "ppt" / "slides").glob("slide*.xml"):
            old.unlink()
        for old in (unpack_dir / "ppt" / "slides" / "_rels").glob("slide*.xml.rels"):
            old.unlink()
        for old in (unpack_dir / "ppt" / "notesSlides").glob("notesSlide*.xml"):
            old.unlink()
        for old in (unpack_dir / "ppt" / "notesSlides" / "_rels").glob("notesSlide*.xml.rels"):
            old.unlink()

        sld_id_entries = []
        pres_rel_entries = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>',
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>',
            '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>',
            '<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>',
            '<Relationship Id="rId6" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>',
        ]

        for idx, spec in enumerate(slides_spec, start=1):
            slide_xml_path = unpack_dir / "ppt" / "slides" / f"slide{idx}.xml"
            slide_rels_path = unpack_dir / "ppt" / "slides" / "_rels" / f"slide{idx}.xml.rels"
            notes_xml_path = unpack_dir / "ppt" / "notesSlides" / f"notesSlide{idx}.xml"
            notes_rels_path = unpack_dir / "ppt" / "notesSlides" / "_rels" / f"notesSlide{idx}.xml.rels"

            slide_xml_path.write_text(wrap_slide_xml(spec["shapes"]), encoding="utf-8")
            notes_xml_path.write_text(build_notes_xml(idx, spec["notes"]), encoding="utf-8")

            srels = [
                f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/{spec["layout"]}"/>',
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{idx}.xml"/>',
            ]
            for img_rid, img_target in spec["images"]:
                srels.append(
                    f'<Relationship Id="{img_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{img_target}"/>'
                )
            slide_rels_path.write_text(
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                + "".join(srels)
                + "</Relationships>",
                encoding="utf-8",
            )

            notes_rels_path.write_text(
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{idx}.xml"/>'
                "</Relationships>",
                encoding="utf-8",
            )

            pres_rid = f"rId{10 + idx}"
            sld_id = 255 + idx
            sld_id_entries.append(f'<p:sldId id="{sld_id}" r:id="{pres_rid}"/>')
            pres_rel_entries.append(
                f'<Relationship Id="{pres_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{idx}.xml"/>'
            )

        (unpack_dir / "ppt" / "_rels" / "presentation.xml.rels").write_text(
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(pres_rel_entries)
            + "</Relationships>",
            encoding="utf-8",
        )

        pres_path = unpack_dir / "ppt" / "presentation.xml"
        pres_txt = pres_path.read_text(encoding="utf-8")
        start_nm = pres_txt.index("<p:notesMasterIdLst>")
        end_lst = pres_txt.index("</p:sldIdLst>") + len("</p:sldIdLst>")
        replacement_block = (
            '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>'
            f'<p:sldIdLst>{"".join(sld_id_entries)}</p:sldIdLst>'
        )
        pres_path.write_text(pres_txt[:start_nm] + replacement_block + pres_txt[end_lst:], encoding="utf-8")

        ct_overrides = [
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
            '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>',
            '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            '<Override PartName="/ppt/theme/theme2.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
        ]
        for i in range(1, 13):
            ct_overrides.append(
                f'<Override PartName="/ppt/slideLayouts/slideLayout{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
            )
        for i in range(1, len(slides_spec) + 1):
            ct_overrides.append(
                f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
            ct_overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )
        (unpack_dir / "[Content_Types].xml").write_text(
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + "".join(ct_overrides)
            + "</Types>",
            encoding="utf-8",
        )

        out_pptx.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_pptx, "w", zipfile.ZIP_DEFLATED) as zout:
            for file_path in sorted(unpack_dir.rglob("*")):
                if file_path.is_file():
                    zout.write(file_path, file_path.relative_to(unpack_dir).as_posix())

    md_blocks = [
        "# MiniGrid DoorKey Presentation — Speaker Notes & Timing Plan\n",
        "- **Format:** 8-minute talk (480s across Slides 1–9) + 2-minute Q&A (Slides 10–13 as backups)",
        "- **Template:** `docs/AIAA4220 Project 3 Presentation Template.pptx` (Slide 2 instructions deleted; 9 core slides in exact rubric order)",
        "- **Synchronized Report:** `report/course_delivery_20261130/MiniGrid_Report.pdf` (`23673df`, 24GB Linux audit + 500-reset reserved evaluation)\n",
    ]
    for idx, spec in enumerate(slides_spec, start=1):
        md_blocks.append(f"## Slide {idx}: {spec['title']}")
        md_blocks.append(f"- **Timing:** {spec['timing']}")
        md_blocks.append(f"- **Speaker:** {spec['speaker']}\n")
        for line in spec["notes"]:
            md_blocks.append(f"- {line}")
        md_blocks.append("")
    out_notes_md.write_text("\n".join(md_blocks), encoding="utf-8")


def export_pdf(pptx_path: Path, out_dir: Path) -> Path:
    lo_profile = Path(tempfile.mkdtemp(prefix="lo_pptx_"))
    try:
        subprocess.run(
            [
                SOFFICE,
                "--headless",
                f"-env:UserInstallation=file://{lo_profile}",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out_dir),
                str(pptx_path),
            ],
            check=True,
        )
    finally:
        shutil.rmtree(lo_profile, ignore_errors=True)
    return out_dir / f"{pptx_path.stem}.pdf"


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mg_slide_assets_") as asset_tmp:
        assets = generate_figures(Path(asset_tmp))
        pptx_path = SLIDE_DIR / "MiniGrid_Presentation.pptx"
        notes_path = SLIDE_DIR / "speaker_notes.md"
        build_deck(assets, pptx_path, notes_path)
        pdf_path = export_pdf(pptx_path, SLIDE_DIR)
        print(f"Built {pptx_path}")
        print(f"Built {pdf_path}")
        print(f"Built {notes_path}")


if __name__ == "__main__":
    main()
