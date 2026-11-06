"""
Generate the Introduction overview figure (label fig:bias-overview) for the
NeurIPS 2026 camera-ready of the SMNC paper.

Purpose: three small cycle schematics illustrating the "three major
optimization biases" named in the Introduction (length-bias, multiplicity-
bias, magnitude-bias; see nips2026_final/nips2026_merge_revised.tex, the
paragraph starting "In NOTEARS-style formulations ... creates three major
optimization biases") and, under each, a one-line statement of how the
paper's design (SMNC path-length normalization / hard max-plus strongest-
path semantics / gate-only cycle supervision on G in A = W_f(M) o G(Z))
responds.

Data inputs: none (this is a schematic diagram, not a plot of computed
results) -- every annotation is qualitative prose, not a numeric claim.

Annotation wording is constrained by the camera-ready audit's verified
findings (MATH-03, MATH-06) and DECISIONS.md section A-FIGURES:
  - no blanket "Theta(1/L) gradient" claim -> use "normalized by length
    budget" instead of an asymptotic rate.
  - the multiplicity fix must read as "strongest path (exact in the hard
    max-plus limit)", never "counted once" / "single-count".
  - the magnitude fix must read as cycle pressure on the structural gate G
    rather than on the weighted adjacency A.

Palette: Okabe-Ito colour-blind-safe palette (blue #0072B2, vermillion
#D55E00, bluish-green #009E73), reinforced with solid/dashed linestyles and
text labels so no distinction relies on colour alone.

Output: images/fig_bias_overview.pdf (Type 1 / outline text via
pdf.fonttype = ps.fonttype = 42, no Type 3 fonts).

Usage:
    python3 fig_bias_overview.py [--out PATH]
    (default --out is ../images/fig_bias_overview.pdf relative to this file,
    i.e. nips2026_final/images/fig_bias_overview.pdf)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"

# Okabe-Ito colour-blind-safe palette.
BLUE = "#0072B2"      # normal cycle edge
VERMILLION = "#D55E00"  # biased / dominant / mis-weighted element
GREEN = "#009E73"     # fix box accent
INK = "#1A1A1A"

FS_TITLE = 9.0
FS_LABEL = 8.0
FS_ANNOT = 7.6
FS_FIX = 7.8

# Printed size target: width = 0.9 * 5.5in = 4.95in, height <= 1.5in.
FIG_W = 4.95
FIG_H = 1.60  # was 1.45; extra headroom so panel titles clear the drawings

fig = plt.figure(figsize=(FIG_W, FIG_H))
gap = 0.015
panel_w = (1.0 - 4 * gap) / 3.0
axes = []
for i in range(3):
    left = gap + i * (panel_w + gap)
    ax = fig.add_axes([left, 0.0, panel_w, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.1)  # titles sit above y=1 so graph nodes cannot overprint them
    ax.axis("off")
    axes.append(ax)


def node(ax, xy, r=0.045):
    circ = plt.Circle(xy, r, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=5)
    ax.add_patch(circ)
    return xy


def edge(ax, p0, p1, color=BLUE, lw=1.3, ls="-", shrink=0.05, zorder=3,
         connectionstyle="arc3,rad=0.0"):
    arr = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=7,
        shrinkA=shrink * 100, shrinkB=shrink * 100,
        color=color, lw=lw, linestyle=ls, zorder=zorder,
        connectionstyle=connectionstyle,
    )
    ax.add_patch(arr)


def fix_box(ax, text, y=0.05, fontsize=FS_FIX):
    ax.text(
        0.5, y, text, ha="center", va="bottom", fontsize=fontsize,
        color="#154734", zorder=6, linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E6F4EF",
                  edgecolor=GREEN, linewidth=0.9),
    )


# ---------------------------------------------------------------- Panel (a)
ax = axes[0]
ax.text(0.5, 1.08, "(a) Length-bias", ha="center", va="top",
        fontsize=FS_TITLE, fontweight="bold", color=INK)

cx, cy, rad = 0.5, 0.68, 0.22
n = 5
angles = np.pi / 2 + 2 * np.pi * np.arange(n) / n
pts = [(cx + rad * np.cos(a), cy + rad * 0.95 * np.sin(a)) for a in angles]
for i in range(n):
    p0, p1 = pts[i], pts[(i + 1) % n]
    is_last = (i == n - 1)
    edge(ax, p0, p1, color=(VERMILLION if is_last else BLUE),
         lw=(1.9 if is_last else 1.3))
for p in pts:
    node(ax, p)

ax.text(cx, cy + 0.01, r"$L{=}5$", ha="center", va="center",
        fontsize=FS_LABEL, color=INK)
ax.text(cx, 0.40, "raw product shrinks\nas the cycle lengthens",
        ha="center", va="top", fontsize=FS_ANNOT, color=VERMILLION)

fix_box(ax, "fix: path scores\nnormalized by length budget")

# ---------------------------------------------------------------- Panel (b)
ax = axes[1]
ax.text(0.5, 1.08, "(b) Multiplicity-bias", ha="center", va="top",
        fontsize=FS_TITLE, fontweight="bold", color=INK)

cx, cy, rad = 0.5, 0.68, 0.22
n = 3
angles = np.pi / 2 + 2 * np.pi * np.arange(n) / n
pts = [(cx + rad * np.cos(a), cy + rad * np.sin(a)) for a in angles]
for i in range(n):
    p0, p1 = pts[i], pts[(i + 1) % n]
    edge(ax, p0, p1, color=BLUE, lw=1.3)
for p in pts:
    node(ax, p)

# repeated-traversal indicator: a dashed inner arc re-entering the cycle
arc = FancyArrowPatch(
    (cx - 0.06, cy - 0.035), (cx + 0.06, cy - 0.035),
    arrowstyle="-|>", mutation_scale=7, color=VERMILLION, lw=1.3,
    linestyle=(0, (3, 2)), connectionstyle="arc3,rad=-1.3", zorder=4,
)
ax.add_patch(arc)
ax.text(cx, 0.40, "re-enters at every\nwalk length", ha="center",
        va="top", fontsize=FS_ANNOT, color=VERMILLION)

fix_box(ax, "fix: strongest path\n(exact, hard max-plus limit)")

# ---------------------------------------------------------------- Panel (c)
ax = axes[2]
ax.text(0.5, 1.08, "(c) Magnitude-bias", ha="center", va="top",
        fontsize=FS_TITLE, fontweight="bold", color=INK)

# Two independent 2-node mutual pairs: one large-|w| (dominates), one small.
y_top = 0.80
y_bot = 0.47
xl, xr = 0.26, 0.74
node(ax, (xl, y_top)); node(ax, (xr, y_top))
node(ax, (xl, y_bot)); node(ax, (xr, y_bot))

edge(ax, (xl, y_top), (xr, y_top), color=VERMILLION, lw=2.3)
ax.text((xl + xr) / 2, y_top - 0.075, "large $|w|$ dominates $A$",
        ha="center", va="top", fontsize=FS_ANNOT, color=VERMILLION)

edge(ax, (xr, y_bot), (xl, y_bot), color=BLUE, lw=1.1)
ax.text((xl + xr) / 2, y_bot - 0.075, "small $|w|$: weak pressure",
        ha="center", va="top", fontsize=FS_ANNOT, color=BLUE)

fix_box(ax, "fix: cycle pressure on gate $G$,\nnot on weighted $A$")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default_out = Path(__file__).resolve().parent.parent / "images" / "fig_bias_overview.pdf"
    parser.add_argument("--out", type=str, default=str(default_out))
    args = parser.parse_args()
    out_pdf = Path(args.out)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    print("wrote", out_pdf, "figsize(in)=", fig.get_size_inches())
