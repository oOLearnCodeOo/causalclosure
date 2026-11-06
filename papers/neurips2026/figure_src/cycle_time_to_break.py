"""
Single-cycle time-to-break figure (fig:time-to-break, appendix).

One directed cycle of length L in d=32 nodes (rho=0.8 path gates, closing gate
q0=0.2), log-det barrier at s=1, 500 SGD updates; raw closure and SMNC use the
same weight mu_cycle=10 (appendix Table tab:controlled-cycle-fixed-s). A cycle is
broken once its minimum path gate falls below 0.1; runs not broken within the
budget are drawn above the budget line.

DATA (read-only, archived, not recomputed), relative to the causalclosure repo:
  results/long_cycle_edge_contrast_dual_s/s_fixed_1p0/optimization_summary.csv
      (q == 0.2; variants logdet_only, joint_gamma0_same = raw,
       joint_gamma1_same = SMNC; column first_dag_break_iteration)
The script asserts that the plotted runs match the appendix table.

Output: images/cycle_time_to_break.pdf (run from nips2026_final/).
"""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.size"] = 8

CODE_REPO = os.environ.get(
    "CAUSALCLOSURE_REPO", "/home/local/ASURITE/hyan46/workspace/research/causalclosure")
SINGLE = os.path.join(CODE_REPO, "results/long_cycle_edge_contrast_dual_s/s_fixed_1p0/optimization_summary.csv")
OUT_PATH = "images/cycle_time_to_break.pdf"
BUDGET = 500

# Okabe-Ito pair validated for colour-vision deficiency; grey for the barrier-only control.
COLORS = {"raw": "#D55E00", "smnc": "#0072B2", "logdet": "#6B6B6B"}
MARKERS = {"raw": "s", "smnc": "o", "logdet": "D"}
LABELS = {"raw": "raw closure", "smnc": "SMNC", "logdet": "log-det only"}

# Appendix Table tab:controlled-cycle-fixed-s: final closing-edge gates after 500 updates.
TABLE_SINGLE_GATES = {
    "logdet_only": {4: 0.1814, 8: 0.1966, 16: 0.1999, 24: 0.2000, 32: 0.2000},
    "joint_gamma0_same": {4: 0.03918, 8: 0.02979, 16: 0.1045, 24: 0.1762, 32: 0.1981},
    "joint_gamma1_same": {4: 0.1605, 8: 0.1471, 16: 0.007290, 24: 8.575e-5, 32: 5.864e-6},
}


def step_or_none(v):
    return None if pd.isna(v) else int(v)


def load_single():
    s = pd.read_csv(SINGLE)
    s = s[s.q == 0.2]
    out = {}
    for variant, key in (("logdet_only", "logdet"), ("joint_gamma0_same", "raw"), ("joint_gamma1_same", "smnc")):
        rows = s[s.variant == variant].set_index("L")
        assert (rows.steps == BUDGET).all()
        for L, gate in TABLE_SINGLE_GATES[variant].items():
            got = float(rows.loc[L, "q_edge_gate_final"])
            assert math.isclose(got, gate, rel_tol=5e-3, abs_tol=5e-7), (variant, L, got, gate)
            broken = step_or_none(rows.loc[L, "first_dag_break_iteration"])
            assert (broken is not None) == (gate < 0.1), (variant, L, broken, gate)
        out[key] = {int(L): step_or_none(rows.loc[L, "first_dag_break_iteration"]) for L in rows.index}
    return out


def main():
    single = load_single()
    fig, ax = plt.subplots(figsize=(3.3, 1.75))
    for key, dx in (("logdet", -1.3), ("raw", 0.0), ("smnc", 1.3)):
        for L, step in single[key].items():
            not_broken = step is None
            ax.plot([L + dx], [BUDGET * 1.7 if not_broken else step], linestyle="none",
                    marker="^" if not_broken else MARKERS[key], markersize=5.3,
                    markerfacecolor=COLORS[key], markeredgecolor=COLORS[key], zorder=3)
    ax.axhline(BUDGET, color="0.35", linewidth=0.8, linestyle="--", zorder=1)
    ax.text(35.4, BUDGET / 1.35, "budget: %d updates" % BUDGET, ha="right", va="top", fontsize=6.5, color="0.35")
    ax.set_yscale("log")
    ax.set_ylim(10, 3000)
    ax.set_xticks([4, 8, 16, 24, 32])
    ax.set_xlim(0, 36)
    ax.set_xlabel(r"cycle length $L$")
    ax.set_ylabel("updates to break")
    ax.grid(axis="y", color="0.9", linewidth=0.6, zorder=0)
    ax.tick_params(labelsize=7.5)
    handles = [Line2D([0], [0], linestyle="none", marker=MARKERS[k], markersize=5.0, markerfacecolor=COLORS[k],
                      markeredgecolor=COLORS[k], label=LABELS[k]) for k in ("raw", "smnc", "logdet")]
    handles.append(Line2D([0], [0], linestyle="none", marker="^", markersize=5.0, markerfacecolor="0.45",
                          markeredgecolor="0.45", label="not broken"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.02), ncol=4, fontsize=6.8,
               frameon=False, handletextpad=0.1, columnspacing=0.8)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT_PATH, bbox_inches="tight", pad_inches=0.02)
    print("Saved", OUT_PATH)
    print("single-cycle first break (None = not broken within %d):" % BUDGET, single)


if __name__ == "__main__":
    main()
