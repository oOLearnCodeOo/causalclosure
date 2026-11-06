"""
Draft appendix figures: SDCD's spectral penalty versus SMNC on the two-cycle probe.

Probe (appendix app:two-cycle-optimization): d=64, short cycle L_s=8, long cycle
L_l=48, path gates 0.8 and closing gate 0.2 in both, fidelity 5, log-det at s=1,
SGD lr 0.2, float64, no logit clipping. A cycle is broken once its minimum gate
falls below 0.1.

Figure A (sdcd_smnc_allocation_trajectories.pdf)
  top: step-0 share of each penalty's gradient on the short cycle vs GM(long)/GM(short)
  bottom: minimum gate of each cycle vs update for raw closure, SDCD and SMNC
Figure B (sdcd_weight_window.pdf)
  SDCD's final short closing gate and long-path retention vs its weight

DATA (see README.md in this folder for how each file was produced)
 data/step0_gradient_shares.csv        step-0 gradient shares (experiment=sweep / paper)
 data/sdcd_two_cycle_runs.csv          SDCD runs over weights (schedule=const, optimizer=sgd used here)
 data/sdcd_trajectories_mu10_30.csv    SDCD gate trajectories at mu=10 and 30
 raw closure, SMNC: <causalclosure repo>/results/two_cycle_ablation_L8_d64/mu80_steps5000/ (archived)

Usage (from nips2026_final/): python3 figure_src/sdcd_two_cycle/make_figures.py
Outputs: images/sdcd/sdcd_smnc_allocation_trajectories.pdf, images/sdcd/sdcd_weight_window.pdf
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.size"] = 8

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "..", "..", "images", "sdcd")
CODE_REPO = os.environ.get("CAUSALCLOSURE_REPO", "/home/local/ASURITE/hyan46/workspace/research/causalclosure")
ARCH = os.path.join(CODE_REPO, "results/two_cycle_ablation_L8_d64")
LL = 48
THR = 0.1
COL = {"raw": "#D55E00", "smnc": "#0072B2", "sdcd": "#AA4499", "logdet": "#009E73"}  # validated palette


def trajectories(ax, traj, color, title):
    t = traj.sort_values("step")
    x = t.step + 1
    ax.plot(x, t.short_min_gate.clip(lower=1e-12), color=color, lw=1.6, ls="-")
    ax.plot(x, t.long_min_gate.clip(lower=1e-12), color=color, lw=1.6, ls="--")
    ax.axhline(THR, color="0.45", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 5001)
    ax.set_ylim(1e-3, 0.3)
    ax.set_title(title, fontsize=8, pad=3)
    ax.set_xlabel("update")
    ax.grid(color="0.93", lw=0.5)


def figure_a():
    fig = plt.figure(figsize=(5.5, 3.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.62, wspace=0.12)
    a = fig.add_subplot(gs[0, :])
    s = pd.read_csv(os.path.join(DATA, "step0_gradient_shares.csv"))
    sw = s[(s.experiment == "sweep") & (s.long_length == LL)]
    for m, lab, col, ls in [("logdet", "log-det", COL["logdet"], "-"), ("raw", "raw closure", COL["raw"], "-"),
                            ("smnc", "SMNC", COL["smnc"], "-"), ("sdcd_exact", "SDCD (exact)", COL["sdcd"], "-"),
                            ("sdcd_pi30", "SDCD (as run)", COL["sdcd"], "-.")]:
        t = sw[sw.method == m].sort_values("gm_ratio_long_over_short")
        a.plot(t.gm_ratio_long_over_short, t.short_share_total, color=col, ls=ls, lw=1.5, label=lab)
    op = float(s[(s.experiment == "paper") & (s.long_length == LL)].gm_ratio_long_over_short.iloc[0])
    a.axvline(op, color="0.45", lw=0.8, ls=":")
    a.text(op - 0.006, 0.5, "paper setting", fontsize=6.5, color="0.35", ha="right", va="center")
    a.set_xlabel("cycle strength ratio GM(long) / GM(short)")
    a.set_ylabel("share on short cycle")
    a.set_ylim(-0.03, 1.03)
    a.set_title("(a) share of each penalty's initial gradient that reaches the short cycle", fontsize=8, pad=3)
    a.legend(fontsize=6.8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.0)
    a.grid(color="0.93", lw=0.5)

    arch = pd.read_csv(os.path.join(ARCH, "mu80_steps5000/trajectories.csv"))
    arch = arch[arch.long_length == LL]
    tr = pd.read_csv(os.path.join(DATA, "sdcd_trajectories_mu10_30.csv"))
    tr = tr[(tr.method == "sdcd") & (tr.long_length == LL) & (tr.mu_cycle == 30)]
    axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
    trajectories(axes[0], arch[arch.method == "raw"], COL["raw"], r"(b) raw closure, $\mu$=80")
    trajectories(axes[1], tr, COL["sdcd"], r"(c) SDCD, $\mu$=30")
    trajectories(axes[2], arch[arch.method == "smnc"], COL["smnc"], r"(d) SMNC, $\mu$=80")
    axes[0].set_ylabel("minimum gate")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    styles = [Line2D([0], [0], color="0.25", lw=1.5, ls="-", label=r"short cycle ($L_s=8$)"),
              Line2D([0], [0], color="0.25", lw=1.5, ls="--", label=rf"long cycle ($L_\ell={LL}$)"),
              Line2D([0], [0], color="0.45", lw=0.8, ls=":", label="removal threshold 0.1")]
    fig.legend(handles=styles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=7)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "sdcd_smnc_allocation_trajectories.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out


def figure_b():
    runs = pd.read_csv(os.path.join(DATA, "sdcd_two_cycle_runs.csv"))
    sd = runs[(runs.method == "sdcd") & (runs.schedule == "const") & (runs.optimizer == "sgd") & (runs.long_length == LL)]
    sd = sd.groupby("mu_max", as_index=False).first().sort_values("mu_max")
    smnc = pd.read_csv(os.path.join(ARCH, "mu80_steps5000/optimization_summary.csv"))
    smnc_ret = float(smnc[(smnc.method == "smnc") & (smnc.long_length == LL)].long_path_retention.iloc[0])

    fig, (b, c) = plt.subplots(1, 2, figsize=(5.5, 2.0))
    lo, hi = 15, 30  # weights that break both cycles at every L_l without extra deletions
    for ax in (b, c):
        ax.axvspan(lo, hi, color=COL["sdcd"], alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel(r"SDCD weight $\mu$")
        ax.grid(color="0.93", lw=0.5)
    b.plot(sd.mu_max, sd.final_short_q.clip(lower=1e-9), color=COL["sdcd"], marker="o", ms=3.2, lw=1.3)
    b.axhline(THR, color="0.45", lw=0.8, ls=":")
    b.set_yscale("log")
    b.set_ylim(1e-9, 0.5)
    b.set_ylabel("final short-cycle gate")
    b.set_title("(a) how firmly the short cycle breaks", fontsize=8, pad=3)
    b.text(1.15, 3e-6, "SMNC ($\\mu$=80) reaches\n$9\\times10^{-26}$, below the axis", fontsize=6.3, color=COL["smnc"])
    c.plot(sd.mu_max, sd.long_path_retention, color=COL["sdcd"], marker="o", ms=3.2, lw=1.3)
    for _, r in sd[sd.extra_path_edges_removed > 0].iterrows():
        c.annotate(f"{int(r.extra_path_edges_removed)}", (r.mu_max, r.long_path_retention), textcoords="offset points",
                   xytext=(0, -9), ha="center", fontsize=6, color=COL["sdcd"])
    c.axhline(smnc_ret, color=COL["smnc"], lw=1.1, ls="--")
    c.text(330, smnc_ret + 0.015, rf"SMNC ($\mu$=80): {smnc_ret:.2f}", fontsize=6.3, color=COL["smnc"], ha="right")
    c.set_ylim(0.5, 1.05)
    c.set_ylabel("long-cycle path retained")
    c.set_title("(b) true edges kept (numbers: edges deleted)", fontsize=8, pad=3)
    fig.tight_layout(w_pad=1.5)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "sdcd_weight_window.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("Saved", figure_a())
    print("Saved", figure_b())
