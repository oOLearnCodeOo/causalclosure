"""Walk accounting for walk-based acyclicity penalties on one directed cycle (appendix: walk accounting).

A walk-based penalty has the trace-series form h(A) = sum_{p>=1} c_p tr(B^p), B = A*A (elementwise):
    NOTEARS exponential   h = tr(exp(B)) - d              c_p = 1/p!
    DAG-GNN / NO-FEARS    h = tr((I + B/d)^d) - d         c_p = C(d,p)/d^p, p <= d
    DAGMA log-det         h = -log det(sI - B) + d log s  c_p = 1/(p s^p)
For one directed L-cycle with edge strength rho (other nodes isolated), tr(B^p) = L rho^(2p) if L divides p and 0 otherwise.
The cycle is therefore measured at the walk lengths p = kL, k = 1, 2, ... (repeated traversals), and each length counts L
closed walks, one per starting node. The traversal k contributes
    value:           v_k = c_{kL} * L * rho^(2kL)
    gradient/edge:   g_k = 2 c_{kL} * kL * rho^(2kL-1)          (d tr(B^p)/dA_ij = 2 A_ij p (B^(p-1))_ji)
The repeated-measurement share is 1 - v_1 / sum_k v_k (value) and 1 - g_1 / sum_k g_k (gradient).
The script checks the closed-form gradient sum_k g_k against autograd on the penalty itself, then writes
the figure and a CSV of the plotted values.

Usage (from nips2026_final/):  python3 figure_src/walk_accounting.py --out-dir images/walk_accounting
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

D_DEFAULT = 100
S_DAGMA = 1.0
PENALTIES = [  # key, label, colour (same hues as Figure 2), line style
    ("dagma", "DAGMA barrier ($s=1$)", "C0", "-"),
    ("notears", "NOTEARS", "C3", ":"),
    ("poly", "Polynomial ($d=100$)", "C1", "-"),
]


def log_c(key: str, p: int, d: int) -> float:
    """log of the coefficient c_p of the trace series (-inf where it is zero)."""
    if key == "notears":
        return -math.lgamma(p + 1)
    if key == "poly":
        if p > d:
            return -math.inf
        return math.lgamma(d + 1) - math.lgamma(p + 1) - math.lgamma(d - p + 1) - p * math.log(d)
    if key == "dagma":
        return -math.log(p) - p * math.log(S_DAGMA)
    raise ValueError(key)


def traversals(key: str, L: int, rho: float, d: int, kmax: int = 400):
    """Value and per-edge gradient of the k-th traversal (k = 1..kmax), as float arrays (log-space for safety)."""
    ks = np.arange(1, kmax + 1)
    lv, lg = [], []
    for k in ks:
        p = int(k) * L
        lc = log_c(key, p, d)
        if lc == -math.inf:
            lv.append(-math.inf)
            lg.append(-math.inf)
            continue
        lv.append(lc + math.log(L) + 2 * p * math.log(rho))
        lg.append(lc + math.log(2.0 * p) + (2 * p - 1) * math.log(rho))
    return ks, np.array(lv), np.array(lg)


def shares(key: str, L: int, rho: float, d: int):
    """Return (repeat share of the value, repeat share of the per-edge gradient, mean traversal count of the gradient)."""
    ks, lv, lg = traversals(key, L, rho, d)
    out = []
    for lx in (lv, lg):
        m = np.max(lx)
        w = np.exp(lx - m)
        out.append(1.0 - w[0] / w.sum())
    m = np.max(lg)
    w = np.exp(lg - m)
    return out[0], out[1], float((ks * w).sum() / w.sum())


def inside_domain(key: str, L: int, rho: float) -> bool:
    return not (key == "dagma" and rho ** (2 * L) >= S_DAGMA ** L)


def autograd_gradient(key: str, L: int, rho: float, d: int) -> float:
    """Gradient on one cycle edge from autograd on the penalty itself (float64)."""
    A = torch.zeros(d, d, dtype=torch.float64)
    for i in range(L):
        A[i, (i + 1) % L] = rho
    A.requires_grad_(True)
    B = A * A
    I = torch.eye(d, dtype=torch.float64)
    if key == "notears":
        h = torch.trace(torch.matrix_exp(B)) - d
    elif key == "poly":
        h = torch.trace(torch.linalg.matrix_power(I + B / d, d)) - d
    else:
        h = -torch.linalg.slogdet(S_DAGMA * I - B)[1] + d * math.log(S_DAGMA)
    (g,) = torch.autograd.grad(h, A)
    return float(g[0, 1])


def verify() -> float:
    worst = 0.0
    for key, *_ in PENALTIES:
        for L in (3, 5, 12):
            for rho in (0.6, 0.9):
                if not inside_domain(key, L, rho):
                    continue
                _, _, lg = traversals(key, L, rho, D_DEFAULT)
                series = float(np.exp(lg - np.max(lg)).sum() * math.exp(np.max(lg)))
                auto = autograd_gradient(key, L, rho, D_DEFAULT)
                if auto > 1e-250:
                    rel = abs(series - auto) / auto
                    worst = max(worst, rel)
                    print(f"check {key:8s} L={L:2d} rho={rho}: series {series:.6e} autograd {auto:.6e} rel.err {rel:.1e}")
    print(f"max relative error of the closed-form gradient: {worst:.2e}")
    assert worst < 1e-8
    return worst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="walk_accounting_regen")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    verify()

    rhos = np.linspace(0.3, 1.5, 241)
    lengths = (3, 12)
    rows = []
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.25))
    for ax, (idx, title, ylabel) in zip(axes, ((0, "(a) value of the penalty", "repeat share"),
                                              (1, "(b) gradient on one edge", ""))):
        for key, label, colour, ls in PENALTIES:
            for L, alpha, lw in ((3, 1.0, 1.5), (12, 0.55, 1.5)):
                xs, ys = [], []
                for rho in rhos:
                    if not inside_domain(key, L, rho):
                        continue
                    v, g, kbar = shares(key, L, float(rho), D_DEFAULT)
                    xs.append(rho)
                    ys.append((v, g)[idx])
                    if idx == 0:
                        rows.append({"penalty": key, "L": L, "rho": float(rho), "repeat_share_value": v,
                                     "repeat_share_gradient": g, "mean_traversal_count_gradient": kbar})
                ax.plot(xs, ys, color=colour, ls=ls, lw=lw, alpha=alpha,
                        label=f"{label}, $L={L}$" if idx == 0 else None)
        ax.set_xlabel(r"edge strength $\rho$")
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, ls="--", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5, handlelength=2.2,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(out / "walk_accounting.pdf", bbox_inches="tight", pad_inches=0.02)
    with open(out / "walk_accounting.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # numbers quoted in the text
    print("\nrepeat share of the value / of the gradient (d=100)")
    for key, label, *_ in PENALTIES:
        for L in (3, 12):
            for rho in (0.6, 0.9, 1.0, 1.2, 1.5):
                if inside_domain(key, L, rho):
                    v, g, kbar = shares(key, L, rho, D_DEFAULT)
                    print(f"  {key:8s} L={L:2d} rho={rho:3.1f}: value {v:6.1%}  gradient {g:6.1%}  mean traversals {kbar:5.2f}")
    print("\nwalk lengths and closed walks counted by the polynomial penalty (d=100):")
    for L in (3, 10, 25, 50, 100):
        print(f"  L={L:3d}: {100 // L:2d} walk lengths x {L} closed walks each = {L * (100 // L)} closed walks counted")


if __name__ == "__main__":
    main()
