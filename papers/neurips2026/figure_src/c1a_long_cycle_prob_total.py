"""Regenerate images/c1a_exp/c1a_long_cycle_total_min.pdf (fig:c1a_total_main).

Two panels: (a) total sensitivity q(L); (b) minimum per-edge gradient on the
cycle (equal to q(L)/L on these symmetric cycles). plot_total_sensitivity()
is the earlier single-panel version, kept for reference.

Source of truth for the COMPUTATION (unchanged from this file):
    experiments/probes/c1a_long_cycle_prob_sdcd_yfloor.py
    in /home/local/ASURITE/hyan46/workspace/research/causalclosure (read-only
    code/results repo), function-for-function identical copy below. Only the
    plot styling (fonts, figure size, axis-label de-duplication, output path)
    and the CLI defaults used to invoke it have been changed for camera-ready
    legibility; no numeric/computational line has been touched.
    Final-fixer styling pass: legend moved below the axes (it covered the
    SDCD and WG+SMNC curves), x tick labels thinned to avoid run-together
    labels, |slope|<0.005 printed as 0.00, wider figure (6.6in native).

Data computed: local structural sensitivity q(L) = |sum_{e in C_L} grad_e| on
a symmetric weighted directed L-cycle X_L(rho) = rho * B_L, for four
surrogates (DAGMA log-det barrier, NOTEARS expm acyclicity function, an
SDCD-style power-iteration spectral surrogate, and the implementation-faithful
bounded-WG + SMNC final-scale cycle loss), evaluated at rho=0.6 for
L in {3,4,5,6,8,12,16,24,32,64,128,256,512} -- same invocation used by the
camera-ready audit's verified reproduction
(scratchpad/camera_ready/figures/repro/c1a_long_cycle_prob.csv).

2026-10-28 addition (no existing numeric line touched): a fifth surrogate "poly", the
DAG-GNN / NO-FEARS binomial polynomial penalty tr[(I + A*A/d)^d] - d (Yu et al. 2019, eq. 13
with alpha=1/d; Wei et al. 2020, eq. 1 with c_p = C(d,p)/d^p), evaluated on the same cycles.
On a d=L cycle only the p=L term survives, so q(L) = 2 L^(2-L) rho^(2L-1) in closed form
(checked against the computed values by figure_src/c1a_poly_check.py).

Usage (from nips2026_final/):
    python3 figure_src/c1a_long_cycle_prob_total.py --out-dir images/c1a_exp
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

NEG_INF = -1e30
EPS = 1e-30
PLOT_Y_FLOOR = 1e-16


def apply_paper_style() -> None:
    """Camera-ready-legible defaults: fonts sized to stay >=8pt when printed
    at 0.6-0.8 of a 5.5in text width (see the native figsize chosen below)."""
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 14.0,
        "axes.titlesize": 15.0,
        "axes.labelsize": 15.0,
        "xtick.labelsize": 13.0,
        "ytick.labelsize": 13.0,
        "legend.fontsize": 13.0,
        "lines.linewidth": 2.3,
        "lines.markersize": 7.0,
        "axes.linewidth": 1.0,
    })


apply_paper_style()


METHODS = [
    {"key": "dagma", "label": "DAGMA barrier", "color": "C0", "marker": "o", "ls": "-"},
    {"key": "notears", "label": "NOTEARS", "color": "C3", "marker": "D", "ls": ":"},
    {"key": "poly", "label": "Polynomial", "color": "C1", "marker": "v", "ls": "-"},
    {"key": "sdcd", "label": "SDCD spectral", "color": "C4", "marker": "s", "ls": "--"},
    # {"key": "old_cycle", "label": "Unnormalized closure", "color": "C1", "marker": "v", "ls": "--"},
    # {"key": "smnc_cycle", "label": "SMNC cycle", "color": "C2", "marker": "^", "ls": "-"},
    # {"key": "wg_backbone", "label": "Legacy WG backbone", "color": "C7", "marker": "P", "ls": ":"},
    # {"key": "wg_old_cycle", "label": "Legacy WG + unnormalized closure", "color": "C6", "marker": "X", "ls": "-."},
    {"key": "wg_smnc", "label": "bounded WG + SMNC", "color": "C2", "marker": "^", "ls": "-."},
]
METHOD_INDEX = {m["key"]: m for m in METHODS}
# Default omits the barrier-only WG backbone to keep the appendix panel compact.
# DEFAULT_PLOT_METHODS = "dagma,notears,sdcd,old_cycle,smnc_cycle,wg_old_cycle,wg_smnc"
# DEFAULT_PLOT_METHODS = "dagma,notears,sdcd,smnc_cycle,wg_smnc"
DEFAULT_PLOT_METHODS = "dagma,notears,poly,wg_smnc"  # walk-sum penalties and SMNC; the SDCD-style column is still computed and written to the CSV (add "sdcd" via --plot-methods to plot it)
PLOT_ORDER = [tok.strip() for tok in DEFAULT_PLOT_METHODS.split(",") if tok.strip()]


def parse_int_list(text: str) -> List[int]:
    vals = [int(tok.strip()) for tok in text.split(",") if tok.strip()]
    if not vals:
        raise ValueError("No valid integer values were provided.")
    return vals


def parse_float_list(text: str) -> List[float]:
    vals = [float(tok.strip()) for tok in text.split(",") if tok.strip()]
    if not vals:
        raise ValueError("No valid float values were provided.")
    return vals


def parse_str_list(text: str) -> List[str]:
    vals = [tok.strip() for tok in text.split(",") if tok.strip()]
    if not vals:
        raise ValueError("No valid string values were provided.")
    return vals


def cycle_support(L: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if L < 2:
        raise ValueError("Cycle length must be at least 2.")
    B = torch.zeros((L, L), device=device, dtype=dtype)
    for i in range(L):
        B[i, (i + 1) % L] = 1.0
    return B


def h_logdet_torch(A: torch.Tensor, s: float) -> torch.Tensor:
    d = int(A.shape[0])
    I = torch.eye(d, device=A.device, dtype=A.dtype)
    M = float(s) * I - (A * A)
    sign, logabsdet = torch.linalg.slogdet(M)
    if not torch.all(sign > 0):
        raise RuntimeError(f"log-det barrier out of domain for s={s:g}")
    return -logabsdet + float(d) * math.log(float(s))


def dagma_value_and_grad(A: torch.Tensor, s: float) -> Tuple[float, torch.Tensor]:
    with torch.enable_grad():
        A_var = A.detach().clone().requires_grad_(True)
        h = h_logdet_torch(A_var, s=float(s))
        (gradA,) = torch.autograd.grad(h, [A_var], create_graph=False, retain_graph=False)
    return float(h.detach().item()), gradA.detach()


def notears_value_and_grad(A: torch.Tensor) -> Tuple[float, torch.Tensor]:
    A_sq = A * A
    E = torch.matrix_exp(A_sq)
    h = torch.trace(E) - float(A.shape[0])
    grad = 2.0 * A * E.T
    return float(h.detach().item()), grad.detach()


def poly_value_and_grad(A: torch.Tensor) -> Tuple[float, torch.Tensor]:
    """DAG-GNN / NO-FEARS binomial polynomial penalty h = tr[(I + B/d)^d] - d, B = A*A.

    Member of the trace-polynomial class h = sum_p c_p tr(B^p) with c_p = C(d,p)/d^p
    (Yu et al. 2019, eq. 13 with alpha = 1/d; Wei et al. 2020, eq. 1). dh/dB =
    ((I + B/d)^(d-1))^T, hence dh/dA = 2 A * ((I + B/d)^(d-1))^T.
    """
    d = int(A.shape[0])
    B = A * A
    M = torch.eye(d, device=A.device, dtype=A.dtype) + B / float(d)
    P = torch.linalg.matrix_power(M, d - 1)
    h = torch.trace(P @ M) - float(d)
    grad = 2.0 * A * P.T
    return float(h.detach().item()), grad.detach()


def _sdcd_normalize(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v).clamp_min(float(eps))


def _sdcd_power_iteration_gradient(
    adj_mtx: torch.Tensor,
    *,
    n_steps: int = 15,
    pi_eps: float = 1e-6,
) -> torch.Tensor:
    """Straight-through Perron-gradient direction used by the SDCD power-iteration penalty."""
    if adj_mtx.ndim != 2 or adj_mtx.shape[0] != adj_mtx.shape[1]:
        raise ValueError("SDCD power-iteration surrogate expects a square adjacency matrix.")
    d = int(adj_mtx.shape[0])
    with torch.no_grad():
        A_pi = adj_mtx.detach().clamp_min(0.0) + float(pi_eps)
        u = _sdcd_normalize(torch.ones(d, device=adj_mtx.device, dtype=adj_mtx.dtype))
        v = _sdcd_normalize(torch.ones(d, device=adj_mtx.device, dtype=adj_mtx.dtype))
        for _ in range(int(n_steps)):
            u = _sdcd_normalize(A_pi.T @ u)
            v = _sdcd_normalize(A_pi @ v)
        grad = torch.outer(u, v) / (torch.dot(u, v) + float(pi_eps))
    return grad.detach()


def sdcd_value_and_grad(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    mode: str = "power_iteration",
    n_steps: int = 15,
    pi_eps: float = 1e-6,
) -> Tuple[float, torch.Tensor]:
    mode_key = str(mode).strip().lower()
    if mode_key in {"power_iteration", "pi", "sdcd"}:
        with torch.enable_grad():
            A_var = A.detach().clone().clamp_min(0.0).requires_grad_(True)
            grad_hat = _sdcd_power_iteration_gradient(A_var, n_steps=int(n_steps), pi_eps=float(pi_eps))
            h = (grad_hat.detach() * A_var).sum()
            (gradA,) = torch.autograd.grad(h, [A_var], create_graph=False, retain_graph=False)
        return float(h.detach().item()), gradA.detach()
    if mode_key in {"cycle_exact", "exact"}:
        L = int(B.bool().sum().item())
        grad = B * (1.0 / float(L))
        h = float((grad * A.detach().clamp_min(0.0)).sum().item())
        return h, grad.detach()
    raise ValueError(f"Unknown SDCD mode: {mode!r}")


def _cyclic_soft_union(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    tau_ = float(max(tau, 1e-8))
    return tau_ * torch.logaddexp(a / tau_, b / tau_)


def _cyclic_soft_maxplus_square(u: torch.Tensor, tau: float) -> torch.Tensor:
    """Exact soft max-plus square for a circulant directed cycle represented by offsets."""
    tau_ = float(max(tau, 1e-8))
    L = int(u.numel())
    idx = torch.arange(L, device=u.device)
    second = (idx[:, None] - idx[None, :]) % L
    scores = u[None, :] + u[second]
    return tau_ * torch.logsumexp(scores / tau_, dim=1)


def _cyclic_raw_scores_from_logrho(
    L: int,
    log_rho: torch.Tensor,
    *,
    rounds: int,
    smnc_tau: float,
) -> List[torch.Tensor]:
    idx = torch.arange(int(L), device=log_rho.device)
    u = torch.where(
        idx == 1,
        log_rho.expand(int(L)),
        torch.full((int(L),), float(NEG_INF), device=log_rho.device, dtype=log_rho.dtype),
    )
    scores: List[torch.Tensor] = [u]
    for _ in range(int(rounds)):
        uu = _cyclic_soft_maxplus_square(u, tau=float(smnc_tau))
        u = _cyclic_soft_union(u, uu, tau=float(smnc_tau))
        scores.append(u)
    return scores


def cyclic_head_value_and_edge_grad(
    L: int,
    rho: float,
    *,
    cycle_head: str,
    smnc_tau: float,
    smnc_gamma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[float, float]:
    """Mean diagonal cycle loss and active-edge gradient dL/dG_e for one uniform cycle."""
    rho_safe = min(max(float(rho), 1e-300), 1.0 - 1e-12)
    rounds = int(math.ceil(math.log2(int(L)))) if int(L) > 1 else 0
    with torch.enable_grad():
        log_rho = torch.tensor(math.log(rho_safe), device=device, dtype=dtype, requires_grad=True)
        raw_scores = _cyclic_raw_scores_from_logrho(int(L), log_rho, rounds=rounds, smnc_tau=float(smnc_tau))
        raw_final_diag = raw_scores[-1][0]
        head = str(cycle_head).strip().lower()
        if head in {"unnorm", "unnorm_final", "dyadic_unnorm", "final_unnorm"}:
            logit = raw_final_diag
        elif head in {"smnc_final", "final", "smnc"}:
            logit = raw_final_diag / float(2.0 ** (float(smnc_gamma) * rounds))
        else:
            raise ValueError(f"Unsupported cycle_head: {cycle_head!r}")
        # Mean over diagonal nodes; by symmetry, this equals the node loss.
        loss = torch.nn.functional.softplus(logit)
        (grad_logrho,) = torch.autograd.grad(loss, [log_rho], create_graph=False, retain_graph=False)
    # grad_logrho = sum_e dLoss/dG_e * G_e = L * grad_edge * rho.
    grad_edge = float(grad_logrho.detach().item()) / (float(L) * rho_safe)
    return float(loss.detach().item()), float(grad_edge)


def closure_value_and_grad_fast(
    X: torch.Tensor,
    B: torch.Tensor,
    *,
    rho: float,
    cycle_head: str,
    smnc_tau: float,
    smnc_gamma: float,
) -> Tuple[float, torch.Tensor]:
    L = int(B.bool().sum().item())
    loss, grad_edge = cyclic_head_value_and_edge_grad(
        L,
        float(rho),
        cycle_head=str(cycle_head),
        smnc_tau=float(smnc_tau),
        smnc_gamma=float(smnc_gamma),
        device=X.device,
        dtype=X.dtype,
    )
    return float(loss), (B * float(grad_edge)).detach()


def summarize_cycle_signal(signal: torch.Tensor, B: torch.Tensor) -> Dict[str, float]:
    vals = signal[B.bool()]
    if vals.numel() == 0:
        return {"s_per_edge": 0.0, "q_total": 0.0, "max_abs": 0.0, "min_abs": 0.0, "rel_symmetry_gap": 0.0}
    abs_vals = vals.abs()
    mean_abs = float(abs_vals.mean().item())
    max_abs = float(abs_vals.max().item())
    min_abs = float(abs_vals.min().item())
    q_total = abs(float(vals.sum().item()))
    rel_gap = (max_abs - min_abs) / max(mean_abs, 1e-300)
    return {
        "s_per_edge": mean_abs,
        "q_total": q_total,
        "max_abs": max_abs,
        "min_abs": min_abs,
        "rel_symmetry_gap": rel_gap,
    }


def induced_a_signals_factorized_fast(
    X: torch.Tensor,
    B: torch.Tensor,
    *,
    dagma_grad: torch.Tensor,
    old_grad: torch.Tensor,
    smnc_grad: torch.Tensor,
    mu_cycle: float,
    tau_g: float,
    w_bound: float,
) -> Dict[str, torch.Tensor]:
    """Implementation-faithful one-step A-space signals for legacy and bounded WG.

    Legacy WG uses the old free-magnitude factorization A=(W o G), with W_e=1
    and G_e=rho on active cycle edges.  Bounded WG+SMNC uses W_f=beta tanh(M),
    initialized so W_f,e=1 and G_e=rho.  Both are matched to the same effective
    adjacency X=rho B before taking one infinitesimal structural step.
    """
    active = (B > 0).to(dtype=X.dtype)
    G = X * active
    dG_dZ = (G * (1.0 - G) / float(tau_g)) * active

    # Legacy/free-magnitude WG: W=1, dW/dU=1 on active entries.
    W = active
    legacy_barrier = -(((G * 1.0) ** 2) + ((W * dG_dZ) ** 2)) * dagma_grad * active
    legacy_unnorm = legacy_barrier - float(mu_cycle) * W * (dG_dZ ** 2) * old_grad * active

    # Bounded WG+SMNC: W_f=1, dW_f/dM=beta(1 - (1/beta)^2) on active entries.
    Wf = active
    tanh_on = 1.0 / float(w_bound)
    dWf_on = float(w_bound) * (1.0 - tanh_on * tanh_on)
    dWf_dM = active * float(dWf_on)
    bounded_barrier = -(((G * dWf_dM) ** 2) + ((Wf * dG_dZ) ** 2)) * dagma_grad * active
    bounded_smnc = bounded_barrier - float(mu_cycle) * Wf * (dG_dZ ** 2) * smnc_grad * active

    return {
        "wg_backbone": legacy_barrier.detach(),
        "wg_old_cycle": legacy_unnorm.detach(),
        "wg_smnc": bounded_smnc.detach(),
    }


def compute_single_setting(
    L: int,
    rho: float,
    *,
    barrier_s: float,
    sdcd_mode: str,
    sdcd_pi_steps: int,
    sdcd_pi_eps: float,
    mu_cycle: float,
    smnc_gamma: float,
    smnc_tau: float,
    tau_g: float,
    w_bound: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, float]:
    B = cycle_support(int(L), device=device, dtype=dtype)
    X = float(rho) * B

    dagma_h, dagma_grad = dagma_value_and_grad(X, s=float(barrier_s))
    notears_h, notears_grad = notears_value_and_grad(X)
    poly_h, poly_grad = poly_value_and_grad(X)
    sdcd_h, sdcd_grad = sdcd_value_and_grad(
        X, B, mode=str(sdcd_mode), n_steps=int(sdcd_pi_steps), pi_eps=float(sdcd_pi_eps)
    )
    old_value, old_grad = closure_value_and_grad_fast(
        X, B, rho=float(rho), cycle_head="unnorm", smnc_tau=float(smnc_tau), smnc_gamma=float(smnc_gamma)
    )
    smnc_value, smnc_grad = closure_value_and_grad_fast(
        X, B, rho=float(rho), cycle_head="smnc_final", smnc_tau=float(smnc_tau), smnc_gamma=float(smnc_gamma)
    )
    wg_signals = induced_a_signals_factorized_fast(
        X,
        B,
        dagma_grad=dagma_grad,
        old_grad=old_grad,
        smnc_grad=smnc_grad,
        mu_cycle=float(mu_cycle),
        tau_g=float(tau_g),
        w_bound=float(w_bound),
    )

    stat_map: Dict[str, torch.Tensor] = {
        "dagma": dagma_grad,
        "notears": notears_grad,
        "poly": poly_grad,
        "sdcd": sdcd_grad,
        "old_cycle": old_grad,
        "smnc_cycle": smnc_grad,
        **wg_signals,
    }
    row: Dict[str, float] = {
        "L": float(L),
        "rho": float(rho),
        "barrier_s": float(barrier_s),
        "sdcd_mode": str(sdcd_mode),
        "sdcd_pi_steps": float(sdcd_pi_steps),
        "sdcd_pi_eps": float(sdcd_pi_eps),
        "mu_cycle": float(mu_cycle),
        "smnc_tau": float(smnc_tau),
        "smnc_gamma": float(smnc_gamma),
        "dagma_value": float(dagma_h),
        "notears_value": float(notears_h),
        "poly_value": float(poly_h),
        "sdcd_value": float(sdcd_h),
        "old_cycle_value": float(old_value),
        "smnc_cycle_value": float(smnc_value),
    }
    for method, signal in stat_map.items():
        stats = summarize_cycle_signal(signal, B)
        for k, v in stats.items():
            row[f"{method}_{k}"] = float(v)
        row[f"{method}_Ls"] = float(float(L) * stats["s_per_edge"])
        row[f"{method}_q_over_L"] = float(stats["q_total"] / float(L))
    return row


def build_rows(
    lengths: Sequence[int],
    rhos: Sequence[float],
    *,
    barrier_s: float,
    sdcd_mode: str,
    sdcd_pi_steps: int,
    sdcd_pi_eps: float,
    mu_cycle: float,
    smnc_gamma: float,
    smnc_tau: float,
    tau_g: float,
    w_bound: float,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for rho in rhos:
        for L in lengths:
            rows.append(
                compute_single_setting(
                    int(L),
                    float(rho),
                    barrier_s=float(barrier_s),
                    sdcd_mode=str(sdcd_mode),
                    sdcd_pi_steps=int(sdcd_pi_steps),
                    sdcd_pi_eps=float(sdcd_pi_eps),
                    mu_cycle=float(mu_cycle),
                    smnc_gamma=float(smnc_gamma),
                    smnc_tau=float(smnc_tau),
                    tau_g=float(tau_g),
                    w_bound=float(w_bound),
                    device=device,
                    dtype=dtype,
                )
            )
    return rows


def fit_loglog_slope(xs: Sequence[float], ys: Sequence[float], eps: float = 1e-300) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if int(mask.sum()) < 2:
        return float("nan")
    coeff = np.polyfit(np.log(x[mask]), np.log(np.maximum(y[mask], eps)), deg=1)
    return float(coeff[0])


def build_slope_rows(rows: Sequence[Dict[str, float]], rhos: Sequence[float]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for rho in rhos:
        subset = [r for r in rows if abs(float(r["rho"]) - float(rho)) <= 1e-12]
        subset = sorted(subset, key=lambda r: int(r["L"]))
        xs = [float(r["L"]) for r in subset]
        for method in PLOT_ORDER:
            ys_s = [float(r[f"{method}_s_per_edge"]) for r in subset]
            ys_q = [float(r[f"{method}_q_total"]) for r in subset]
            out.append({
                "rho": float(rho),
                "method": method,
                "loglog_slope_s_per_edge": fit_loglog_slope(xs, ys_s),
                "loglog_slope_q_total": fit_loglog_slope(xs, ys_q),
            })
    return out


def save_csv_rows(rows: Sequence[Mapping[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("rows is empty")
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def x_multipliers(n: int, log2_span: float = 0.10) -> np.ndarray:
    if n == 1:
        return np.array([1.0], dtype=float)
    return np.power(2.0, np.linspace(-log2_span, log2_span, n))


def plot_total_sensitivity(
    rows: Sequence[Mapping[str, float]],
    slope_rows: Sequence[Mapping[str, float]],
    *,
    rho: float,
    fig_path: Path,
) -> None:
    """Single-panel, print-legible version of the total-sensitivity plot for
    fig:c1a_total_main. Styling-only changes vs. plot_metric_grid() in the
    source script: one explicit-size panel (no multi-rho grid machinery,
    since only rho=0.6 is plotted here), larger fonts, and a single x-axis
    label (the source script draws the x-label twice -- once via
    ax.set_xlabel and once via fig.supxlabel -- which is redundant for a
    single panel and is corrected here by keeping only the axis-level label;
    FIG-5/CONFIRMED). No change to the plotted data.
    """
    metric_key = "q_total"
    slope_key = "loglog_slope_q_total"

    subset = [r for r in rows if abs(float(r["rho"]) - float(rho)) <= 1e-12]
    subset = sorted(subset, key=lambda r: float(r["L"]))
    xs = np.array([float(r["L"]) for r in subset], dtype=float)
    slope_map = {s["method"]: s for s in slope_rows if abs(float(s["rho"]) - float(rho)) <= 1e-12}
    x_mults = x_multipliers(len(PLOT_ORDER), log2_span=0.10)

    # Native figure size chosen so that, at the recommended inclusion width
    # of 0.75\linewidth (5.5in text width => ~4.125in printed), the downscale
    # factor is small enough that 13-15pt source fonts remain >=8pt printed.
    fig, ax = plt.subplots(figsize=(6.6, 4.0))

    for idx, method in enumerate(PLOT_ORDER):
        meta = METHOD_INDEX[method]
        ys = np.array([float(r[f"{method}_{metric_key}"]) for r in subset], dtype=float)
        ys = np.where(np.isfinite(ys) & (ys < PLOT_Y_FLOOR), PLOT_Y_FLOOR, ys)
        slope = float(slope_map.get(method, {}).get(slope_key, float("nan")))
        if np.isfinite(slope):
            # Print |slope| < 0.005 as 0.00 (avoid a "-0.00" printing artifact).
            slope_txt = "0.00" if abs(slope) < 0.005 else f"{slope:.2f}"
            label = f"{meta['label']} (slope={slope_txt})"
        else:
            label = meta["label"]
        xj = xs * float(x_mults[idx])
        ax.plot(
            xj,
            ys,
            label=label,
            color=meta["color"],
            linestyle=meta["ls"],
            marker=meta["marker"],
            linewidth=2.3,
            markersize=7.0,
            markerfacecolor=("white" if meta["marker"] in {"s", "D", "^", "v", "X", "P"} else meta["color"]),
            markeredgewidth=1.0,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(bottom=PLOT_Y_FLOOR)
    ax.set_xticks(xs)
    # Label only a subset of the evaluated lengths (ticks kept at all of them)
    # so neighbouring labels on the log axis do not run together.
    shown = {3, 4, 8, 16, 32, 64, 128, 256, 512}
    ax.set_xticklabels([str(int(v)) if int(v) in shown else "" for v in xs], rotation=0, ha="center")
    ax.tick_params(axis="both", labelsize=13.0, pad=2.0)
    ax.grid(True, which="major", linestyle="--", alpha=0.34)
    ax.grid(True, which="minor", linestyle=":", alpha=0.16)
    ax.set_xlabel("cycle length $L$", fontsize=15.0, labelpad=4.0)
    ax.set_ylabel("total sensitivity $q(L)$", fontsize=15.0, labelpad=6.0)

    # Legend below the axes so it does not cover the SDCD / WG+SMNC curves.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        frameon=False,
        fontsize=12.0,
        ncol=2,
        handletextpad=0.5,
        columnspacing=1.2,
    )

    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def plot_total_and_min(
    rows: Sequence[Mapping[str, float]],
    *,
    rho: float,
    fig_path: Path,
) -> None:
    """Two-panel figure for fig:c1a_total_main, sized for the full 5.5in text
    width: (a) total active-edge sensitivity q(L) = |sum_e grad_e|; (b) the
    minimum per-edge gradient min_e |grad_e| over the cycle's edges (column
    *_min_abs). On these symmetric cycles every edge receives the same
    gradient, so (b) equals q(L)/L. Values below PLOT_Y_FLOOR are drawn at
    the floor, as in the single-panel version. No change to the computed data.
    """
    subset = [r for r in rows if abs(float(r["rho"]) - float(rho)) <= 1e-12]
    subset = sorted(subset, key=lambda r: float(r["L"]))
    xs = np.array([float(r["L"]) for r in subset], dtype=float)
    x_mults = x_multipliers(len(PLOT_ORDER), log2_span=0.10)
    shown = {4, 16, 64, 256}

    with plt.rc_context({"font.size": 8.0}):
        fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.15))
        panels = (
            ("q_total", r"total sensitivity $q(L)$", r"(a) total over the cycle"),
            ("min_abs", r"min per-edge gradient", r"(b) minimum per edge"),
        )
        for ax, (key, ylabel, title) in zip(axes, panels):
            for idx, method in enumerate(PLOT_ORDER):
                meta = METHOD_INDEX[method]
                ys = np.array([float(r[f"{method}_{key}"]) for r in subset], dtype=float)
                ys = np.where(np.isfinite(ys) & (ys < PLOT_Y_FLOOR), PLOT_Y_FLOOR, ys)
                ax.plot(
                    xs * float(x_mults[idx]),
                    ys,
                    label=meta["label"],
                    color=meta["color"],
                    linestyle=meta["ls"],
                    marker=meta["marker"],
                    linewidth=1.3,
                    markersize=3.6,
                    markerfacecolor=("white" if meta["marker"] in {"s", "D", "^", "v", "X", "P"} else meta["color"]),
                    markeredgewidth=0.8,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(bottom=PLOT_Y_FLOOR / 3, top=30.0)
            ax.set_yticks([1e-15, 1e-10, 1e-5, 1e0])
            ax.set_xticks(xs)
            ax.set_xticklabels([str(int(v)) if int(v) in shown else "" for v in xs])
            ax.minorticks_off()
            ax.tick_params(axis="both", labelsize=7.0, pad=1.5)
            ax.grid(True, which="major", linestyle="--", alpha=0.3)
            ax.set_xlabel("cycle length $L$", fontsize=8.0, labelpad=1.5)
            ax.set_ylabel(ylabel, fontsize=8.0, labelpad=2.0)
            ax.set_title(title, fontsize=8.0, pad=3.0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=len(PLOT_ORDER),
                   frameon=False, fontsize=7.5, handlelength=2.6, handletextpad=0.4, columnspacing=1.2)
        fig.tight_layout(rect=[0, 0.09, 1, 1], w_pad=1.2)
        fig.savefig(fig_path, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def print_quick_summary(rows: Sequence[Mapping[str, float]], slope_rows: Sequence[Mapping[str, float]], rhos: Sequence[float]) -> None:
    print("=" * 96)
    print("C1a log-log slopes for per-edge sensitivity s(L)")
    for rho in rhos:
        print(f"rho={rho:g}")
        sub = [s for s in slope_rows if abs(float(s["rho"]) - float(rho)) <= 1e-12]
        for method in PLOT_ORDER:
            row = next((s for s in sub if s["method"] == method), None)
            if row is not None:
                print(f"  {method}: {float(row['loglog_slope_s_per_edge']):.3f}")
    print("=" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Camera-ready regeneration of fig:c1a_total_main (total sensitivity on "
            "symmetric long cycles). Computation copied verbatim from "
            "experiments/probes/c1a_long_cycle_prob_sdcd_yfloor.py; only plotting "
            "code/styling/output paths differ."
        )
    )
    parser.add_argument("--lengths", type=str, default="3,4,5,6,8,12,16,24,32,64,128,256,512")
    parser.add_argument("--rhos", type=str, default="0.6")
    parser.add_argument("--barrier-s", type=float, default=1.001)
    parser.add_argument("--sdcd-mode", type=str, default="power_iteration", choices=["power_iteration", "cycle_exact"])
    parser.add_argument("--sdcd-pi-steps", type=int, default=15)
    parser.add_argument("--sdcd-pi-eps", type=float, default=1e-6)
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--w-bound", type=float, default=5.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    parser.add_argument("--out-dir", type=str, default="c1a_total_regen")
    parser.add_argument("--plot-methods", type=str, default=DEFAULT_PLOT_METHODS, help="Comma-separated method keys. Available: " + ",".join(METHOD_INDEX.keys()))
    args = parser.parse_args()

    global PLOT_ORDER
    PLOT_ORDER = parse_str_list(args.plot_methods)
    unknown_methods = [m for m in PLOT_ORDER if m not in METHOD_INDEX]
    if unknown_methods:
        raise ValueError(f"Unknown plot method(s): {unknown_methods}. Available: {sorted(METHOD_INDEX)}")

    lengths = parse_int_list(args.lengths)
    rhos = parse_float_list(args.rhos)
    if max(lengths) > 64:
        print(
            "[warning] Large lengths may be slow because DAGMA/NOTEARS are evaluated on full matrices.",
            file=sys.stderr,
        )
    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = build_rows(
        lengths,
        rhos,
        barrier_s=float(args.barrier_s),
        sdcd_mode=str(args.sdcd_mode),
        sdcd_pi_steps=int(args.sdcd_pi_steps),
        sdcd_pi_eps=float(args.sdcd_pi_eps),
        mu_cycle=float(args.mu_cycle),
        smnc_gamma=float(args.smnc_gamma),
        smnc_tau=float(args.smnc_tau),
        tau_g=float(args.tau_g),
        w_bound=float(args.w_bound),
        device=device,
        dtype=dtype,
    )
    slope_rows = build_slope_rows(rows, rhos)

    save_csv_rows(rows, out_dir / "c1a_long_cycle_prob.csv")
    save_csv_rows(slope_rows, out_dir / "c1a_long_cycle_slopes.csv")

    assert len(rhos) == 1, "This camera-ready regeneration targets the single-panel rho=0.6 figure only."
    plot_total_and_min(
        rows,
        rho=float(rhos[0]),
        fig_path=out_dir / "c1a_long_cycle_total_min.pdf",
    )

    print_quick_summary(rows, slope_rows, rhos)
    print("Done.")
    print(f"lengths      : {lengths}")
    print(f"rhos         : {rhos}")
    print(f"sdcd         : {args.sdcd_mode} (steps={args.sdcd_pi_steps}, eps={args.sdcd_pi_eps:g})")
    print(f"plot methods : {PLOT_ORDER}")
    print(f"out_dir      : {out_dir.resolve()}")


if __name__ == "__main__":
    main()
