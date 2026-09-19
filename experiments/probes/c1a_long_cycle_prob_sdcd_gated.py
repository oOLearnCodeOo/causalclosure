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

# Gated variant: the bounded WG+SMNC curve uses a detached multi-hop
# reverse-reachability gate internally, but is displayed with the same
# paper-facing label, "bounded WG + SMNC".


def apply_paper_style() -> None:
    """Readable appendix defaults for C1a long-cycle diagnostics."""
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 12.0,
        "axes.titlesize": 14.0,
        "axes.labelsize": 12.2,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 11.0,
        "lines.linewidth": 2.1,
        "lines.markersize": 5.8,
        "axes.linewidth": 0.9,
    })


apply_paper_style()


METHODS = [
    {"key": "dagma", "label": "DAGMA barrier", "color": "C0", "marker": "o", "ls": "-"},
    {"key": "notears", "label": "NOTEARS", "color": "C3", "marker": "D", "ls": ":"},
    {"key": "sdcd", "label": "SDCD spectral", "color": "C4", "marker": "s", "ls": "--"},
    # {"key": "old_cycle", "label": "Unnormalized closure", "color": "C1", "marker": "v", "ls": "--"},
    {"key": "smnc_cycle", "label": "SMNC cycle", "color": "C2", "marker": "^", "ls": "-"},
    # {"key": "wg_backbone", "label": "Legacy WG backbone", "color": "C7", "marker": "P", "ls": ":"},
    # {"key": "wg_old_cycle", "label": "Legacy WG + unnormalized closure", "color": "C6", "marker": "X", "ls": "-."},
    # Internally gated in this script; label remains the standard method name.
    {"key": "wg_smnc", "label": "bounded WG + SMNC", "color": "C2", "marker": "^", "ls": "-."},
]
METHOD_INDEX = {m["key"]: m for m in METHODS}
# Default omits the barrier-only WG backbone to keep the appendix panel compact.
# DEFAULT_PLOT_METHODS = "dagma,notears,sdcd,old_cycle,smnc_cycle,wg_old_cycle,wg_smnc"
DEFAULT_PLOT_METHODS = "dagma,notears,sdcd,smnc_cycle,wg_smnc"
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



def make_multihop_reverse_gate_noisy_or(
    G: torch.Tensor,
    B: torch.Tensor,
    *,
    K: int,
    include_direct: bool = True,
    power: float = 1.0,
    rescale_active_mean: bool = True,
    eps: float = 0.0,
) -> torch.Tensor:
    """Detached multi-hop noisy-or reverse gate on the active support.

    For a proposed edge u->v, the gate is C_uv = R_vu, where R is a noisy-or
    multi-hop reachability score computed from powers of G restricted to the
    active cycle support.  This is a gradient-routing diagnostic for the SMNC
    cycle term.  When rescale_active_mean=True, the mean gate over active edges
    is normalized to one, preserving the overall active-edge scale while keeping
    relative reverse-reachability weights.
    """
    if int(K) < 1:
        raise ValueError("K must be at least 1.")
    if float(power) <= 0.0:
        raise ValueError("power must be positive.")

    with torch.no_grad():
        d = int(G.shape[0])
        eye = torch.eye(d, device=G.device, dtype=G.dtype)
        active = (B > 0)
        G0 = G.detach().clamp_min(0.0) * active.to(dtype=G.dtype) * (1.0 - eye)

        not_reached = torch.ones_like(G0)
        P = G0.clone()
        for step in range(1, int(K) + 1):
            if bool(include_direct) or step >= 2:
                P_clamped = P.clamp(min=0.0, max=1.0)
                not_reached = not_reached * (1.0 - P_clamped)
            P = P @ G0

        R = (1.0 - not_reached) * (1.0 - eye)
        gate = R.T * (1.0 - eye)
        gate = gate.clamp_min(0.0).pow(float(power))
        if float(eps) > 0.0:
            gate = gate.clamp_min(float(eps)) * (1.0 - eye)
        if bool(rescale_active_mean) and active.any():
            mean_gate = gate[active].mean().clamp_min(1e-300)
            gate = gate / mean_gate
        return gate.detach()


def induced_a_signals_factorized_fast(
    X: torch.Tensor,
    B: torch.Tensor,
    *,
    dagma_grad: torch.Tensor,
    old_grad: torch.Tensor,
    smnc_grad: torch.Tensor,
    smnc_gate: torch.Tensor,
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
    bounded_smnc = bounded_barrier - float(mu_cycle) * Wf * (dG_dZ ** 2) * (smnc_grad * smnc_gate) * active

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
    gate_power: float,
    gate_include_direct: bool,
    gate_rescale_active_mean: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, float]:
    B = cycle_support(int(L), device=device, dtype=dtype)
    X = float(rho) * B

    dagma_h, dagma_grad = dagma_value_and_grad(X, s=float(barrier_s))
    notears_h, notears_grad = notears_value_and_grad(X)
    sdcd_h, sdcd_grad = sdcd_value_and_grad(
        X, B, mode=str(sdcd_mode), n_steps=int(sdcd_pi_steps), pi_eps=float(sdcd_pi_eps)
    )
    old_value, old_grad = closure_value_and_grad_fast(
        X, B, rho=float(rho), cycle_head="unnorm", smnc_tau=float(smnc_tau), smnc_gamma=float(smnc_gamma)
    )
    smnc_value, smnc_grad = closure_value_and_grad_fast(
        X, B, rho=float(rho), cycle_head="smnc_final", smnc_tau=float(smnc_tau), smnc_gamma=float(smnc_gamma)
    )
    gate_K = max(1, int(L) - 1)
    smnc_gate = make_multihop_reverse_gate_noisy_or(
        X,
        B,
        K=gate_K,
        include_direct=bool(gate_include_direct),
        power=float(gate_power),
        rescale_active_mean=bool(gate_rescale_active_mean),
    )
    wg_signals = induced_a_signals_factorized_fast(
        X,
        B,
        dagma_grad=dagma_grad,
        old_grad=old_grad,
        smnc_grad=smnc_grad,
        smnc_gate=smnc_gate,
        mu_cycle=float(mu_cycle),
        tau_g=float(tau_g),
        w_bound=float(w_bound),
    )

    stat_map: Dict[str, torch.Tensor] = {
        "dagma": dagma_grad,
        "notears": notears_grad,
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
        "sdcd_value": float(sdcd_h),
        "old_cycle_value": float(old_value),
        "smnc_cycle_value": float(smnc_value),
        "gate_K": float(gate_K),
        "gate_power": float(gate_power),
        "gate_include_direct": float(bool(gate_include_direct)),
        "gate_rescale_active_mean": float(bool(gate_rescale_active_mean)),
        "gate_active_mean": float(smnc_gate[B.bool()].mean().item()) if B.bool().any() else 0.0,
        "gate_active_min": float(smnc_gate[B.bool()].min().item()) if B.bool().any() else 0.0,
        "gate_active_max": float(smnc_gate[B.bool()].max().item()) if B.bool().any() else 0.0,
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
    gate_power: float,
    gate_include_direct: bool,
    gate_rescale_active_mean: bool,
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
                    gate_power=float(gate_power),
                    gate_include_direct=bool(gate_include_direct),
                    gate_rescale_active_mean=bool(gate_rescale_active_mean),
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


def _subplot_layout(num_panels: int) -> Tuple[int, int, Tuple[float, float]]:
    if num_panels <= 0:
        return 1, 1, (6.8, 5.8)
    if num_panels <= 3:
        return 1, int(num_panels), (7.4 * int(num_panels), 5.9)
    if num_panels == 4:
        return 2, 2, (13.6, 9.8)
    ncols = min(3, int(num_panels))
    nrows = int(math.ceil(num_panels / ncols))
    return nrows, ncols, (6.5 * ncols, 4.9 * nrows + 1.0)


def plot_metric_grid(
    rows: Sequence[Mapping[str, float]],
    slope_rows: Sequence[Mapping[str, float]],
    *,
    rhos: Sequence[float],
    metric_key: str,
    slope_key: str,
    y_label: str,
    title: str,
    fig_path: Path,
    logy: bool = True,
    legend_y: float = 0.935,
    legend_fontsize: float = 11.0,
    normalize_to_first: bool = False,
) -> None:
    nrows, ncols, figsize = _subplot_layout(len(rhos))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=False, squeeze=False)
    axes_flat = list(axes.ravel())
    x_mults = x_multipliers(len(PLOT_ORDER), log2_span=0.10)

    for panel_idx, (ax, rho) in enumerate(zip(axes_flat, rhos)):
        subset = [r for r in rows if abs(float(r["rho"]) - float(rho)) <= 1e-12]
        subset = sorted(subset, key=lambda r: float(r["L"]))
        xs = np.array([float(r["L"]) for r in subset], dtype=float)
        slope_map = {s["method"]: s for s in slope_rows if abs(float(s["rho"]) - float(rho)) <= 1e-12}

        for idx, method in enumerate(PLOT_ORDER):
            meta = METHOD_INDEX[method]
            ys = np.array([float(r[f"{method}_{metric_key}"]) for r in subset], dtype=float)
            if normalize_to_first:
                finite_pos = ys[np.isfinite(ys) & (ys > 0)]
                denom = float(finite_pos[0]) if finite_pos.size else 1.0
                ys = ys / max(denom, 1e-300)
            slope = float(slope_map.get(method, {}).get(slope_key, float("nan")))
            label = f"{meta['label']} slope={slope:.2f}" if np.isfinite(slope) else meta["label"]
            xj = xs * float(x_mults[idx])
            ax.plot(
                xj,
                ys,
                label=label,
                color=meta["color"],
                linestyle=meta["ls"],
                marker=meta["marker"],
                linewidth=2.05,
                markersize=5.7,
                markerfacecolor=("white" if meta["marker"] in {"s", "D", "^", "v", "X", "P"} else meta["color"]),
                markeredgewidth=0.9,
            )

        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_title(rf"$\rho={rho:g}$", fontsize=13.5, pad=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(v)) for v in xs], rotation=0, ha="center")
        ax.tick_params(axis="both", labelsize=9.8, pad=1.6)
        ax.grid(True, which="major", linestyle="--", alpha=0.34)
        ax.grid(True, which="minor", linestyle=":", alpha=0.16)
        row_idx = panel_idx // ncols
        if row_idx == nrows - 1:
            ax.set_xlabel("cycle length $L$", fontsize=11.6, labelpad=2.0)

    for ax in axes_flat[len(rhos):]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    top_rect = 0.84
    if str(title).strip():
        fig.suptitle(title, fontsize=15.0, y=0.985)
    else:
        top_rect = 0.88
    fig.supxlabel("cycle length $L$", fontsize=12.2, y=0.03)
    fig.supylabel(y_label, fontsize=12.2, x=0.015)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(4, max(1, len(PLOT_ORDER))),
        frameon=False,
        bbox_to_anchor=(0.5, legend_y),
        fontsize=legend_fontsize,
        columnspacing=1.0,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=[0.05, 0.06, 0.995, top_rect])
    fig.savefig(fig_path, bbox_inches="tight")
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
            "C1a gated: symmetric long-cycle local-sensitivity probe with corrected legacy free-WG route. "
            "Direct heads are evaluated on G=rho B; legacy WG uses A=(W o G) with W=1,G=rho; "
            "bounded WG+SMNC uses W_f=1,G=rho and a detached reverse-reachability gate on the SMNC Z-route."
        )
    )
    parser.add_argument("--lengths", type=str, default="3,4,5,6,8,12,16,24,32")
    parser.add_argument("--rhos", type=str, default="0.4,0.6,0.8")
    parser.add_argument("--barrier-s", type=float, default=1.001)
    parser.add_argument("--sdcd-mode", type=str, default="power_iteration", choices=["power_iteration", "cycle_exact"])
    parser.add_argument("--sdcd-pi-steps", type=int, default=15)
    parser.add_argument("--sdcd-pi-eps", type=float, default=1e-6)
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--w-bound", type=float, default=5.0)
    parser.add_argument("--gate-power", type=float, default=1.0, help="Power used to sharpen the detached reverse-reachability gate for the bounded WG+SMNC curve.")
    parser.add_argument("--gate-include-direct", action=argparse.BooleanOptionalAction, default=True, help="Include direct paths in the noisy-or reverse gate.")
    parser.add_argument("--gate-rescale-active-mean", action=argparse.BooleanOptionalAction, default=True, help="Rescale the detached gate so its active-edge mean is one for each setting.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    parser.add_argument("--out-dir", type=str, default="c1a_exp_legacy_fixed")
    parser.add_argument("--plot-methods", type=str, default=DEFAULT_PLOT_METHODS, help="Comma-separated method keys. Available: " + ",".join(METHOD_INDEX.keys()))
    parser.add_argument("--legend-y", type=float, default=0.935)
    parser.add_argument("--legend-fontsize", type=float, default=11.0)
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
        gate_power=float(args.gate_power),
        gate_include_direct=bool(args.gate_include_direct),
        gate_rescale_active_mean=bool(args.gate_rescale_active_mean),
        device=device,
        dtype=dtype,
    )
    slope_rows = build_slope_rows(rows, rhos)

    save_csv_rows(rows, out_dir / "c1a_long_cycle_prob_gated.csv")
    save_csv_rows(slope_rows, out_dir / "c1a_long_cycle_slopes_gated.csv")

    plot_metric_grid(
        rows,
        slope_rows,
        rhos=rhos,
        metric_key="s_per_edge",
        slope_key="loglog_slope_s_per_edge",
        y_label="per-edge sensitivity\n$s(L)$",
        title="",
        fig_path=out_dir / "c1a_long_cycle_prob_per_edge_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        slope_rows,
        rhos=rhos,
        metric_key="q_total",
        slope_key="loglog_slope_q_total",
        y_label="total sensitivity\n$q(L)$",
        title="",
        fig_path=out_dir / "c1a_long_cycle_prob_total_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        slope_rows,
        rhos=rhos,
        metric_key="q_total",
        slope_key="loglog_slope_q_total",
        y_label="normalized total sensitivity",
        title="",
        fig_path=out_dir / "c1a_long_cycle_prob_total_normalized_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
        normalize_to_first=True,
    )
    plot_metric_grid(
        rows,
        slope_rows,
        rhos=rhos,
        metric_key="rel_symmetry_gap",
        slope_key="loglog_slope_s_per_edge",
        y_label="relative symmetry gap",
        title="",
        fig_path=out_dir / "c1a_long_cycle_prob_symmetry_gated.pdf",
        logy=False,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )

    print_quick_summary(rows, slope_rows, rhos)
    print("Done.")
    print(f"lengths      : {lengths}")
    print(f"rhos         : {rhos}")
    print(f"sdcd         : {args.sdcd_mode} (steps={args.sdcd_pi_steps}, eps={args.sdcd_pi_eps:g})")
    print(f"gate         : power={args.gate_power:g}, include_direct={bool(args.gate_include_direct)}, rescale_active_mean={bool(args.gate_rescale_active_mean)}")
    print(f"plot methods : {PLOT_ORDER}")
    print(f"out_dir      : {out_dir.resolve()}")


if __name__ == "__main__":
    main()
