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


def apply_paper_style() -> None:
    """Readable appendix defaults with more breathing room for multi-panel figures."""
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 12.0,
        "axes.titlesize": 14.0,
        "axes.labelsize": 12.5,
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
    {"key": "smnc_cycle_gated", "label": "gated SMNC cycle", "color": "#2ca02c", "marker": "P", "ls": ":"},
    # {"key": "wg_backbone", "label": "Legacy WG backbone", "color": "C7", "marker": "P", "ls": ":"},
    # {"key": "wg_old_cycle", "label": "Legacy WG + unnormalized closure", "color": "C6", "marker": "X", "ls": "-."},
    {"key": "wg_smnc", "label": "bounded WG + SMNC", "color": "C2", "marker": "^", "ls": "-."},
    {"key": "wg_smnc_gated", "label": "bounded WG + gated SMNC", "color": "#2ca02c", "marker": "P", "ls": "-."},
]
METHOD_INDEX = {m["key"]: m for m in METHODS}
# DEFAULT_PLOT_METHODS = "dagma,notears,sdcd,old_cycle,smnc_cycle,wg_old_cycle,wg_smnc"
DEFAULT_PLOT_METHODS = "dagma,notears,sdcd,smnc_cycle,smnc_cycle_gated,wg_smnc,wg_smnc_gated"
PLOT_ORDER = [tok.strip() for tok in DEFAULT_PLOT_METHODS.split(",") if tok.strip()]


def parse_int_list(text: str) -> List[int]:
    vals: List[int] = []
    for tok in text.split(","):
        tok = tok.strip()
        if tok:
            vals.append(int(tok))
    if not vals:
        raise ValueError("No valid integer values were provided.")
    return vals


def parse_float_list(text: str) -> List[float]:
    vals: List[float] = []
    for tok in text.split(","):
        tok = tok.strip()
        if tok:
            vals.append(float(tok))
    if not vals:
        raise ValueError("No valid float values were provided.")
    return vals


def parse_str_list(text: str) -> List[str]:
    vals: List[str] = []
    for tok in text.split(","):
        tok = tok.strip()
        if tok:
            vals.append(tok)
    if not vals:
        raise ValueError("No valid string values were provided.")
    return vals


def cycle_support(
    L: int,
    *,
    offset: int,
    d: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if L < 2:
        raise ValueError("Cycle length must be at least 2.")
    B = torch.zeros((d, d), device=device, dtype=dtype)
    for i in range(L):
        B[offset + i, offset + ((i + 1) % L)] = 1.0
    return B


def build_two_cycle_support(
    L_dom: int,
    L_weak: int,
    *,
    rho_dom: float,
    rho_weak: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d = int(L_dom) + int(L_weak)
    B_dom = cycle_support(L_dom, offset=0, d=d, device=device, dtype=dtype)
    B_weak = cycle_support(L_weak, offset=L_dom, d=d, device=device, dtype=dtype)
    B_all = B_dom + B_weak
    X = float(rho_dom) * B_dom + float(rho_weak) * B_weak
    return X, B_dom, B_weak, B_all


def h_logdet_torch(A: torch.Tensor, s: float) -> torch.Tensor:
    d = int(A.shape[0])
    I = torch.eye(d, device=A.device, dtype=A.dtype)
    M = float(s) * I - (A * A)
    sign, logabsdet = torch.linalg.slogdet(M)
    if not torch.all(sign > 0):
        raise RuntimeError(f"log-det barrier out of domain for s={s:g}")
    return -logabsdet + float(d) * math.log(float(s))


def dagma_value_and_grad_original(A: torch.Tensor, s: float) -> Tuple[float, torch.Tensor]:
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
    return float(h.item()), grad.detach()


def _sdcd_normalize(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v).clamp_min(float(eps))


def _sdcd_power_iteration_gradient(
    adj_mtx: torch.Tensor,
    *,
    n_steps: int = 15,
    pi_eps: float = 1e-6,
) -> torch.Tensor:
    """Power-iteration Perron-gradient direction used as SDCD-style local signal.

    This reproduces the straight-through local direction of SDCD's power-iteration
    spectral penalty: iterate on adj_mtx + eps under no_grad, detach the Perron
    outer product, and use it as the gradient of a local linearized penalty.
    """
    if adj_mtx.ndim != 2 or adj_mtx.shape[0] != adj_mtx.shape[1]:
        raise ValueError("SDCD power-iteration surrogate expects a square adjacency matrix.")
    d = int(adj_mtx.shape[0])
    with torch.no_grad():
        A_pi = adj_mtx.detach().clamp_min(0.0) + float(pi_eps)
        u = torch.ones(d, device=adj_mtx.device, dtype=adj_mtx.dtype)
        v = torch.ones(d, device=adj_mtx.device, dtype=adj_mtx.dtype)
        u = _sdcd_normalize(u)
        v = _sdcd_normalize(v)
        for _ in range(int(n_steps)):
            u = _sdcd_normalize(A_pi.T @ u)
            v = _sdcd_normalize(A_pi @ v)
        grad = torch.outer(u, v) / (torch.dot(u, v) + float(pi_eps))
    return grad.detach()


def _sdcd_block_exact_gradient(
    A: torch.Tensor,
    B_dom: torch.Tensor,
    B_weak: torch.Tensor,
    *,
    rho_dom: float,
    rho_weak: float,
    tie_tol: float = 1e-12,
) -> torch.Tensor:
    """Analytic spectral subgradient for two disconnected uniform cycle blocks.

    When rho_dom > rho_weak, the spectral radius is controlled by the dominant
    block and the weak block receives zero exact spectral-gradient signal.  If
    the two block radii tie, this returns the symmetric average over active
    maximal blocks as a deterministic subgradient choice.
    """
    grad = torch.zeros_like(A)
    radii = [("dom", float(rho_dom), B_dom), ("weak", float(rho_weak), B_weak)]
    rho_max = max(r for _, r, _ in radii)
    active = [(name, r, B) for name, r, B in radii if abs(r - rho_max) <= float(tie_tol)]
    if not active:
        return grad
    block_weight = 1.0 / float(len(active))
    for _, _, B in active:
        L = int(B.bool().sum().item())
        if L <= 0:
            continue
        grad = grad + B * (block_weight / float(L))
    return grad.detach()


def sdcd_value_and_grad(
    A: torch.Tensor,
    B_dom: torch.Tensor,
    B_weak: torch.Tensor,
    *,
    rho_dom: float,
    rho_weak: float,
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
    if mode_key in {"block_exact", "exact", "dominant_exact"}:
        grad = _sdcd_block_exact_gradient(A, B_dom, B_weak, rho_dom=float(rho_dom), rho_weak=float(rho_weak))
        h = float((grad * A.detach().clamp_min(0.0)).sum().item())
        return h, grad.detach()
    raise ValueError(f"Unknown SDCD mode: {mode!r}")




def _cyclic_soft_union(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    tau_ = float(max(tau, 1e-8))
    return tau_ * torch.logaddexp(a / tau_, b / tau_)


def _cyclic_soft_maxplus_square(u: torch.Tensor, tau: float) -> torch.Tensor:
    """Exact soft max-plus square for a single circulant cycle block.

    The vector u stores log-scores by cyclic offset.  This is much faster than
    full d x d x d closure and is exact for the two-disconnected-cycle probe.
    """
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
    if int(L) < 2:
        raise ValueError("Cycle length must be at least 2.")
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


def cyclic_head_block_value_and_edge_grad(
    L: int,
    rho: float,
    *,
    d_total: int,
    rounds: int,
    cycle_head: str,
    smnc_tau: float,
    smnc_gamma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[float, float]:
    """Mean-diagonal cycle-loss contribution and active-edge gradient for one block.

    Returns (block_loss_contribution, per_edge_gradient_wrt_G).  The loss is
    weighted by L / d_total, because the diagonal BCE averages over all nodes in
    the two-cycle graph.  Symmetry makes every active edge in the block receive
    the same gradient.
    """
    rho_safe = min(max(float(rho), 1e-300), 1.0 - 1e-12)
    with torch.enable_grad():
        log_rho = torch.tensor(math.log(rho_safe), device=device, dtype=dtype, requires_grad=True)
        raw_scores = _cyclic_raw_scores_from_logrho(
            int(L), log_rho, rounds=int(rounds), smnc_tau=float(smnc_tau)
        )
        raw_final_diag = raw_scores[-1][0]
        head = str(cycle_head).strip().lower()
        if head in {"unnorm", "unnorm_final", "dyadic_unnorm", "final_unnorm"}:
            logit = raw_final_diag
        elif head in {"smnc_final", "final", "smnc"}:
            logit = raw_final_diag / float(2.0 ** (float(smnc_gamma) * int(rounds)))
        else:
            raise ValueError(f"Unsupported cycle_head: {cycle_head!r}")
        node_loss = torch.nn.functional.softplus(logit)
        weighted_loss = (float(L) / float(d_total)) * node_loss
        (grad_logrho,) = torch.autograd.grad(weighted_loss, [log_rho], create_graph=False, retain_graph=False)
    # grad_logrho = sum_e dLoss/dG_e * G_e = L * grad_edge * rho.
    grad_edge = float(grad_logrho.detach().item()) / (float(L) * rho_safe)
    return float(weighted_loss.detach().item()), float(grad_edge)


def closure_two_cycle_value_and_grad_fast(
    X: torch.Tensor,
    B_dom: torch.Tensor,
    B_weak: torch.Tensor,
    *,
    rho_dom: float,
    rho_weak: float,
    cycle_head: str,
    smnc_tau: float,
    smnc_gamma: float,
) -> Tuple[float, torch.Tensor]:
    """Fast exact closure-head gradient for the disconnected two-cycle probe."""
    d_total = int(X.shape[0])
    L_dom = int(B_dom.bool().sum().item())
    L_weak = int(B_weak.bool().sum().item())
    rounds = int(math.ceil(math.log2(d_total))) if d_total > 1 else 0
    loss_dom, grad_dom = cyclic_head_block_value_and_edge_grad(
        L_dom,
        float(rho_dom),
        d_total=d_total,
        rounds=rounds,
        cycle_head=cycle_head,
        smnc_tau=float(smnc_tau),
        smnc_gamma=float(smnc_gamma),
        device=X.device,
        dtype=X.dtype,
    )
    loss_weak, grad_weak = cyclic_head_block_value_and_edge_grad(
        L_weak,
        float(rho_weak),
        d_total=d_total,
        rounds=rounds,
        cycle_head=cycle_head,
        smnc_tau=float(smnc_tau),
        smnc_gamma=float(smnc_gamma),
        device=X.device,
        dtype=X.dtype,
    )
    grad = B_dom * float(grad_dom) + B_weak * float(grad_weak)
    return float(loss_dom + loss_weak), grad.detach()


def _soft_union(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    tau_ = float(max(tau, 1e-8))
    return tau_ * torch.logaddexp(a / tau_, b / tau_)


def _soft_maxplus_product_exact(X: torch.Tensor, Y: torch.Tensor, tau: float) -> torch.Tensor:
    """Exact soft max-plus product: tau * logsum_m exp((X_im + Y_mj)/tau)."""
    tau_ = float(max(tau, 1e-8))
    scores = X[:, :, None] + Y[None, :, :]
    return tau_ * torch.logsumexp(scores / tau_, dim=1)


def smnc_scale_scores_from_G(
    G: torch.Tensor,
    *,
    smnc_tau: float,
    smnc_gamma: float,
    normalize: bool,
) -> List[torch.Tensor]:
    d = int(G.shape[0])
    eye = torch.eye(d, device=G.device, dtype=torch.bool)
    logG = torch.where(G > 0, torch.log(G.clamp_min(EPS)), torch.full_like(G, NEG_INF))
    logG = logG.masked_fill(eye, NEG_INF)
    scores: List[torch.Tensor] = [logG]
    U = logG
    K = int(math.ceil(math.log2(d))) if d > 1 else 0
    for _ in range(K):
        UU = _soft_maxplus_product_exact(U, U, tau=float(smnc_tau))
        U = _soft_union(U, UU, tau=float(smnc_tau))
        scores.append(U)
    if normalize:
        out: List[torch.Tensor] = []
        for k, S in enumerate(scores):
            out.append(S / float(2.0 ** (float(smnc_gamma) * k)))
        return out
    return scores


def closure_cycle_loss_from_G(
    G: torch.Tensor,
    *,
    cycle_head: str,
    smnc_tau: float,
    smnc_gamma: float,
) -> torch.Tensor:
    """Diagonal cycle loss used for direct and WG closure-head probes.

    cycle_head="unnorm" uses the raw final dyadic closure logit.
    cycle_head="smnc_final" uses the scale-normalized final dyadic logit.
    The loss is mean_i softplus(S_ii), matching the diagonal zero-target BCE.
    """
    head = str(cycle_head).strip().lower()
    raw_scores = smnc_scale_scores_from_G(G, smnc_tau=float(smnc_tau), smnc_gamma=float(smnc_gamma), normalize=False)
    if head in {"unnorm", "unnorm_final", "dyadic_unnorm", "final_unnorm"}:
        S_cycle = raw_scores[-1]
    elif head in {"smnc_final", "final", "smnc"}:
        k_final = len(raw_scores) - 1
        S_cycle = raw_scores[-1] / float(2.0 ** (float(smnc_gamma) * k_final))
    else:
        raise ValueError(f"Unsupported cycle_head: {cycle_head!r}")
    return torch.nn.functional.softplus(torch.diagonal(S_cycle)).mean()


def closure_value_and_grad(
    G: torch.Tensor,
    *,
    cycle_head: str,
    smnc_tau: float,
    smnc_gamma: float,
) -> Tuple[float, torch.Tensor]:
    with torch.enable_grad():
        G_var = G.detach().clone().requires_grad_(True)
        loss = closure_cycle_loss_from_G(
            G_var,
            cycle_head=str(cycle_head),
            smnc_tau=float(smnc_tau),
            smnc_gamma=float(smnc_gamma),
        )
        (gradG,) = torch.autograd.grad(loss, [G_var], create_graph=False, retain_graph=False)
    return float(loss.detach().item()), gradG.detach()


def summarize_cycle_signal(signal: torch.Tensor, B: torch.Tensor) -> Dict[str, float]:
    vals = signal[B.bool()]
    if vals.numel() == 0:
        return {"s_per_edge": 0.0, "q_total": 0.0, "max_abs": 0.0, "min_abs": 0.0, "rel_symmetry_gap": 0.0}
    abs_vals = vals.abs()
    mean_abs = float(abs_vals.mean().item())
    max_abs = float(abs_vals.max().item())
    min_abs = float(abs_vals.min().item())
    sum_raw = float(vals.sum().item())
    q_total = abs(sum_raw)
    denom = max(mean_abs, 1e-300)
    rel_gap = (max_abs - min_abs) / denom
    return {
        "s_per_edge": mean_abs,
        "q_total": float(q_total),
        "max_abs": max_abs,
        "min_abs": min_abs,
        "rel_symmetry_gap": float(rel_gap),
    }


def summarize_two_cycles(signal: torch.Tensor, B_dom: torch.Tensor, B_weak: torch.Tensor) -> Dict[str, float]:
    dom = summarize_cycle_signal(signal, B_dom)
    weak = summarize_cycle_signal(signal, B_weak)
    q_dom = float(dom["q_total"])
    q_weak = float(weak["q_total"])
    s_dom = float(dom["s_per_edge"])
    s_weak = float(weak["s_per_edge"])
    denom_q = max(q_dom, 1e-300)
    denom_s = max(s_dom, 1e-300)
    return {
        "dom_s_per_edge": s_dom,
        "weak_s_per_edge": s_weak,
        "dom_q_total": q_dom,
        "weak_q_total": q_weak,
        "weak_over_dom_q": q_weak / denom_q,
        "weak_over_dom_s": s_weak / denom_s,
        "weak_share_q": q_weak / max(q_dom + q_weak, 1e-300),
        "dom_rel_symmetry_gap": float(dom["rel_symmetry_gap"]),
        "weak_rel_symmetry_gap": float(weak["rel_symmetry_gap"]),
    }




def make_multihop_reverse_gate_noisy_or(
    G: torch.Tensor,
    *,
    K: int,
    active_mask: torch.Tensor | None = None,
    include_direct: bool = True,
    eps: float = 0.0,
    power: float = 1.0,
    rescale_active_mean: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detached multi-hop noisy-or reverse gate.

    R_ij is a noisy-or reachability score from i to j using powers G, G^2, ..., G^K.
    The edge gate is C_uv = R_vu, i.e. a proposed u->v edge is gated by evidence
    that v can already reach u.  This is a diagnostic gradient gate, not a new
    differentiable loss.
    """
    if int(K) < 1:
        raise ValueError("K must be >= 1.")
    d = int(G.shape[0])
    eye = torch.eye(d, device=G.device, dtype=G.dtype)
    G0 = G.detach().clamp(min=0.0, max=1.0) * (1.0 - eye)
    if active_mask is not None:
        G0 = G0 * active_mask.detach().to(device=G.device, dtype=G.dtype)
    not_reached = torch.ones_like(G0)
    P = G0.clone()
    for power_idx in range(1, int(K) + 1):
        if include_direct or power_idx >= 2:
            P_clamped = P.clamp(min=0.0, max=1.0)
            not_reached = not_reached * (1.0 - P_clamped)
        if power_idx != int(K):
            P = P @ G0
    R = (1.0 - not_reached) * (1.0 - eye)
    gate = R.T * (1.0 - eye)
    if float(power) != 1.0:
        gate = gate.clamp_min(0.0).pow(float(power))
    if eps > 0.0:
        gate = gate.clamp_min(float(eps)) * (1.0 - eye)
    if rescale_active_mean and active_mask is not None:
        active = active_mask.detach().to(device=G.device, dtype=torch.bool)
        if bool(active.any().item()):
            mean_gate = gate[active].mean().clamp_min(1e-300)
            gate = gate / mean_gate
    return gate.detach(), R.detach()

def induced_a_signal_factorized_fast(
    X: torch.Tensor,
    B_all: torch.Tensor,
    *,
    dagma_grad: torch.Tensor,
    old_grad: torch.Tensor,
    smnc_grad: torch.Tensor,
    smnc_gated_grad: torch.Tensor,
    mu_cycle: float,
    tau_g: float,
    w_bound: float,
) -> Dict[str, torch.Tensor]:
    """Implementation-faithful one-step A-space signals for legacy and bounded WG.

    Legacy WG follows the old free-magnitude factorization A=(W o G), with
    W_e=1 and G_e=rho_k on active cycle edges.  Bounded WG+SMNC follows the
    structural-separation backbone W_f=beta tanh(M), initialized so W_f,e=1
    and G_e=rho_k.  Both routes are matched to the same effective block-cyclic
    adjacency X before taking one infinitesimal structural step.
    """
    active = (B_all > 0).to(dtype=X.dtype)
    G = X * active
    dG_dZ = (G * (1.0 - G) / float(tau_g)) * active

    # Legacy/free-magnitude WG: W=1 and dW/dU=1 on active entries.
    W = active
    legacy_barrier = -(((G * 1.0) ** 2) + ((W * dG_dZ) ** 2)) * dagma_grad * active
    legacy_unnorm = legacy_barrier - float(mu_cycle) * W * (dG_dZ ** 2) * old_grad * active

    # Bounded WG+SMNC: W_f=1 and dW_f/dM=beta(1 - (1/beta)^2) on active entries.
    Wf = active
    tanh_on = 1.0 / float(w_bound)
    dWf_on = float(w_bound) * (1.0 - tanh_on * tanh_on)
    dWf_dM = active * float(dWf_on)
    bounded_barrier = -(((G * dWf_dM) ** 2) + ((Wf * dG_dZ) ** 2)) * dagma_grad * active
    bounded_smnc = bounded_barrier - float(mu_cycle) * Wf * (dG_dZ ** 2) * smnc_grad * active
    bounded_smnc_gated = bounded_barrier - float(mu_cycle) * Wf * (dG_dZ ** 2) * smnc_gated_grad * active

    return {
        "wg_backbone": legacy_barrier.detach(),
        "wg_old_cycle": legacy_unnorm.detach(),
        "wg_smnc": bounded_smnc.detach(),
        "wg_smnc_gated": bounded_smnc_gated.detach(),
    }


def compute_single_setting(
    L_dom: int,
    L_weak: int,
    rho_weak: float,
    *,
    rho_dom: float,
    barrier_s: float,
    sdcd_mode: str,
    sdcd_pi_steps: int,
    sdcd_pi_eps: float,
    mu_cycle: float,
    smnc_gamma: float,
    smnc_tau: float,
    tau_g: float,
    w_bound: float,
    off_g: float,
    z_diag: float,
    gate_power: float,
    gate_include_direct: bool,
    gate_rescale_active_mean: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, float]:
    X, B_dom, B_weak, B_all = build_two_cycle_support(
        L_dom,
        L_weak,
        rho_dom=float(rho_dom),
        rho_weak=float(rho_weak),
        device=device,
        dtype=dtype,
    )
    rho_ratio = float(rho_weak) / max(float(rho_dom), 1e-300)

    dagma_h, dagma_grad = dagma_value_and_grad_original(X, s=float(barrier_s))
    notears_h, notears_grad = notears_value_and_grad(X)
    sdcd_h, sdcd_grad = sdcd_value_and_grad(
        X,
        B_dom,
        B_weak,
        rho_dom=float(rho_dom),
        rho_weak=float(rho_weak),
        mode=str(sdcd_mode),
        n_steps=int(sdcd_pi_steps),
        pi_eps=float(sdcd_pi_eps),
    )
    old_value, old_grad = closure_two_cycle_value_and_grad_fast(
        X,
        B_dom,
        B_weak,
        rho_dom=float(rho_dom),
        rho_weak=float(rho_weak),
        cycle_head="unnorm",
        smnc_tau=float(smnc_tau),
        smnc_gamma=float(smnc_gamma),
    )
    smnc_value, smnc_grad = closure_two_cycle_value_and_grad_fast(
        X,
        B_dom,
        B_weak,
        rho_dom=float(rho_dom),
        rho_weak=float(rho_weak),
        cycle_head="smnc_final",
        smnc_tau=float(smnc_tau),
        smnc_gamma=float(smnc_gamma),
    )

    gate_K = max(1, int(max(L_dom, L_weak) - 1))
    reverse_gate, reverse_R = make_multihop_reverse_gate_noisy_or(
        X,
        K=gate_K,
        active_mask=B_all,
        include_direct=bool(gate_include_direct),
        power=float(gate_power),
        rescale_active_mean=bool(gate_rescale_active_mean),
    )
    smnc_gated_grad = smnc_grad * reverse_gate

    wg_signals = induced_a_signal_factorized_fast(
        X,
        B_all,
        dagma_grad=dagma_grad,
        old_grad=old_grad,
        smnc_grad=smnc_grad,
        smnc_gated_grad=smnc_gated_grad,
        mu_cycle=float(mu_cycle),
        tau_g=float(tau_g),
        w_bound=float(w_bound),
    )

    signal_map: Dict[str, torch.Tensor] = {
        "dagma": dagma_grad,
        "notears": notears_grad,
        "sdcd": sdcd_grad,
        "old_cycle": old_grad,
        "smnc_cycle": smnc_grad,
        "smnc_cycle_gated": smnc_gated_grad,
        **wg_signals,
    }

    row: Dict[str, float] = {
        "L_dom": float(L_dom),
        "L_weak": float(L_weak),
        "d": float(int(L_dom) + int(L_weak)),
        "rho_dom": float(rho_dom),
        "rho_weak": float(rho_weak),
        "rho_ratio": float(rho_ratio),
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
        "gate_dom_mean": float(reverse_gate[B_dom.bool()].mean().item()),
        "gate_weak_mean": float(reverse_gate[B_weak.bool()].mean().item()),
        "gate_weak_over_dom": float(reverse_gate[B_weak.bool()].mean().item() / max(reverse_gate[B_dom.bool()].mean().item(), 1e-300)),
    }

    for method, signal in signal_map.items():
        stats = summarize_two_cycles(signal, B_dom, B_weak)
        for k, v in stats.items():
            row[f"{method}_{k}"] = float(v)
    return row


def build_rows(
    lengths: Sequence[int],
    rho_weaks: Sequence[float],
    *,
    weak_length_mode: str,
    rho_dom: float,
    barrier_s: float,
    sdcd_mode: str,
    sdcd_pi_steps: int,
    sdcd_pi_eps: float,
    mu_cycle: float,
    smnc_gamma: float,
    smnc_tau: float,
    tau_g: float,
    w_bound: float,
    off_g: float,
    z_diag: float,
    gate_power: float,
    gate_include_direct: bool,
    gate_rescale_active_mean: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    mode = str(weak_length_mode).strip().lower()
    for L in lengths:
        if mode in {"same", "equal"}:
            L_weak = int(L)
        elif mode in {"half"}:
            L_weak = max(2, int(math.ceil(int(L) / 2)))
        elif mode in {"double"}:
            L_weak = 2 * int(L)
        else:
            raise ValueError(f"Unknown weak_length_mode: {weak_length_mode!r}")
        for rho_weak in rho_weaks:
            rows.append(
                compute_single_setting(
                    int(L),
                    int(L_weak),
                    float(rho_weak),
                    rho_dom=float(rho_dom),
                    barrier_s=float(barrier_s),
                    sdcd_mode=str(sdcd_mode),
                    sdcd_pi_steps=int(sdcd_pi_steps),
                    sdcd_pi_eps=float(sdcd_pi_eps),
                    mu_cycle=float(mu_cycle),
                    smnc_gamma=float(smnc_gamma),
                    smnc_tau=float(smnc_tau),
                    tau_g=float(tau_g),
                    w_bound=float(w_bound),
                    off_g=float(off_g),
                    z_diag=float(z_diag),
                    gate_power=float(gate_power),
                    gate_include_direct=bool(gate_include_direct),
                    gate_rescale_active_mean=bool(gate_rescale_active_mean),
                    device=device,
                    dtype=dtype,
                )
            )
    return rows


def save_csv_rows(rows: Sequence[Mapping[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("rows is empty")
    keys = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def x_multipliers(n: int, log2_span: float = 0.05) -> np.ndarray:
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
    *,
    lengths: Sequence[int],
    metric_suffix: str,
    y_label: str,
    title: str,
    fig_path: Path,
    logy: bool = True,
    legend_y: float = 0.935,
    legend_fontsize: float = 11.0,
    x_key: str = "rho_ratio",
    x_label: str = r"weak-cycle strength ratio $\rho_{\mathrm{weak}}/\rho_{\mathrm{dom}}$",
) -> None:
    nrows, ncols, figsize = _subplot_layout(len(lengths))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=False, squeeze=False)
    axes_flat = list(axes.ravel())
    x_mults = x_multipliers(len(PLOT_ORDER), log2_span=0.04)

    for panel_idx, (ax, L) in enumerate(zip(axes_flat, lengths)):
        subset = [r for r in rows if int(round(float(r["L_dom"]))) == int(L)]
        subset = sorted(subset, key=lambda r: float(r[x_key]))
        xs = np.array([float(r[x_key]) for r in subset], dtype=float)

        for idx, method in enumerate(PLOT_ORDER):
            meta = METHOD_INDEX[method]
            ys = np.array([float(r[f"{method}_{metric_suffix}"]) for r in subset], dtype=float)
            xj = xs * float(x_mults[idx])
            ax.plot(
                xj,
                ys,
                label=meta["label"],
                color=meta["color"],
                linestyle=meta["ls"],
                marker=meta["marker"],
                linewidth=2.05,
                markersize=5.7,
                markerfacecolor=("white" if meta["marker"] in {"s", "D", "^", "v", "X", "P"} else meta["color"]),
                markeredgewidth=0.9,
            )

        if logy:
            ax.set_yscale("log")
        ax.set_title(rf"$L_1=L_2={L}$", fontsize=13.5, pad=4)
        if xs.size > 0:
            xt = np.unique(xs)
            ax.set_xticks(xt)
            ax.set_xticklabels([f"{v:.2g}" for v in xt], rotation=0, ha="center")
        ax.tick_params(axis="both", labelsize=9.8, pad=1.6)
        ax.grid(True, which="major", linestyle="--", alpha=0.34)
        ax.grid(True, which="minor", linestyle=":", alpha=0.16)

        row_idx = panel_idx // ncols
        if row_idx == nrows - 1:
            ax.set_xlabel(x_label, fontsize=11.6, labelpad=2.0)
        else:
            ax.set_xlabel("")

    for ax in axes_flat[len(lengths):]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    top_rect = 0.84
    if str(title).strip():
        fig.suptitle(title, fontsize=15.0, y=0.985)
    else:
        top_rect = 0.88
    fig.supxlabel(x_label, fontsize=12.2, y=0.03)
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


def print_quick_summary(rows: Sequence[Mapping[str, float]], lengths: Sequence[int], rho_weaks: Sequence[float]) -> None:
    print("=" * 96)
    print("Dominant-cycle masking summary: weak/dominant total-sensitivity ratio")
    for L in lengths:
        subset_L = [r for r in rows if int(round(float(r["L_dom"]))) == int(L)]
        if not subset_L:
            continue
        print(f"L={L}")
        for rho in rho_weaks:
            row = next((r for r in subset_L if abs(float(r["rho_weak"]) - float(rho)) <= 1e-12), None)
            if row is None:
                continue
            pieces = []
            for method in PLOT_ORDER:
                val = float(row[f"{method}_weak_over_dom_q"])
                pieces.append(f"{method}={val:.3e}")
            print(f"  rho_weak={rho:g}: " + ", ".join(pieces))
    print("=" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "C1b: two-cycle dominant-masking probe with corrected legacy free-WG route. Constructs two disconnected cycles: "
            "a dominant cycle with rho_dom and a weaker cycle with rho_weak. The main metric "
            "is weak/dominant cycle sensitivity, highlighting whether a scalar surrogate focuses "
            "only on the dominant cyclic component."
        )
    )
    parser.add_argument("--lengths", type=str, default="4,8,16,32", help="Dominant cycle lengths. Default keeps exact closure reasonably fast.")
    parser.add_argument("--weak-length-mode", type=str, default="same", choices=["same", "half", "double"], help="How to choose the weak cycle length from each dominant length.")
    parser.add_argument("--rho-dom", type=float, default=0.9, help="Dominant cycle edge strength.")
    parser.add_argument("--rho-weaks", type=str, default="0.2,0.4,0.6,0.75,0.85", help="Weak cycle edge strengths; keep below rho-dom to avoid spectral-radius ties.")
    parser.add_argument("--barrier-s", type=float, default=1.001)
    parser.add_argument("--sdcd-mode", type=str, default="power_iteration", choices=["power_iteration", "block_exact"], help="SDCD curve: code-faithful power-iteration local signal or exact block-dominant spectral subgradient.")
    parser.add_argument("--sdcd-pi-steps", type=int, default=15)
    parser.add_argument("--sdcd-pi-eps", type=float, default=1e-6)
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--w-bound", type=float, default=5.0)
    parser.add_argument("--off-g", type=float, default=1e-6)
    parser.add_argument("--z-diag", type=float, default=-20.0)
    parser.add_argument("--gate-power", type=float, default=1.0, help="Power used to sharpen the detached reverse-reachability gate.")
    parser.add_argument("--gate-include-direct", action=argparse.BooleanOptionalAction, default=True, help="Include direct paths in the noisy-or reverse gate.")
    parser.add_argument("--gate-rescale-active-mean", action=argparse.BooleanOptionalAction, default=True, help="Rescale the detached gate so its active-edge mean is one for each setting.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    parser.add_argument("--out-dir", type=str, default="c1a_multicycle_exp")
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
    rho_weaks = parse_float_list(args.rho_weaks)
    if any(float(r) >= float(args.rho_dom) for r in rho_weaks):
        print(
            "[warning] At least one rho_weak >= rho_dom. The exact spectral subgradient is not unique at ties; "
            "prefer rho_weak < rho_dom for a clean dominant-cycle masking probe.",
            file=sys.stderr,
        )
    if max(lengths) > 64:
        print(
            "[warning] This script uses exact soft max-plus closure for the closure/WG curves. "
            "Lengths above 64 imply d >= 128 and may be slow on CPU.",
            file=sys.stderr,
        )

    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = build_rows(
        lengths,
        rho_weaks,
        weak_length_mode=str(args.weak_length_mode),
        rho_dom=float(args.rho_dom),
        barrier_s=float(args.barrier_s),
        sdcd_mode=str(args.sdcd_mode),
        sdcd_pi_steps=int(args.sdcd_pi_steps),
        sdcd_pi_eps=float(args.sdcd_pi_eps),
        mu_cycle=float(args.mu_cycle),
        smnc_gamma=float(args.smnc_gamma),
        smnc_tau=float(args.smnc_tau),
        tau_g=float(args.tau_g),
        w_bound=float(args.w_bound),
        off_g=float(args.off_g),
        z_diag=float(args.z_diag),
        gate_power=float(args.gate_power),
        gate_include_direct=bool(args.gate_include_direct),
        gate_rescale_active_mean=bool(args.gate_rescale_active_mean),
        device=device,
        dtype=dtype,
    )

    save_csv_rows(rows, out_dir / "c1a_multicycle_prob_gated.csv")

    plot_metric_grid(
        rows,
        lengths=lengths,
        metric_suffix="weak_over_dom_q",
        y_label="weak/dominant total sensitivity\n$q_2/q_1$",
        title="",
        fig_path=out_dir / "c1a_multicycle_weak_over_dom_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        lengths=lengths,
        metric_suffix="weak_share_q",
        y_label="weak-cycle signal share\n$q_2/(q_1+q_2)$",
        title="",
        fig_path=out_dir / "c1a_multicycle_weak_share_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        lengths=lengths,
        metric_suffix="weak_q_total",
        y_label="weak-cycle total sensitivity\n$q_2$",
        title="",
        fig_path=out_dir / "c1a_multicycle_weak_total_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        lengths=lengths,
        metric_suffix="dom_q_total",
        y_label="dominant-cycle total sensitivity\n$q_1$",
        title="",
        fig_path=out_dir / "c1a_multicycle_dominant_total_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        lengths=lengths,
        metric_suffix="weak_s_per_edge",
        y_label="weak-cycle per-edge sensitivity\n$s_2$",
        title="",
        fig_path=out_dir / "c1a_multicycle_weak_per_edge_gated.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        lengths=lengths,
        metric_suffix="weak_rel_symmetry_gap",
        y_label="weak-cycle\nrelative symmetry gap",
        title="",
        fig_path=out_dir / "c1a_multicycle_weak_symmetry_gated.pdf",
        logy=False,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )

    print_quick_summary(rows, lengths, rho_weaks)
    print("Done.")
    print(f"lengths       : {lengths}")
    print(f"weak mode     : {args.weak_length_mode}")
    print(f"rho_dom       : {args.rho_dom:g}")
    print(f"rho_weaks     : {rho_weaks}")
    print(f"sdcd          : {args.sdcd_mode} (steps={args.sdcd_pi_steps}, eps={args.sdcd_pi_eps:g})")
    print(f"plot methods  : {PLOT_ORDER}")
    print(f"out_dir       : {out_dir.resolve()}")


if __name__ == "__main__":
    main()
