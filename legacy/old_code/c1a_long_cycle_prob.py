from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

# Robust sibling imports.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from differentiable_order_wg_newv2_debug import DagmaWGNewV2Config, DagmaTorchLinearWGNewV2

NEG_INF = -1e30
EPS = 1e-30


def apply_paper_style() -> None:
    """Readable standalone/PDF appendix defaults.

    The previous compact version made the panels too small and the legend too
    large relative to the axes.  This profile keeps a full-width appendix look:
    medium-sized panels, readable tick labels, and an external legend close to
    the panels.
    """
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 13.0,
        "axes.titlesize": 15.0,
        "axes.labelsize": 14.0,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 12.5,
        "lines.linewidth": 2.2,
        "lines.markersize": 6.2,
        "axes.linewidth": 0.9,
    })


apply_paper_style()


METHODS = [
    {"key": "dagma", "label": "DAGMA barrier", "color": "C0", "marker": "o", "ls": "-"},
    {"key": "notears", "label": "NOTEARS", "color": "C3", "marker": "D", "ls": ":"},
    {"key": "wg_old_cycle", "label": "Legacy WG + unnormalized closure", "color": "C6", "marker": "X", "ls": "-."},
    {"key": "wg_smnc", "label": "bounded WG + SMNC", "color": "C2", "marker": "^", "ls": "-."},
]
METHOD_INDEX = {m["key"]: m for m in METHODS}
PLOT_ORDER = [m["key"] for m in METHODS]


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


def cycle_support(L: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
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


def dagma_value_and_grad_original(A: torch.Tensor, s: float) -> Tuple[float, torch.Tensor]:
    """DAGMA log-det barrier value and gradient on A.

    This uses the same h_s(A) formula as the DAGMA linear solver, but keeps this
    standalone C1 probe independent of the training class.
    """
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


# Legacy dagma_wg_linear closure intentionally removed here.
# The two closure-side heads below both come from differentiable_order_wg_newv2_debug:
#   - cycle_head="smnc_final" with a selectable smnc_matmul_backend
#   - cycle_head="unnorm"     with a selectable smnc_matmul_backend


def build_smnc_solver(
    L: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    smnc_gamma: float,
    smnc_tau: float,
    smnc_scale_tau: float,
    cycle_head: str,
    smnc_matmul_backend: str,
    smnc_logit_clip: float,
) -> Tuple[DagmaTorchLinearWGNewV2, DagmaWGNewV2Config]:
    solver = DagmaTorchLinearWGNewV2(L, work_device=device, dtype=dtype, verbose=False)
    cfg = DagmaWGNewV2Config(
        mu_rel=0.0,
        mu_cycle=1.0,
        barrier_on="A",
        head_dtype="float64" if dtype == torch.float64 else "float32",
        smnc_gamma=float(smnc_gamma),
        smnc_tau=float(smnc_tau),
        smnc_scale_tau=float(smnc_scale_tau),
        smnc_matmul_backend=str(smnc_matmul_backend),
        smnc_logit_clip=float(smnc_logit_clip),
        cycle_head=str(cycle_head),
        cycle_scales="all",
        verbose=False,
    )
    return solver, cfg


def smnc_cycle_loss_from_G(solver: DagmaTorchLinearWGNewV2, cfg: DagmaWGNewV2Config, G: torch.Tensor) -> torch.Tensor:
    """Cycle loss routed through debug newv2's selected closure head.

    This deliberately avoids hand-building S_all, because that would bypass
    cfg.cycle_head.  cfg.smnc_matmul_backend controls the soft max-plus product:
      - "exact" is faithful logsumexp over k (slow, best for debugging);
      - "stable_gemm" is fast shifted-GEMM (can underflow on very long weak paths).
    cycle_head selects the readout:
      - "smnc_final" uses the normalized final dyadic scale;
      - "unnorm" uses the raw final dyadic closure logit.
    """
    logG = torch.where(G > 0, torch.log(G.clamp_min(EPS)), torch.full_like(G, NEG_INF))
    logG = logG.masked_fill(solver.eye_bool.to(device=G.device), NEG_INF)
    raw_scale_scores = solver._smnc_scale_scores_from_logG(logG, cfg, normalize=False)
    scale_scores = solver._normalize_raw_scale_scores(raw_scale_scores, cfg)
    S_cycle = solver._cycle_logit_from_scores(logG, scale_scores, cfg, raw_scale_scores=raw_scale_scores)
    cyc = solver._cycle_loss_from_logit(S_cycle, cfg)
    return cyc


def _cyclic_soft_union(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    tau_ = float(max(tau, 1e-6))
    return tau_ * torch.logaddexp(a / tau_, b / tau_)


def _cyclic_soft_maxplus_square(u: torch.Tensor, tau: float) -> torch.Tensor:
    """Exact soft max-plus square for a circulant one-cycle relation.

    For C1a's direct cycle probes, G = rho * B is circulant with one active
    offset.  The full d x d closure can therefore be represented by one length-d
    vector over offsets.  This computes the exact per-output logsumexp shift in
    log-space and avoids the shifted-GEMM underflow cliff on long weak cycles.
    """
    tau_ = float(max(tau, 1e-6))
    L = int(u.numel())
    idx = torch.arange(L, device=u.device)
    second = (idx[:, None] - idx[None, :]) % L
    u_a = u[None, :]
    u_b = u[second]
    invalid = float(NEG_INF) / 2.0
    valid = (u_a > invalid) & (u_b > invalid)
    scores = torch.where(valid, u_a + u_b, torch.full((L, L), -torch.inf, device=u.device, dtype=u.dtype))
    out = tau_ * torch.logsumexp(scores / tau_, dim=1)
    return torch.where(torch.isfinite(out), out, torch.full_like(out, NEG_INF))


def _cyclic_raw_scale_scores_from_logrho(
    L: int,
    log_rho: torch.Tensor,
    *,
    smnc_tau: float,
) -> List[torch.Tensor]:
    if int(L) < 2:
        raise ValueError("C1a cyclic_exact direct evaluator expects L >= 2")
    idx = torch.arange(int(L), device=log_rho.device)
    u = torch.where(
        idx == 1,
        log_rho.expand(int(L)),
        torch.full((int(L),), float(NEG_INF), device=log_rho.device, dtype=log_rho.dtype),
    )
    scores: List[torch.Tensor] = [u]
    rounds = int(math.ceil(math.log2(int(L)))) if int(L) > 1 else 0
    for _ in range(rounds):
        uu = _cyclic_soft_maxplus_square(u, tau=float(smnc_tau))
        u = _cyclic_soft_union(u, uu, tau=float(smnc_tau))
        scores.append(u)
    return scores


def direct_cyclic_final_value_and_stats(
    L: int,
    rho: float,
    *,
    cycle_head: str,
    smnc_gamma: float,
    smnc_tau: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[float, Dict[str, float]]:
    """Fast exact direct-cycle evaluator for C1a direct closure heads.

    This is only for the direct X = rho * B C1a probe.  It computes the same
    dyadic recurrence as the debug head, but in the circulant offset domain
    instead of using matrix GEMM.  That removes the artificial vertical drop
    from stable_gemm underflow while keeping the final-scale head semantics.
    """
    rho_safe = min(max(float(rho), 1e-300), 1.0 - 1e-12)
    with torch.enable_grad():
        log_rho = torch.tensor(math.log(rho_safe), device=device, dtype=dtype, requires_grad=True)
        raw_scores = _cyclic_raw_scale_scores_from_logrho(int(L), log_rho, smnc_tau=float(smnc_tau))
        raw_final_diag = raw_scores[-1][0]
        head = str(cycle_head).strip().lower()
        if head in {"smnc_final", "final"}:
            t_final = len(raw_scores) - 1
            logit = raw_final_diag / float(2.0 ** (float(smnc_gamma) * t_final))
        elif head in {"unnorm", "unnorm_final", "dyadic_unnorm", "final_unnorm"}:
            logit = raw_final_diag
        else:
            raise ValueError(f"Unsupported direct cyclic final head: {cycle_head!r}")
        loss = torch.logaddexp(torch.zeros_like(logit), logit)
        (grad_logrho,) = torch.autograd.grad(loss, [log_rho], create_graph=False, retain_graph=False)

    q_total = abs(float(grad_logrho.detach().item()) / rho_safe)
    s_per_edge = q_total / float(L)
    stats = {
        "s_per_edge": float(s_per_edge),
        "q_total": float(q_total),
        "max_abs": float(s_per_edge),
        "min_abs": float(s_per_edge),
        "rel_symmetry_gap": 0.0,
    }
    return float(loss.detach().item()), stats



def summarize_cycle_signal(signal: torch.Tensor, B: torch.Tensor) -> Dict[str, float]:
    vals = signal[B.bool()]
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


def build_newv2_backbone_state(
    L: int,
    rho: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    tau_g: float,
    w_bound: float,
    off_g: float,
    z_diag: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    eye = torch.eye(L, device=device, dtype=dtype)
    mask = torch.ones((L, L), device=device, dtype=dtype) - eye
    B = cycle_support(L, device=device, dtype=dtype)

    # Use W_f=1 on active edges and W_f=0 off-cycle so A matches rho*B exactly on support.
    wf_on = 1.0
    if abs(wf_on) >= float(w_bound):
        raise ValueError("Need |W_f| < w_bound to invert tanh.")
    m_on = math.atanh(wf_on / float(w_bound))

    M = torch.zeros((L, L), device=device, dtype=dtype)
    M = M + B * float(m_on)

    off_g = min(max(float(off_g), 1e-12), 1.0 - 1e-12)
    rho = min(max(float(rho), 1e-12), 1.0 - 1e-12)
    z_off = float(tau_g) * (math.log(off_g) - math.log(1.0 - off_g))
    z_on = float(tau_g) * (math.log(rho) - math.log(1.0 - rho))
    Z = torch.full((L, L), z_off, device=device, dtype=dtype)
    Z = torch.where(B > 0, torch.full_like(Z, z_on), Z)
    Z.fill_diagonal_(float(z_diag))
    return M, Z, B, mask, eye, torch.tensor(wf_on, device=device, dtype=dtype)


def build_newv2_wga(M: torch.Tensor, Z: torch.Tensor, *, mask: torch.Tensor, w_bound: float, tau_g: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tanh_M = torch.tanh(M)
    Wf = float(w_bound) * tanh_M * mask
    dWf_dM = float(w_bound) * (1.0 - tanh_M * tanh_M) * mask
    G = torch.sigmoid(Z / float(tau_g)) * mask
    dG_dZ = (G * (1.0 - G) / float(tau_g)) * mask
    A = Wf * G
    return A, Wf, G, dWf_dM, dG_dZ


def induced_a_signal_newv2(
    L: int,
    rho: float,
    *,
    barrier_s: float,
    mu_cycle: float,
    smnc_gamma: float,
    smnc_tau: float,
    smnc_scale_tau: float,
    old_or_tau: float,
    smnc_matmul_backend: str,
    smnc_logit_clip: float,
    tau_g: float,
    w_bound: float,
    off_g: float,
    z_diag: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Dict[str, float]]:
    M0, Z0, B, mask, eye, _ = build_newv2_backbone_state(
        L, rho, device=device, dtype=dtype, tau_g=tau_g, w_bound=w_bound, off_g=off_g, z_diag=z_diag
    )

    unnorm_solver, unnorm_cfg = build_smnc_solver(
        L, device=device, dtype=dtype, smnc_gamma=smnc_gamma, smnc_tau=smnc_tau,
        smnc_scale_tau=smnc_scale_tau, cycle_head="unnorm", smnc_matmul_backend=smnc_matmul_backend,
        smnc_logit_clip=smnc_logit_clip,
    )
    smnc_final_solver, smnc_final_cfg = build_smnc_solver(
        L, device=device, dtype=dtype, smnc_gamma=smnc_gamma, smnc_tau=smnc_tau,
        smnc_scale_tau=smnc_scale_tau, cycle_head="smnc_final", smnc_matmul_backend=smnc_matmul_backend,
        smnc_logit_clip=smnc_logit_clip,
    )

    with torch.enable_grad():
        M = M0.detach().clone().requires_grad_(True)
        Z = Z0.detach().clone().requires_grad_(True)
        A, Wf, G, dWf_dM, dG_dZ = build_newv2_wga(M, Z, mask=mask, w_bound=w_bound, tau_g=tau_g)

        barrier = h_logdet_torch(A, s=float(barrier_s))
        gM_bar, gZ_bar = torch.autograd.grad(barrier, [M, Z], retain_graph=True, create_graph=False)

        unnorm_loss = smnc_cycle_loss_from_G(unnorm_solver, unnorm_cfg, G)
        (gZ_unnorm_only,) = torch.autograd.grad(unnorm_loss, [Z], retain_graph=True, create_graph=False)

        smnc_final_loss = smnc_cycle_loss_from_G(smnc_final_solver, smnc_final_cfg, G)
        (gZ_smnc_final_only,) = torch.autograd.grad(smnc_final_loss, [Z], retain_graph=False, create_graph=False)

    deltaA_backbone = -(G.detach() * dWf_dM.detach() * gM_bar.detach() + Wf.detach() * dG_dZ.detach() * gZ_bar.detach()) * mask
    deltaA_unnorm = -(G.detach() * dWf_dM.detach() * gM_bar.detach() + Wf.detach() * dG_dZ.detach() * (gZ_bar.detach() + float(mu_cycle) * gZ_unnorm_only.detach())) * mask
    deltaA_smnc_final = -(G.detach() * dWf_dM.detach() * gM_bar.detach() + Wf.detach() * dG_dZ.detach() * (gZ_bar.detach() + float(mu_cycle) * gZ_smnc_final_only.detach())) * mask

    return {
        "wg_backbone": summarize_cycle_signal(deltaA_backbone, B),
        "wg_old_cycle": summarize_cycle_signal(deltaA_unnorm, B),
        "wg_smnc": summarize_cycle_signal(deltaA_smnc_final, B),
    }


def compute_single_setting(
    L: int,
    rho: float,
    *,
    barrier_s: float,
    mu_cycle: float,
    smnc_gamma: float,
    smnc_tau: float,
    smnc_scale_tau: float,
    old_or_tau: float,
    smnc_matmul_backend: str,
    smnc_logit_clip: float,
    direct_cycle_eval: str,
    tau_g: float,
    w_bound: float,
    off_g: float,
    z_diag: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, float]:
    B = cycle_support(L, device=device, dtype=dtype)
    X = float(rho) * B

    # Direct-structure methods on X.
    dagma_h, dagma_grad = dagma_value_and_grad_original(X, s=float(barrier_s))
    dagma_stats = summarize_cycle_signal(dagma_grad, B)

    notears_h, notears_grad = notears_value_and_grad(X)
    notears_stats = summarize_cycle_signal(notears_grad, B)

    if str(direct_cycle_eval).strip().lower() == "cyclic_exact":
        old_cyc_value_float, old_stats = direct_cyclic_final_value_and_stats(
            L,
            rho,
            cycle_head="unnorm",
            smnc_gamma=smnc_gamma,
            smnc_tau=smnc_tau,
            device=device,
            dtype=dtype,
        )
        smnc_value_float, smnc_stats = direct_cyclic_final_value_and_stats(
            L,
            rho,
            cycle_head="smnc_final",
            smnc_gamma=smnc_gamma,
            smnc_tau=smnc_tau,
            device=device,
            dtype=dtype,
        )
    else:
        unnorm_solver, unnorm_cfg = build_smnc_solver(
            L, device=device, dtype=dtype, smnc_gamma=smnc_gamma, smnc_tau=smnc_tau,
            smnc_scale_tau=smnc_scale_tau, cycle_head="unnorm", smnc_matmul_backend=smnc_matmul_backend,
            smnc_logit_clip=smnc_logit_clip,
        )
        G_unnorm = X.clone().detach().requires_grad_(True)
        old_cyc_val = smnc_cycle_loss_from_G(unnorm_solver, unnorm_cfg, G_unnorm)
        (unnorm_gradG,) = torch.autograd.grad(old_cyc_val, [G_unnorm], create_graph=False, retain_graph=False)
        old_stats = summarize_cycle_signal(unnorm_gradG.detach(), B)
        old_cyc_value_float = float(old_cyc_val.detach().item())

        smnc_final_solver, smnc_final_cfg = build_smnc_solver(
            L, device=device, dtype=dtype, smnc_gamma=smnc_gamma, smnc_tau=smnc_tau,
            smnc_scale_tau=smnc_scale_tau, cycle_head="smnc_final", smnc_matmul_backend=smnc_matmul_backend,
            smnc_logit_clip=smnc_logit_clip,
        )
        G_smnc_final = X.clone().detach().requires_grad_(True)
        smnc_val = smnc_cycle_loss_from_G(smnc_final_solver, smnc_final_cfg, G_smnc_final)
        (smnc_final_gradG,) = torch.autograd.grad(smnc_val, [G_smnc_final], create_graph=False, retain_graph=False)
        smnc_stats = summarize_cycle_signal(smnc_final_gradG.detach(), B)
        smnc_value_float = float(smnc_val.detach().item())

    induced_stats = induced_a_signal_newv2(
        L,
        rho,
        barrier_s=barrier_s,
        mu_cycle=mu_cycle,
        smnc_gamma=smnc_gamma,
        smnc_tau=smnc_tau,
        smnc_scale_tau=smnc_scale_tau,
        old_or_tau=old_or_tau,
        smnc_matmul_backend=smnc_matmul_backend,
        smnc_logit_clip=smnc_logit_clip,
        tau_g=tau_g,
        w_bound=w_bound,
        off_g=off_g,
        z_diag=z_diag,
        device=device,
        dtype=dtype,
    )

    row: Dict[str, float] = {
        "L": float(L),
        "rho": float(rho),
        "barrier_s": float(barrier_s),
        "mu_cycle": float(mu_cycle),
        "smnc_matmul_backend": str(smnc_matmul_backend),
        "smnc_logit_clip": float(smnc_logit_clip),
        "direct_cycle_eval": str(direct_cycle_eval),
        "dagma_value": float(dagma_h),
        "notears_value": float(notears_h),
        "old_cycle_value": float(old_cyc_value_float),
        "smnc_cycle_value": float(smnc_value_float),
    }
    stat_map = {
        "dagma": dagma_stats,
        "notears": notears_stats,
        "old_cycle": old_stats,
        "smnc_cycle": smnc_stats,
        **induced_stats,
    }
    for prefix, stats in stat_map.items():
        for k, v in stats.items():
            row[f"{prefix}_{k}"] = float(v)
        row[f"{prefix}_Ls"] = float(float(L) * stats["s_per_edge"])
        row[f"{prefix}_q_over_L"] = float(stats["q_total"] / float(L))
    return row


def fit_loglog_slope(xs: Sequence[float], ys: Sequence[float], eps: float = 1e-300) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if int(mask.sum()) < 2:
        return float("nan")
    coeff = np.polyfit(np.log(x[mask]), np.log(np.maximum(y[mask], eps)), deg=1)
    return float(coeff[0])


def build_rows(
    lengths: Sequence[int],
    rhos: Sequence[float],
    *,
    barrier_s: float,
    mu_cycle: float,
    smnc_gamma: float,
    smnc_tau: float,
    smnc_scale_tau: float,
    old_or_tau: float,
    smnc_matmul_backend: str,
    smnc_logit_clip: float,
    direct_cycle_eval: str,
    tau_g: float,
    w_bound: float,
    off_g: float,
    z_diag: float,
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
                    mu_cycle=float(mu_cycle),
                    smnc_gamma=float(smnc_gamma),
                    smnc_tau=float(smnc_tau),
                    smnc_scale_tau=float(smnc_scale_tau),
                    old_or_tau=float(old_or_tau),
                    smnc_matmul_backend=smnc_matmul_backend,
                    smnc_logit_clip=float(smnc_logit_clip),
                    direct_cycle_eval=str(direct_cycle_eval),
                    tau_g=float(tau_g),
                    w_bound=float(w_bound),
                    off_g=float(off_g),
                    z_diag=float(z_diag),
                    device=device,
                    dtype=dtype,
                )
            )
    return rows


def build_slope_rows(rows: Sequence[Dict[str, float]], rhos: Sequence[float]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    methods = PLOT_ORDER
    for rho in rhos:
        subset = [r for r in rows if abs(float(r["rho"]) - float(rho)) <= 1e-12]
        subset = sorted(subset, key=lambda r: int(r["L"]))
        xs = [float(r["L"]) for r in subset]
        for method in methods:
            ys_s = [float(r[f"{method}_s_per_edge"]) for r in subset]
            ys_q = [float(r[f"{method}_q_total"]) for r in subset]
            out.append({
                "rho": float(rho),
                "method": method,
                "loglog_slope_s_per_edge": fit_loglog_slope(xs, ys_s),
                "loglog_slope_q_total": fit_loglog_slope(xs, ys_q),
            })
    return out


def save_csv_rows(rows: Sequence[Dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("rows is empty")
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def x_multipliers(n: int, log2_span: float = 0.10) -> np.ndarray:
    if n == 1:
        return np.array([1.0], dtype=float)
    return np.power(2.0, np.linspace(-log2_span, log2_span, n))


def _set_log_xaxis_with_all_ticks(ax, xs: np.ndarray) -> None:
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return
    ticks = np.unique(xs)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(v)) if abs(v - round(v)) < 1e-9 else f"{v:g}" for v in ticks], rotation=15, ha="right")
    ax.minorticks_off()
    ax.tick_params(axis="x", labelsize=12.5, pad=4.5)


def _subplot_layout(num_panels: int) -> Tuple[int, int, Tuple[float, float]]:
    """Full-width appendix layout with enough room for dense log ticks."""
    if num_panels <= 0:
        return 1, 1, (6.0, 5.4)
    if num_panels <= 3:
        return 1, int(num_panels), (6.8 * int(num_panels), 5.55)
    if num_panels == 4:
        return 2, 2, (11.8, 8.8)
    ncols = min(3, int(num_panels))
    nrows = int(math.ceil(num_panels / ncols))
    return nrows, ncols, (5.85 * ncols, 4.55 * nrows + 0.9)


def plot_metric_grid(
    rows: Sequence[Dict[str, float]],
    slope_rows: Sequence[Dict[str, float]],
    *,
    rhos: Sequence[float],
    metric_key: str,
    y_label: str,
    title: str,
    fig_path: Path,
    logy: bool = True,
    legend_y: float = 0.925,
    legend_fontsize: float = 12.8,
) -> None:
    nrows, ncols, figsize = _subplot_layout(len(rhos))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=False, squeeze=False)
    axes_flat = list(axes.ravel())
    x_mults = x_multipliers(len(PLOT_ORDER), log2_span=0.10)

    for ax, rho in zip(axes_flat, rhos):
        subset = [r for r in rows if abs(float(r["rho"]) - float(rho)) <= 1e-12]
        subset = sorted(subset, key=lambda r: float(r["L"]))
        xs = np.array([float(r["L"]) for r in subset], dtype=float)

        slope_map = {s["method"]: s for s in slope_rows if abs(float(s["rho"]) - float(rho)) <= 1e-12}

        for idx, method in enumerate(PLOT_ORDER):
            meta = METHOD_INDEX[method]
            ys = np.array([float(r[f"{method}_{metric_key}"]) for r in subset], dtype=float)
            xj = xs * float(x_mults[idx])
            ax.plot(
                xj,
                ys,
                label=meta["label"],
                color=meta["color"],
                linestyle=meta["ls"],
                marker=meta["marker"],
                linewidth=2.15,
                markersize=6.1,
                markerfacecolor=("white" if meta["marker"] in {"s", "D", "^", "v", "X", "P"} else meta["color"]),
                markeredgewidth=0.95,
            )

        if logy:
            ax.set_yscale("log")
        _set_log_xaxis_with_all_ticks(ax, xs)
        ax.set_title(rf"$\rho$ = {rho:g}", fontsize=15.0, pad=3)
        ax.set_xlabel(r"cycle length $L$", fontsize=13.0, labelpad=1.5)
        ax.set_ylabel(y_label, fontsize=13.0, labelpad=2.0)
        ax.tick_params(axis="y", labelsize=10.5, pad=1.5)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.grid(True, which="minor", linestyle=":", alpha=0.18)

        lines: List[str] = []
        slope_field = "loglog_slope_q_total" if metric_key == "q_total" else "loglog_slope_s_per_edge"
        for method in PLOT_ORDER:
            short = METHOD_INDEX[method]["label"]
            val = slope_map[method][slope_field]
            lines.append(f"{short} slope={val:.2f}")
        ax.text(
            0.02,
            0.04,
            "\n".join(lines),
            transform=ax.transAxes,
            fontsize=5.8,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.80),
        )

    for ax in axes_flat[len(rhos):]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=16.0, y=0.985)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, legend_y),
        fontsize=legend_fontsize,
        columnspacing=1.15,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=[0.01, 0.045, 0.995, 0.82])
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:

    parser = argparse.ArgumentParser(description="C1a: long-cycle decay probe using newv2_debug {stable_gemm, exact} + {smnc_final, unnorm} closure heads.")
    parser.add_argument("--lengths", type=str, default="3,4,5,6,8,12,16,24,32")
    parser.add_argument("--rhos", type=str, default="0.4,0.6,0.8")
    parser.add_argument("--barrier-s", type=float, default=1.001)
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--old-or-tau", type=float, default=0.1, help="kept for CLI/backward compatibility; unused by the newv2 closure heads")
    parser.add_argument("--smnc-matmul-backend", type=str, default="stable_gemm", choices=["exact", "stable_gemm", "legacy_clamp"], help="exact avoids shifted-GEMM long-path underflow; stable_gemm is faster but approximate for very weak long paths")
    parser.add_argument("--smnc-logit-clip", type=float, default=0.0, help="SMNC head logit clipping. Use 0.0 to disable; debug default 50 can create artificial cliffs for unnormalized long cycles.")
    parser.add_argument("--direct-cycle-eval", type=str, default="cyclic_exact", choices=["cyclic_exact", "newv2_debug"], help="For direct C1a cycle heads, use exact circulant log-space recurrence by default to avoid stable_gemm underflow cliffs. Use newv2_debug to route direct curves through the selected debug backend.")
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--w-bound", type=float, default=5.0)
    parser.add_argument("--off-g", type=float, default=1e-6)
    parser.add_argument("--z-diag", type=float, default=-20.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    parser.add_argument("--out-dir", type=str, default="c1a_exp")
    parser.add_argument("--legend-y", type=float, default=0.925)
    parser.add_argument("--legend-fontsize", type=float, default=12.8)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    lengths = parse_int_list(args.lengths)
    rhos = parse_float_list(args.rhos)
    if str(args.smnc_matmul_backend) == "exact" and max(lengths) > 32:
        print("[warning] exact backend is O(d^3) and can be very slow/memory-heavy for L > 32.", file=sys.stderr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = build_rows(
        lengths,
        rhos,
        barrier_s=float(args.barrier_s),
        mu_cycle=float(args.mu_cycle),
        smnc_gamma=float(args.smnc_gamma),
        smnc_tau=float(args.smnc_tau),
        smnc_scale_tau=float(args.smnc_scale_tau),
        old_or_tau=float(args.old_or_tau),
        smnc_matmul_backend=str(args.smnc_matmul_backend),
        smnc_logit_clip=float(args.smnc_logit_clip),
        direct_cycle_eval=str(args.direct_cycle_eval),
        tau_g=float(args.tau_g),
        w_bound=float(args.w_bound),
        off_g=float(args.off_g),
        z_diag=float(args.z_diag),
        device=device,
        dtype=dtype,
    )
    slope_rows = build_slope_rows(rows, rhos)

    save_csv_rows(rows, out_dir / "c1a_long_cycle_prob.csv")
    save_csv_rows(slope_rows, out_dir / "c1a_long_cycle_prob_slopes.csv")

    plot_metric_grid(
        rows,
        slope_rows,
        rhos=rhos,
        metric_key="s_per_edge",
        y_label=r"per-edge sensitivity $s(L)$",
        title="C1a per-edge sensitivity on a symmetric long cycle",
        fig_path=out_dir / "c1a_long_cycle_prob_per_edge.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    plot_metric_grid(
        rows,
        slope_rows,
        rhos=rhos,
        metric_key="rel_symmetry_gap",
        y_label="relative symmetry gap",
        title="C1a symmetry check on the cycle edges",
        fig_path=out_dir / "c1a_long_cycle_prob_symmetry.pdf",
        logy=False,
    )
    plot_metric_grid(
        rows,
        slope_rows,
        rhos=rhos,
        metric_key="q_total",
        y_label=r"total sensitivity $q(L)$",
        title="C1a total sensitivity on a symmetric long cycle",
        fig_path=out_dir / "c1a_long_cycle_prob_total.pdf",
        logy=True,
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )

    print("=" * 88)
    print("Done.")
    print(f"lengths : {lengths}")
    print(f"rhos    : {rhos}")
    print(f"backend : {args.smnc_matmul_backend}")
    print(f"clip    : {args.smnc_logit_clip}")
    print(f"direct  : {args.direct_cycle_eval}")
    print(f"out_dir : {out_dir.resolve()}")
    print("=" * 88)


if __name__ == "__main__":
    main()
