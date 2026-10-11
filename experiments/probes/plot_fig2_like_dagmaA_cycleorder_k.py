#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_fig2_like_dagmaA_cycleorder.py

Toy structural probes inspired by DAGMA Figure 2, tailored to the WG model.

Main upgrades relative to the previous script
--------------------------------------------
1) Heatmaps are now rendered in a 2x2 layout, which is much easier to place in LaTeX.
2) The no-order curve can include the NOTEARS h_expm baseline:
      value: h_expm(A) = tr(exp(A o A)) - d
      grad : ||grad_A h_expm(A)||_inf
3) Shorter figure titles are used by default to make paper insertion easier.
4) The output file name is renamed to
      plot_fig2_like_dagmaA_cycleorder.py
5) All figures are now exported in BOTH PNG and PDF formats.

What this script does
---------------------
A) Build hand-constructed directed cycle graphs of length k, without using real data.
B) Compare:
      DAGMA   : h_s(A)
      NOTEARS : h_expm(A)               [optional, mostly for the no-order curve]
      Ours    : h_s(A) + mu_cycle L_cyc(G) + mu_order L_ord(G)
   on the same effective adjacency A = W o G.
C) Measure the A-space decycling signal:
      DAGMA   : raw grad_A h_s(A)
      NOTEARS : raw grad_A h_expm(A)
      Ours    : first-order total DeltaA = DeltaA_from_W + DeltaA_from_Z
   where
      DeltaA_from_W = DeltaW o G
      DeltaA_from_Z = W o DeltaG \approx W o J o DeltaZ
D) Produce two diagnostic families:
   - no_order_symmetric: symmetric cycle toy
   - order_backedge    : same cycle toy, with natural-order supervision 1<2<...<k,
                         so the back-edge k->1 should receive a more concentrated push.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT_ROOT = Path("/scratch/sfeng51/uncertainty_proj").resolve()


# -----------------------------------------------------------------------------
# import helpers
# -----------------------------------------------------------------------------

def _dynamic_import_from_file(py_file: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(py_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot build import spec from: {py_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def import_wg_classes(project_root: Path, wg_file: Optional[Path] = None):
    tried: List[str] = []

    if wg_file is not None:
        p = wg_file.expanduser().resolve()
        tried.append(str(p))
        if p.exists():
            mod = _dynamic_import_from_file(p, "_wg_local_mod")
            return mod.DagmaWGConfig, mod.DagmaTorchLinearWGFaithfulFast

    project_root = project_root.expanduser().resolve()
    candidates = [
        project_root / "differentiable_framework" / "differentiable_linear.py",
        project_root / "differentiable_framework" / "dagma_wg_linear.py",
        # Fall back to this repo's own current location so the script runs
        # out of the box from a fresh clone, without requiring --wg-file or
        # access to the original /scratch/sfeng51 development path.
        REPO_ROOT / "baselines" / "classical_linear" / "dagma_wg_linear.py",
    ]
    for p in candidates:
        tried.append(str(p))
        if p.exists():
            mod = _dynamic_import_from_file(p, f"_wg_mod_{p.stem}")
            return mod.DagmaWGConfig, mod.DagmaTorchLinearWGFaithfulFast

    wg_dir = project_root / "differentiable_framework"
    tried.append(f"sys.path import from {wg_dir}")
    if wg_dir.exists() and str(wg_dir) not in sys.path:
        sys.path.insert(0, str(wg_dir))

    try:
        from differentiable_linear import DagmaWGConfig, DagmaTorchLinearWGFaithfulFast  # type: ignore
        return DagmaWGConfig, DagmaTorchLinearWGFaithfulFast
    except Exception:
        pass

    try:
        from dagma_wg_linear import DagmaWGConfig, DagmaTorchLinearWGFaithfulFast  # type: ignore
        return DagmaWGConfig, DagmaTorchLinearWGFaithfulFast
    except Exception:
        pass

    raise ImportError("Cannot import WG classes. Tried:\n  - " + "\n  - ".join(tried))


# -----------------------------------------------------------------------------
# save helpers
# -----------------------------------------------------------------------------

def save_figure_both(fig, fig_path: Path, dpi: int = 170, bbox_inches: Optional[str] = None) -> Tuple[Path, Path]:
    """
    Save a matplotlib figure to both PNG and PDF.

    If fig_path already has a suffix (e.g. .png), that path is used as the PNG path
    and the PDF path is derived by replacing the suffix with .pdf.
    If fig_path has no suffix, .png and .pdf are appended.
    """
    fig_path = Path(fig_path)
    if fig_path.suffix == "":
        png_path = fig_path.with_suffix(".png")
    else:
        png_path = fig_path
    pdf_path = png_path.with_suffix(".pdf")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {}
    if bbox_inches is not None:
        save_kwargs["bbox_inches"] = bbox_inches

    fig.savefig(png_path, dpi=dpi, **save_kwargs)
    fig.savefig(pdf_path, **save_kwargs)
    return png_path, pdf_path


# -----------------------------------------------------------------------------
# regularizers on A
# -----------------------------------------------------------------------------

def hldet_value(A: torch.Tensor, s: float) -> torch.Tensor:
    d = A.shape[0]
    I = torch.eye(d, device=A.device, dtype=A.dtype)
    M = float(s) * I - (A * A)
    sign, logabsdet = torch.linalg.slogdet(M)
    if torch.any(sign <= 0):
        raise RuntimeError(f"logdet domain violated for s={s}")
    return -logabsdet + float(d) * math.log(float(s))


def grad_hldet(A: torch.Tensor, s: float) -> torch.Tensor:
    d = A.shape[0]
    I = torch.eye(d, device=A.device, dtype=A.dtype)
    M = float(s) * I - (A * A)
    invM = torch.linalg.inv(M)
    return 2.0 * invM.T * A


def hexpm_value(A: torch.Tensor) -> torch.Tensor:
    d = A.shape[0]
    M = torch.matrix_exp(A * A)
    return torch.trace(M) - float(d)


def grad_hexpm(A: torch.Tensor) -> torch.Tensor:
    E = torch.matrix_exp(A * A)
    return 2.0 * E.T * A


# -----------------------------------------------------------------------------
# toy builders
# -----------------------------------------------------------------------------

def safe_logit(p: float, eps: float = 1e-12) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p) - math.log(1.0 - p)


def cycle_edges(k: int) -> List[Tuple[int, int]]:
    return [(i, (i + 1) % k) for i in range(k)]


def cycle_edge_labels(k: int) -> List[str]:
    return [f"{i+1}->{(i + 1) % k + 1}" for i in range(k)]


def parse_float_profile(spec: str, expected_len: int, name: str) -> Optional[List[float]]:
    spec = str(spec).strip()
    if spec == "":
        return None
    toks = [x.strip() for x in spec.replace(";", ",").split(",") if x.strip() != ""]
    vals = [float(x) for x in toks]
    if len(vals) != int(expected_len):
        raise ValueError(f"{name} must have length {expected_len}, got {len(vals)} from: {spec}")
    return vals


def build_cycle_WZ(
    k: int,
    *,
    w_edge: float,
    g_edge: float,
    tau_g: float,
    z_offdiag: float,
    z_diag: float,
    sign_pattern: str,
    device: torch.device,
    dtype: torch.dtype,
    w_profile: Optional[Sequence[float]] = None,
    g_profile: Optional[Sequence[float]] = None,
    a_profile: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build a directed k-cycle in WG form.

    Optional per-edge profiles apply to the cycle edges in the order
        1->2, 2->3, ..., k->1.

    The precedence is:
      1) if a_profile is provided, treat it as the desired effective |A|-profile.
         - if g_profile is also provided, solve W_i from A_i / G_i.
         - elif w_profile is provided, solve G_i from A_i / W_i.
         - else use the uniform g_edge and solve W_i from A_i / g_edge.
      2) otherwise, use w_profile / g_profile if provided; fall back to uniform
         w_edge / g_edge.
    """
    W = torch.zeros((k, k), device=device, dtype=dtype)
    Z = torch.full((k, k), float(z_offdiag), device=device, dtype=dtype)
    Z.fill_diagonal_(float(z_diag))
    mask = torch.ones((k, k), device=device, dtype=dtype) - torch.eye(k, device=device, dtype=dtype)

    def edge_sign(i: int) -> float:
        sign = 1.0
        if sign_pattern == "-":
            sign = -1.0
        elif sign_pattern == "alt":
            sign = 1.0 if (i % 2 == 0) else -1.0
        return sign

    for i in range(k):
        j = (i + 1) % k
        sign = edge_sign(i)

        if a_profile is not None:
            a_mag = abs(float(a_profile[i]))
            if g_profile is not None:
                g_i = float(g_profile[i])
                if not (0.0 < g_i < 1.0):
                    raise ValueError(f"g_profile[{i}] must be in (0,1), got {g_i}")
                w_i_mag = a_mag / max(g_i, 1e-12)
            elif w_profile is not None:
                w_i_mag = abs(float(w_profile[i]))
                if w_i_mag <= 0.0:
                    raise ValueError(f"w_profile[{i}] must be > 0, got {w_i_mag}")
                g_i = a_mag / w_i_mag
                if not (0.0 < g_i < 1.0):
                    raise ValueError(
                        f"Derived g_profile[{i}] = A/W = {g_i} not in (0,1). "
                        f"Check a_profile and w_profile."
                    )
            else:
                g_i = float(g_edge)
                if not (0.0 < g_i < 1.0):
                    raise ValueError(f"g_edge must be in (0,1), got {g_i}")
                w_i_mag = a_mag / max(g_i, 1e-12)
        else:
            w_i_mag = abs(float(w_profile[i])) if w_profile is not None else abs(float(w_edge))
            g_i = float(g_profile[i]) if g_profile is not None else float(g_edge)
            if not (0.0 < g_i < 1.0):
                raise ValueError(f"g value on edge {i} must be in (0,1), got {g_i}")
            if w_i_mag <= 0.0:
                raise ValueError(f"w value on edge {i} must be > 0, got {w_i_mag}")

        z_on = float(tau_g) * safe_logit(g_i)
        W[i, j] = sign * w_i_mag
        Z[i, j] = z_on

    G = torch.sigmoid(Z / float(tau_g)) * mask
    A = (W * G) * mask
    return W, Z, G, A, mask


def build_total_order_targets(k: int, *, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Natural order 1<2<...<k.
    Supervise transitive reachability:
      O[i,j] = 1 if i<j else 0, for all off-diagonal pairs.
    This makes k->1 the unique direct back-edge on the cycle.
    """
    O = torch.zeros((k, k), device=device, dtype=dtype)
    M = torch.ones((k, k), device=device, dtype=dtype) - torch.eye(k, device=device, dtype=dtype)
    for i in range(k):
        for j in range(k):
            if i < j:
                O[i, j] = 1.0
    return O, M


# -----------------------------------------------------------------------------
# WG config + reachability losses
# -----------------------------------------------------------------------------

def build_cfg(
    DagmaWGConfig,
    *,
    mu_cycle: float,
    mu_order: float,
    tau_g: float,
    tc_backend: str,
    order_or_tau: float,
    order_dtype: str,
):
    return DagmaWGConfig(
        T=5,
        mu_init=10.0,
        mu_factor=0.1,
        s=(1.0, 0.9, 0.8, 0.7, 0.6),
        barrier_on="A",
        cov_scale=False,
        cov_scale_mode="mean_diag",
        use_gate=True,
        tau_g=float(tau_g),
        z_diag=-20.0,
        lambda1=0.0,
        w_threshold=0.1,
        mu_order=float(mu_order),
        mu_order_factor=1.0,
        order_every=1,
        order_edge_source="G",
        order_or_tau=float(order_or_tau),
        order_loss_mode="bce_logits",
        order_eps_bce=1e-4,
        order_balance=False,
        mu_cycle=float(mu_cycle),
        mu_cycle_factor=1.0,
        cycle_every=1,
        cycle_loss_mode="bce_logits",
        cycle_eps_bce=1e-4,
        order_dtype=str(order_dtype),
        tc_backend=str(tc_backend),
        tc_auto_threshold=64,
        clip_logt=True,
        verbose=False,
    )


def cycle_loss_from_Z(model, Z: torch.Tensor, cfg, tau_g: float, mask_offdiag: torch.Tensor) -> torch.Tensor:
    edge_logit = (Z / float(tau_g)) * mask_offdiag
    logT = model._edge_logit_to_logT(edge_logit, cfg, keep_diag=True)
    return model._cycle_loss_from_Tlogp(
        logT,
        mode=str(cfg.cycle_loss_mode),
        eps_bce=float(cfg.cycle_eps_bce),
    )


def order_loss_from_Z(model, Z: torch.Tensor, cfg, tau_g: float, mask_offdiag: torch.Tensor) -> torch.Tensor:
    if not model._has_order_supervision():
        return torch.zeros((), device=Z.device, dtype=Z.dtype)
    edge_logit = (Z / float(tau_g)) * mask_offdiag
    logT = model._edge_logit_to_logT(edge_logit, cfg, keep_diag=False)
    return model._order_loss_from_Tlogp(
        logT,
        mode=str(cfg.order_loss_mode),
        eps_bce=float(cfg.order_eps_bce),
        ord_balance=bool(cfg.order_balance),
    )


# -----------------------------------------------------------------------------
# core toy computation
# -----------------------------------------------------------------------------

def compute_toy_metrics(
    k: int,
    *,
    DagmaWGConfig,
    DagmaTorchLinearWGFaithfulFast,
    w_edge: float,
    g_edge: float,
    w_profile: Optional[Sequence[float]] = None,
    g_profile: Optional[Sequence[float]] = None,
    a_profile: Optional[Sequence[float]] = None,
    sign_pattern: str,
    tau_g: float,
    z_offdiag: float,
    z_diag: float,
    s_ldet: float,
    mu_cycle: float,
    mu_order: float,
    eta_w: float,
    eta_z: float,
    tc_backend: str,
    order_or_tau: float,
    order_dtype: str,
    use_natural_order_targets: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor | float | int | str | List[str]]:
    cfg = build_cfg(
        DagmaWGConfig,
        mu_cycle=float(mu_cycle),
        mu_order=float(mu_order),
        tau_g=float(tau_g),
        tc_backend=str(tc_backend),
        order_or_tau=float(order_or_tau),
        order_dtype=str(order_dtype),
    )

    model = DagmaTorchLinearWGFaithfulFast(k, work_device=device, dtype=dtype, verbose=False)

    if use_natural_order_targets and float(mu_order) != 0.0:
        O, M = build_total_order_targets(k, device=device, dtype=dtype)
        model.set_order_supervision(O, M, cfg)

    W0, Z0, G0, A0, mask = build_cycle_WZ(
        k,
        w_edge=float(w_edge),
        g_edge=float(g_edge),
        tau_g=float(tau_g),
        z_offdiag=float(z_offdiag),
        z_diag=float(z_diag),
        sign_pattern=str(sign_pattern),
        device=device,
        dtype=dtype,
        w_profile=w_profile,
        g_profile=g_profile,
        a_profile=a_profile,
    )

    # Classical baselines on the same effective A.
    dagma_h = hldet_value(A0, s=float(s_ldet))
    dagma_gradA = grad_hldet(A0, s=float(s_ldet)) * mask
    dagma_deltaA = -float(eta_w) * dagma_gradA

    hexpm_h = hexpm_value(A0)
    hexpm_gradA = grad_hexpm(A0) * mask
    hexpm_deltaA = -float(eta_w) * hexpm_gradA

    # Ours: structural values.
    ours_h = hldet_value(A0, s=float(s_ldet))
    cyc_raw = cycle_loss_from_Z(model, Z0, cfg, tau_g=float(tau_g), mask_offdiag=mask) if float(mu_cycle) != 0.0 else torch.zeros((), device=device, dtype=dtype)
    ord_raw = order_loss_from_Z(model, Z0, cfg, tau_g=float(tau_g), mask_offdiag=mask) if float(mu_order) != 0.0 else torch.zeros((), device=device, dtype=dtype)
    ours_total_value = ours_h + float(mu_cycle) * cyc_raw + float(mu_order) * ord_raw

    # Barrier gradient through (W,Z): A-part of the objective routed back.
    W_var = W0.detach().clone().requires_grad_(True)
    Z_var = Z0.detach().clone().requires_grad_(True)
    G_var = torch.sigmoid(Z_var / float(tau_g)) * mask
    A_var = (W_var * G_var) * mask
    Lh = hldet_value(A_var, s=float(s_ldet))
    Lh.backward()
    if W_var.grad is None or Z_var.grad is None:
        raise RuntimeError("autograd failed for barrier part")
    gW_h = W_var.grad.detach() * mask
    gZ_h = Z_var.grad.detach() * mask

    # Extra order/cycle gradient lives in Z.
    gZ_extra = model._order_cycle_gradZ(
        W0,
        Z0,
        cfg,
        mu_order_eff=float(mu_order),
        mu_cycle_eff=float(mu_cycle),
    )

    # Total parameter-space gradients.
    gW_total = gW_h
    gZ_total = (gZ_h + gZ_extra) * mask

    # First-order A-space decomposition.
    J = (G0 * (1.0 - G0)) / float(tau_g)
    deltaW = -float(eta_w) * gW_total
    deltaZ = -float(eta_z) * gZ_total
    deltaA_from_W = (deltaW * G0) * mask
    deltaA_from_Z = (W0 * J * deltaZ) * mask
    deltaA_total_first = deltaA_from_W + deltaA_from_Z

    # Exact one-step sanity check.
    with torch.no_grad():
        W_new = W0 + deltaW
        Z_new = Z0 + deltaZ
        G_new = torch.sigmoid(Z_new / float(tau_g)) * mask
        A_new = (W_new * G_new) * mask
        deltaA_exact = A_new - A0

    # Toward-zero push matrices: positive means shrinking |A_ij|.
    signA = torch.sign(A0)
    dagma_push = signA * dagma_gradA
    hexpm_push = signA * hexpm_gradA
    ours_push_W = -signA * deltaA_from_W / max(float(eta_w), 1e-12)
    ours_push_Z = -signA * deltaA_from_Z / max(float(eta_z), 1e-12)
    ours_push_total = -signA * deltaA_total_first

    # Cycle-edge summaries.
    edges = cycle_edges(k)
    labels = cycle_edge_labels(k)
    cyc_W = torch.stack([W0[i, j] for (i, j) in edges])
    cyc_G = torch.stack([G0[i, j] for (i, j) in edges])
    cyc_A = torch.stack([A0[i, j] for (i, j) in edges])
    cyc_dagma = torch.stack([dagma_push[i, j] for (i, j) in edges])
    cyc_hexpm = torch.stack([hexpm_push[i, j] for (i, j) in edges])
    cyc_ours_W = torch.stack([ours_push_W[i, j] for (i, j) in edges])
    cyc_ours_Z = torch.stack([ours_push_Z[i, j] for (i, j) in edges])
    cyc_ours_total = torch.stack([ours_push_total[i, j] for (i, j) in edges])

    out: Dict[str, torch.Tensor | float | int | str | List[str]] = {
        "k": int(k),
        "mode": "ordered" if use_natural_order_targets and float(mu_order) != 0.0 else "no_order",
        "labels": labels,
        "W": W0.detach().cpu(),
        "Z": Z0.detach().cpu(),
        "G": G0.detach().cpu(),
        "A": A0.detach().cpu(),
        "dagma_gradA": dagma_gradA.detach().cpu(),
        "dagma_deltaA": dagma_deltaA.detach().cpu(),
        "hexpm_gradA": hexpm_gradA.detach().cpu(),
        "hexpm_deltaA": hexpm_deltaA.detach().cpu(),
        "deltaA_from_W": deltaA_from_W.detach().cpu(),
        "deltaA_from_Z": deltaA_from_Z.detach().cpu(),
        "deltaA_total_first": deltaA_total_first.detach().cpu(),
        "deltaA_exact": deltaA_exact.detach().cpu(),
        "dagma_push": dagma_push.detach().cpu(),
        "hexpm_push": hexpm_push.detach().cpu(),
        "ours_push_W": ours_push_W.detach().cpu(),
        "ours_push_Z": ours_push_Z.detach().cpu(),
        "ours_push_total": ours_push_total.detach().cpu(),
        "cycle_W": cyc_W.detach().cpu(),
        "cycle_G": cyc_G.detach().cpu(),
        "cycle_A": cyc_A.detach().cpu(),
        "cycle_push_dagma": cyc_dagma.detach().cpu(),
        "cycle_push_hexpm": cyc_hexpm.detach().cpu(),
        "cycle_push_ours_W": cyc_ours_W.detach().cpu(),
        "cycle_push_ours_Z": cyc_ours_Z.detach().cpu(),
        "cycle_push_ours_total": cyc_ours_total.detach().cpu(),
        "dagma_h_value": float(dagma_h.item()),
        "dagma_gradA_inf": float(dagma_gradA.abs().max().item()),
        "hexpm_h_value": float(hexpm_h.item()),
        "hexpm_gradA_inf": float(hexpm_gradA.abs().max().item()),
        "ours_h_value": float(ours_h.item()),
        "ours_cycle_raw": float(cyc_raw.item()),
        "ours_cycle_weighted": float((float(mu_cycle) * cyc_raw).item()),
        "ours_order_raw": float(ord_raw.item()),
        "ours_order_weighted": float((float(mu_order) * ord_raw).item()),
        "ours_total_value": float(ours_total_value.item()),
        "ours_deltaA_W_inf": float(deltaA_from_W.abs().max().item()),
        "ours_deltaA_Z_inf": float(deltaA_from_Z.abs().max().item()),
        "ours_deltaA_total_inf": float(deltaA_total_first.abs().max().item()),
        "ours_deltaA_exact_inf": float(deltaA_exact.abs().max().item()),
        "dagma_cycle_push_max": float(cyc_dagma.abs().max().item()),
        "hexpm_cycle_push_max": float(cyc_hexpm.abs().max().item()),
        "ours_cycle_push_total_max": float(cyc_ours_total.abs().max().item()),
    }
    return out


# -----------------------------------------------------------------------------
# curves
# -----------------------------------------------------------------------------

def compute_curve_rows(
    k_values: Sequence[int],
    *,
    DagmaWGConfig,
    DagmaTorchLinearWGFaithfulFast,
    w_edge: float,
    g_edge: float,
    sign_pattern: str,
    tau_g: float,
    z_offdiag: float,
    z_diag: float,
    s_ldet: float,
    mu_cycle: float,
    mu_order: float,
    eta_w: float,
    eta_z: float,
    tc_backend: str,
    order_or_tau: float,
    order_dtype: str,
    use_natural_order_targets: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for k in k_values:
        m = compute_toy_metrics(
            int(k),
            DagmaWGConfig=DagmaWGConfig,
            DagmaTorchLinearWGFaithfulFast=DagmaTorchLinearWGFaithfulFast,
            w_edge=float(w_edge),
            g_edge=float(g_edge),
            sign_pattern=str(sign_pattern),
            tau_g=float(tau_g),
            z_offdiag=float(z_offdiag),
            z_diag=float(z_diag),
            s_ldet=float(s_ldet),
            mu_cycle=float(mu_cycle),
            mu_order=float(mu_order),
            eta_w=float(eta_w),
            eta_z=float(eta_z),
            tc_backend=str(tc_backend),
            order_or_tau=float(order_or_tau),
            order_dtype=str(order_dtype),
            use_natural_order_targets=bool(use_natural_order_targets),
            device=device,
            dtype=dtype,
        )
        rows.append({
            "k": int(k),
            "dagma_h_value": float(m["dagma_h_value"]),
            "dagma_gradA_inf": float(m["dagma_gradA_inf"]),
            "hexpm_h_value": float(m["hexpm_h_value"]),
            "hexpm_gradA_inf": float(m["hexpm_gradA_inf"]),
            "ours_h_value": float(m["ours_h_value"]),
            "ours_cycle_weighted": float(m["ours_cycle_weighted"]),
            "ours_order_weighted": float(m["ours_order_weighted"]),
            "ours_total_value": float(m["ours_total_value"]),
            "ours_deltaA_W_inf": float(m["ours_deltaA_W_inf"]),
            "ours_deltaA_Z_inf": float(m["ours_deltaA_Z_inf"]),
            "ours_deltaA_total_inf": float(m["ours_deltaA_total_inf"]),
            "ours_deltaA_exact_inf": float(m["ours_deltaA_exact_inf"]),
        })
    return rows


# -----------------------------------------------------------------------------
# IO helpers
# -----------------------------------------------------------------------------

def save_csv_rows(rows: List[Dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("rows is empty")
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def save_probe_csv(metrics: Dict[str, torch.Tensor | float | int | str | List[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(metrics["labels"])  # type: ignore[arg-type]
    cyc_W = np.asarray(metrics["cycle_W"])  # type: ignore[arg-type]
    cyc_G = np.asarray(metrics["cycle_G"])  # type: ignore[arg-type]
    cyc_A = np.asarray(metrics["cycle_A"])  # type: ignore[arg-type]
    dagma = np.asarray(metrics["cycle_push_dagma"])  # type: ignore[arg-type]
    hexpm = np.asarray(metrics["cycle_push_hexpm"])  # type: ignore[arg-type]
    ours_w = np.asarray(metrics["cycle_push_ours_W"])  # type: ignore[arg-type]
    ours_z = np.asarray(metrics["cycle_push_ours_Z"])  # type: ignore[arg-type]
    ours_total = np.asarray(metrics["cycle_push_ours_total"])  # type: ignore[arg-type]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["edge", "W_edge", "G_edge", "A_edge", "dagma_push", "hexpm_push", "ours_push_W", "ours_push_Z", "ours_push_total"])
        for lab, wv, gv, av, a, e, b, c, d in zip(labels, cyc_W, cyc_G, cyc_A, dagma, hexpm, ours_w, ours_z, ours_total):
            writer.writerow([lab, float(wv), float(gv), float(av), float(a), float(e), float(b), float(c), float(d)])


# -----------------------------------------------------------------------------
# plotting helpers
# -----------------------------------------------------------------------------

def _set_log_if(ax, use_log: bool, which: str = "y") -> None:
    if use_log:
        if which == "y":
            ax.set_yscale("log")
        elif which == "x":
            ax.set_xscale("log")


def _maybe_title(short_title: str, verbose_title: str, use_verbose: bool) -> str:
    return verbose_title if use_verbose else short_title


def plot_curve(
    rows: List[Dict[str, float]],
    *,
    fig_path: Path,
    short_title: str,
    verbose_title: str,
    use_verbose_title: bool,
    value_logscale: bool,
    grad_logscale: bool,
    show_order_component: bool,
    show_hexpm_baseline: bool,
) -> None:
    k = np.array([r["k"] for r in rows])
    dagma_h = np.array([r["dagma_h_value"] for r in rows])
    hexpm_h = np.array([r["hexpm_h_value"] for r in rows])
    ours_total = np.array([r["ours_total_value"] for r in rows])
    ours_cycle = np.array([r["ours_cycle_weighted"] for r in rows])
    ours_order = np.array([r["ours_order_weighted"] for r in rows])
    dagma_grad = np.array([r["dagma_gradA_inf"] for r in rows])
    hexpm_grad = np.array([r["hexpm_gradA_inf"] for r in rows])
    ours_total_push = np.array([r["ours_deltaA_total_inf"] for r in rows])

    fig, ax1 = plt.subplots(figsize=(8.3, 5.4))
    # left axis: value
    ax1.plot(k, dagma_h, label="DAGMA h(A)", linewidth=2, color="C0", linestyle="-")
    if show_hexpm_baseline:
        ax1.plot(k, hexpm_h, label="NOTEARS h_expm(A)", linewidth=2, color="C1", linestyle=":")
    ax1.plot(k, ours_total, label="Ours total value", linewidth=2, color="C2", linestyle="-")
    ax1.plot(k, ours_cycle, label="Ours weighted cycle", linestyle="--", alpha=0.9, color="C3")
    if show_order_component:
        ax1.plot(k, ours_order, label="Ours weighted order", linestyle="-.", alpha=0.95, color="C4")

    ax1.set_xlabel("cycle length d")
    ax1.set_ylabel("structural value")
    _set_log_if(ax1, value_logscale)
    ax1.grid(True, which="both", ls="--", alpha=0.35)

    # right axis: gradient / decycling
    ax2 = ax1.twinx()
    ax2.plot(k, dagma_grad, label="DAGMA ||grad_A h(A)||_inf", linewidth=2, color="C0", linestyle="--")
    if show_hexpm_baseline:
        ax2.plot(k, hexpm_grad, label="NOTEARS ||grad_A h_expm(A)||_inf", linewidth=2, color="C1", linestyle="-.")
    ax2.plot(k, ours_total_push, label="Ours ||Delta A_total||_inf", linewidth=2, color="C2", linestyle=":")
    ax2.set_ylabel("A-space decycling magnitude")
    _set_log_if(ax2, grad_logscale)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize="small", ncol=2)
    ax1.set_title(_maybe_title(short_title, verbose_title, use_verbose_title), fontsize=12)
    fig.tight_layout()
    save_figure_both(fig, fig_path, dpi=170)
    plt.close(fig)


def _shares(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0.0)
    s = float(x.sum())
    return x / s if s > 0 else x


def plot_edge_focus_raw(
    metrics: Dict[str, torch.Tensor | float | int | str | List[str]],
    *,
    fig_path: Path,
    short_title: str,
    verbose_title: str,
    use_verbose_title: bool,
    include_hexpm: bool,
) -> None:
    labels = list(metrics["labels"])  # type: ignore[arg-type]
    dagma = np.asarray(metrics["cycle_push_dagma"], dtype=float)  # type: ignore[arg-type]
    hexpm = np.asarray(metrics["cycle_push_hexpm"], dtype=float)  # type: ignore[arg-type]
    ours_w = np.asarray(metrics["cycle_push_ours_W"], dtype=float)  # type: ignore[arg-type]
    ours_z = np.asarray(metrics["cycle_push_ours_Z"], dtype=float)  # type: ignore[arg-type]
    ours_total = np.asarray(metrics["cycle_push_ours_total"], dtype=float)  # type: ignore[arg-type]

    x = np.arange(len(labels))
    width = 0.15 if include_hexpm else 0.18

    fig, ax = plt.subplots(figsize=(6.5, 4.4))

    if include_hexpm:
        ax.bar(x - 2 * width, dagma, width=width, label="DAGMA")
        ax.bar(x - 1 * width, hexpm, width=width, label="NOTEARS")
        ax.bar(x + 0 * width, ours_w, width=width, label="Ours W")
        ax.bar(x + 1 * width, ours_z, width=width, label="Ours Z")
        ax.bar(x + 2 * width, ours_total, width=width, label="Ours total")
    else:
        ax.bar(x - 1.5 * width, dagma, width=width, label="DAGMA")
        ax.bar(x - 0.5 * width, ours_w, width=width, label="Ours W")
        ax.bar(x + 0.5 * width, ours_z, width=width, label="Ours Z")
        ax.bar(x + 1.5 * width, ours_total, width=width, label="Ours total")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("toward-zero push")
    ax.set_title(_maybe_title(short_title, verbose_title, use_verbose_title), fontsize=11)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(fontsize="small", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 0.98))
    fig.subplots_adjust(right=0.74)
    fig.tight_layout()
    save_figure_both(fig, fig_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_edge_focus_share(
    metrics: Dict[str, torch.Tensor | float | int | str | List[str]],
    *,
    fig_path: Path,
    short_title: str,
    verbose_title: str,
    use_verbose_title: bool,
) -> None:
    labels = list(metrics["labels"])  # type: ignore[arg-type]
    dagma = np.asarray(metrics["cycle_push_dagma"], dtype=float)  # type: ignore[arg-type]
    ours_total = np.asarray(metrics["cycle_push_ours_total"], dtype=float)  # type: ignore[arg-type]

    x = np.arange(len(labels))
    width = 0.28

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.bar(x - width / 2.0, _shares(dagma), width=width, label="DAGMA")
    ax.bar(x + width / 2.0, _shares(ours_total), width=width, label="Ours")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("share within cycle edges")
    ax.set_title(_maybe_title(short_title, verbose_title, use_verbose_title), fontsize=11)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(fontsize="small", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 0.98))
    fig.subplots_adjust(right=0.78)
    fig.tight_layout()
    save_figure_both(fig, fig_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _annotate_small_matrix(ax, M: np.ndarray, fmt: str = ".2g") -> None:
    n = M.shape[0]
    if n > 6:
        return
    for i in range(n):
        for j in range(n):
            ax.text(j, i, format(M[i, j], fmt), ha="center", va="center", fontsize=7)


def plot_single_heatmap(
    M: np.ndarray,
    *,
    fig_path: Path,
    title: str,
    vmax: Optional[float] = None,
) -> None:
    if vmax is None:
        vmax = max(float(np.max(np.abs(M))), 1e-12)

    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    im = ax.imshow(M, cmap="viridis", vmin=0.0, vmax=vmax)

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("to j")
    ax.set_ylabel("from i")
    ax.set_xticks(range(M.shape[0]))
    ax.set_yticks(range(M.shape[0]))
    ax.set_xticklabels([str(i + 1) for i in range(M.shape[0])])
    ax.set_yticklabels([str(i + 1) for i in range(M.shape[0])])

    _annotate_small_matrix(ax, M)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03)
    cbar.set_label("toward-zero push")

    fig.tight_layout()
    save_figure_both(fig, fig_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_heatmap_panels(
    metrics: Dict[str, torch.Tensor | float | int | str | List[str]],
    *,
    out_dir: Path,
    stem: str,
) -> None:
    dagma = np.asarray(metrics["dagma_push"], dtype=float)  # type: ignore[arg-type]
    ours_w = np.asarray(metrics["ours_push_W"], dtype=float)  # type: ignore[arg-type]
    ours_z = np.asarray(metrics["ours_push_Z"], dtype=float)  # type: ignore[arg-type]
    ours_total = np.asarray(metrics["ours_push_total"], dtype=float)  # type: ignore[arg-type]

    vmax = max(
        float(np.max(np.abs(dagma))),
        float(np.max(np.abs(ours_w))),
        float(np.max(np.abs(ours_z))),
        float(np.max(np.abs(ours_total))),
        1e-12,
    )

    plot_single_heatmap(dagma, fig_path=out_dir / f"{stem}_dagma.png", title="DAGMA push", vmax=vmax)
    plot_single_heatmap(ours_w, fig_path=out_dir / f"{stem}_ours_w.png", title="Ours W-route", vmax=vmax)
    plot_single_heatmap(ours_z, fig_path=out_dir / f"{stem}_ours_z.png", title="Ours Z-route", vmax=vmax)
    plot_single_heatmap(ours_total, fig_path=out_dir / f"{stem}_ours_total.png", title="Ours total push", vmax=vmax)


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--wg-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("fig2_toy_edgefocus"))
    parser.add_argument("--device", type=str, default=None)

    # cycle family
    parser.add_argument("--d-min", type=int, default=2)
    parser.add_argument("--d-max", type=int, default=60)
    parser.add_argument("--probe-k", type=int, default=3, help="fixed cycle length for edge-focus figures")
    parser.add_argument("--probe-a-profile", type=str, default="", help="comma-separated effective A magnitudes for the probe cycle edges, e.g. 0.6,0.5,0.4")
    parser.add_argument("--probe-g-profile", type=str, default="", help="comma-separated gate values for the probe cycle edges; if probe-a-profile is also given, W is solved from A/G")
    parser.add_argument("--probe-w-profile", type=str, default="", help="comma-separated W magnitudes for the probe cycle edges; if probe-a-profile is also given, G is solved from A/W")

    # structural toy
    parser.add_argument("--w-edge", type=float, default=1.0)
    parser.add_argument("--g-edge", type=float, default=0.8)
    parser.add_argument("--sign-pattern", choices=["+", "-", "alt"], default="+", help="use '+' if you want easy edge-deletion interpretation")
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--z-offdiag", type=float, default=-20.0)
    parser.add_argument("--z-diag", type=float, default=-20.0)
    parser.add_argument("--s-ldet", type=float, default=1.001)

    # losses / closure
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument("--mu-order-ordered", type=float, default=10.0, help="order weight used only for the ordered/back-edge toy")
    parser.add_argument("--tc-backend", choices=["auto", "floyd", "squaring"], default="floyd")
    parser.add_argument("--order-or-tau", type=float, default=0.1)
    parser.add_argument("--order-dtype", type=str, default="float64", choices=["float32", "float64"])

    # first-order step sizes for the induced A-space update
    parser.add_argument("--eta-w", type=float, default=1.0)
    parser.add_argument("--eta-z", type=float, default=1.0)

    # plotting
    parser.add_argument("--value-logscale", action="store_true")
    parser.add_argument("--grad-logscale", action="store_true")
    parser.add_argument("--skip-heatmaps", action="store_true")
    parser.add_argument("--skip-hexpm-baseline", action="store_true", help="do not plot NOTEARS h_expm on the no-order curve")
    parser.add_argument("--include-hexpm-edgefocus", action="store_true", help="also show NOTEARS bars in edge-focus figures")
    parser.add_argument("--verbose-titles", action="store_true", help="keep detailed parameter-rich titles instead of short paper-friendly titles")

    args = parser.parse_args()

    device = torch.device(args.device) if args.device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.set_default_dtype(dtype)

    DagmaWGConfig, DagmaTorchLinearWGFaithfulFast = import_wg_classes(args.project_root, args.wg_file)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    k_values = list(range(int(args.d_min), int(args.d_max) + 1))

    probe_a_profile = parse_float_profile(args.probe_a_profile, int(args.probe_k), "probe_a_profile")
    probe_g_profile = parse_float_profile(args.probe_g_profile, int(args.probe_k), "probe_g_profile")
    probe_w_profile = parse_float_profile(args.probe_w_profile, int(args.probe_k), "probe_w_profile")

    # 1) no-order symmetric curve
    rows_no = compute_curve_rows(
        k_values,
        DagmaWGConfig=DagmaWGConfig,
        DagmaTorchLinearWGFaithfulFast=DagmaTorchLinearWGFaithfulFast,
        w_edge=float(args.w_edge),
        g_edge=float(args.g_edge),
        sign_pattern=str(args.sign_pattern),
        tau_g=float(args.tau_g),
        z_offdiag=float(args.z_offdiag),
        z_diag=float(args.z_diag),
        s_ldet=float(args.s_ldet),
        mu_cycle=float(args.mu_cycle),
        mu_order=0.0,
        eta_w=float(args.eta_w),
        eta_z=float(args.eta_z),
        tc_backend=str(args.tc_backend),
        order_or_tau=float(args.order_or_tau),
        order_dtype=str(args.order_dtype),
        use_natural_order_targets=False,
        device=device,
        dtype=dtype,
    )
    save_csv_rows(rows_no, out_dir / "curve_noorder.csv")
    plot_curve(
        rows_no,
        fig_path=out_dir / "curve_noorder_main.png",
        short_title="No-order symmetric cycle probe",
        verbose_title=(
            f"No-order symmetric cycle toy | w_edge={args.w_edge}, g_edge={args.g_edge}, "
            f"mu_cycle={args.mu_cycle}, s={args.s_ldet}, tc={args.tc_backend}, sign={args.sign_pattern}"
        ),
        use_verbose_title=bool(args.verbose_titles),
        value_logscale=bool(args.value_logscale),
        grad_logscale=bool(args.grad_logscale),
        show_order_component=False,
        show_hexpm_baseline=not bool(args.skip_hexpm_baseline),
    )

    # 2) ordered/back-edge curve
    rows_ord = compute_curve_rows(
        k_values,
        DagmaWGConfig=DagmaWGConfig,
        DagmaTorchLinearWGFaithfulFast=DagmaTorchLinearWGFaithfulFast,
        w_edge=float(args.w_edge),
        g_edge=float(args.g_edge),
        sign_pattern=str(args.sign_pattern),
        tau_g=float(args.tau_g),
        z_offdiag=float(args.z_offdiag),
        z_diag=float(args.z_diag),
        s_ldet=float(args.s_ldet),
        mu_cycle=float(args.mu_cycle),
        mu_order=float(args.mu_order_ordered),
        eta_w=float(args.eta_w),
        eta_z=float(args.eta_z),
        tc_backend=str(args.tc_backend),
        order_or_tau=float(args.order_or_tau),
        order_dtype=str(args.order_dtype),
        use_natural_order_targets=True,
        device=device,
        dtype=dtype,
    )
    save_csv_rows(rows_ord, out_dir / "curve_ordered.csv")
    plot_curve(
        rows_ord,
        fig_path=out_dir / "curve_ordered_main.png",
        short_title="Ordered/back-edge cycle probe",
        verbose_title=(
            f"Ordered/back-edge cycle toy | w_edge={args.w_edge}, g_edge={args.g_edge}, "
            f"mu_cycle={args.mu_cycle}, mu_order={args.mu_order_ordered}, s={args.s_ldet}, tc={args.tc_backend}, sign={args.sign_pattern}"
        ),
        use_verbose_title=bool(args.verbose_titles),
        value_logscale=bool(args.value_logscale),
        grad_logscale=bool(args.grad_logscale),
        show_order_component=True,
        show_hexpm_baseline=False,
    )

    # 3) probe-k symmetric edge-focus
    probe_no = compute_toy_metrics(
        int(args.probe_k),
        DagmaWGConfig=DagmaWGConfig,
        DagmaTorchLinearWGFaithfulFast=DagmaTorchLinearWGFaithfulFast,
        w_edge=float(args.w_edge),
        g_edge=float(args.g_edge),
        w_profile=probe_w_profile,
        g_profile=probe_g_profile,
        a_profile=probe_a_profile,
        sign_pattern=str(args.sign_pattern),
        tau_g=float(args.tau_g),
        z_offdiag=float(args.z_offdiag),
        z_diag=float(args.z_diag),
        s_ldet=float(args.s_ldet),
        mu_cycle=float(args.mu_cycle),
        mu_order=0.0,
        eta_w=float(args.eta_w),
        eta_z=float(args.eta_z),
        tc_backend=str(args.tc_backend),
        order_or_tau=float(args.order_or_tau),
        order_dtype=str(args.order_dtype),
        use_natural_order_targets=False,
        device=device,
        dtype=dtype,
    )
    save_probe_csv(probe_no, out_dir / f"edge_probe_noorder_k={args.probe_k}.csv")

    # no-order: single-panel edge raw magnitudes (paper) + share (appendix)
    plot_edge_focus_raw(
        probe_no,
        fig_path=out_dir / f"edge_focus_noorder_raw_k={args.probe_k}.png",
        short_title=f"Edge focus: no-order cycle (k={args.probe_k})",
        verbose_title=(
            f"Edge focus: symmetric no-order cycle | k={args.probe_k}, "
            f"w_edge={args.w_edge}, g_edge={args.g_edge}, mu_cycle={args.mu_cycle}, sign={args.sign_pattern}"
            + (f", probe_A={args.probe_a_profile}" if args.probe_a_profile else "")
            + (f", probe_G={args.probe_g_profile}" if args.probe_g_profile else "")
            + (f", probe_W={args.probe_w_profile}" if args.probe_w_profile else "")
        ),
        use_verbose_title=bool(args.verbose_titles),
        include_hexpm=bool(args.include_hexpm_edgefocus),
    )

    plot_edge_focus_share(
        probe_no,
        fig_path=out_dir / f"edge_focus_noorder_share_k={args.probe_k}.png",
        short_title=f"No-order push share (k={args.probe_k})",
        verbose_title=f"No-order push share | k={args.probe_k}",
        use_verbose_title=bool(args.verbose_titles),
    )

    if not bool(args.skip_heatmaps):
        save_heatmap_panels(
            probe_no,
            out_dir=out_dir,
            stem=f"heatmap_noorder_k={args.probe_k}",
        )

    # 4) probe-k ordered edge-focus
    probe_ord = compute_toy_metrics(
        int(args.probe_k),
        DagmaWGConfig=DagmaWGConfig,
        DagmaTorchLinearWGFaithfulFast=DagmaTorchLinearWGFaithfulFast,
        w_edge=float(args.w_edge),
        g_edge=float(args.g_edge),
        w_profile=probe_w_profile,
        g_profile=probe_g_profile,
        a_profile=probe_a_profile,
        sign_pattern=str(args.sign_pattern),
        tau_g=float(args.tau_g),
        z_offdiag=float(args.z_offdiag),
        z_diag=float(args.z_diag),
        s_ldet=float(args.s_ldet),
        mu_cycle=float(args.mu_cycle),
        mu_order=float(args.mu_order_ordered),
        eta_w=float(args.eta_w),
        eta_z=float(args.eta_z),
        tc_backend=str(args.tc_backend),
        order_or_tau=float(args.order_or_tau),
        order_dtype=str(args.order_dtype),
        use_natural_order_targets=True,
        device=device,
        dtype=dtype,
    )
    save_probe_csv(probe_ord, out_dir / f"edge_probe_ordered_k={args.probe_k}.csv")

    plot_edge_focus_raw(
        probe_ord,
        fig_path=out_dir / f"edge_focus_ordered_raw_k={args.probe_k}.png",
        short_title=f"Ordered 3-cycle edge push",
        verbose_title=f"Ordered 3-cycle edge push | k={args.probe_k}",
        use_verbose_title=bool(args.verbose_titles),
        include_hexpm=bool(args.include_hexpm_edgefocus),
    )

    plot_edge_focus_share(
        probe_ord,
        fig_path=out_dir / f"edge_focus_ordered_share_k={args.probe_k}.png",
        short_title=f"Ordered 3-cycle push share",
        verbose_title=f"Ordered 3-cycle push share | k={args.probe_k}",
        use_verbose_title=bool(args.verbose_titles),
    )

    if not bool(args.skip_heatmaps):
        save_heatmap_panels(
            probe_ord,
            out_dir=out_dir,
            stem=f"heatmap_ordered_k={args.probe_k}",
        )

    print("=" * 88)
    print("Done.")
    print(f"device        : {device}")
    print(f"k range       : {k_values[0]} .. {k_values[-1]}")
    print(f"probe_k       : {args.probe_k}")
    print(f"w_edge        : {args.w_edge}")
    print(f"g_edge        : {args.g_edge}")
    print(f"effective A   : {args.w_edge * args.g_edge}")
    print(f"mu_cycle      : {args.mu_cycle}")
    print(f"mu_order      : {args.mu_order_ordered} (ordered toy only)")
    print(f"tc_backend    : {args.tc_backend}")
    print(f"sign_pattern  : {args.sign_pattern}")
    if probe_a_profile is not None:
        print(f"probe_A       : {probe_a_profile}")
    if probe_g_profile is not None:
        print(f"probe_G       : {probe_g_profile}")
    if probe_w_profile is not None:
        print(f"probe_W       : {probe_w_profile}")
    print("saved files:")
    for name in [
        "curve_noorder.csv",
        "curve_noorder_main.png",
        "curve_ordered.csv",
        "curve_ordered_main.png",
        f"edge_probe_noorder_k={args.probe_k}.csv",
        f"edge_focus_noorder_raw_k={args.probe_k}.png",
        f"edge_focus_noorder_share_k={args.probe_k}.png",
        f"edge_probe_ordered_k={args.probe_k}.csv",
        f"edge_focus_ordered_raw_k={args.probe_k}.png",
        f"edge_focus_ordered_share_k={args.probe_k}.png",
    ]:
        print(f"  - {out_dir / name}")
        if name.endswith(".png"):
            print(f"  - {(out_dir / name).with_suffix('.pdf')}")
    if not bool(args.skip_heatmaps):
        for name in [
            f"heatmap_noorder_k={args.probe_k}_dagma.png",
            f"heatmap_noorder_k={args.probe_k}_ours_total.png",
            f"heatmap_ordered_k={args.probe_k}_dagma.png",
            f"heatmap_ordered_k={args.probe_k}_ours_total.png",
            f"heatmap_noorder_k={args.probe_k}_ours_w.png",
            f"heatmap_noorder_k={args.probe_k}_ours_z.png",
            f"heatmap_ordered_k={args.probe_k}_ours_w.png",
            f"heatmap_ordered_k={args.probe_k}_ours_z.png",
        ]:
            print(f"  - {out_dir / name}")
            print(f"  - {(out_dir / name).with_suffix('.pdf')}")
    print("=" * 88)


if __name__ == "__main__":
    main()
