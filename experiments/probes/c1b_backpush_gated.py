from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from differentiable_order_wg_newv2_debug import DagmaWGNewV2Config, DagmaTorchLinearWGNewV2

NEG_INF = -1e30
EPS = 1e-30


def apply_paper_style() -> None:
    """Readable full-width appendix plotting defaults."""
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


METHOD_STYLES: Mapping[str, Dict[str, object]] = {
    "dagma": {
        "label": "DAGMA barrier",
        "color": "C0",
        "marker": "o",
        "linestyle": "-",
        "fillstyle": "full",
        "x_mul": 2 ** (-0.030),
    },
    "notears": {
        "label": "NOTEARS",
        "color": "C3",
        "marker": "D",
        "linestyle": ":",
        "fillstyle": "none",
        "x_mul": 2 ** (-0.010),
    },
    # "wg_old": {
    #     "label": "Legacy WG + unnormalized closure",
    #     "color": "C6",
    #     "marker": "X",
    #     "linestyle": "-.",
    #     "fillstyle": "none",
    #     "x_mul": 2 ** (0.010),
    # },
    "wg_smnc": {
        "label": "bounded WG + SMNC",
        "color": "C2",
        "marker": "^",
        "linestyle": "-.",
        "fillstyle": "none",
        "x_mul": 2 ** (0.020),
    },
    "wg_smnc_gated": {
        "label": "bounded WG + gated SMNC",
        "color": "C4",
        "marker": "s",
        "linestyle": "--",
        "fillstyle": "none",
        "x_mul": 2 ** (0.045),
    },
    "wg_smnc_gated_cycle": {
        "label": "gated SMNC cycle only",
        "color": "C5",
        "marker": "v",
        "linestyle": "--",
        "fillstyle": "none",
        "x_mul": 2 ** (0.070),
    },
}

# METHOD_ORDER = ["dagma", "notears", "wg_old", "wg_smnc"]
METHOD_ORDER = ["dagma", "notears", "wg_smnc", "wg_smnc_gated", "wg_smnc_gated_cycle"]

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




RETRY_ERRNOS = {5, 116, 121}


def _is_retryable_oserror(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and getattr(exc, "errno", None) in RETRY_ERRNOS


def _retry_io(func, *, description: str, attempts: int = 4, delay: float = 1.0):
    last_exc = None
    for idx in range(attempts):
        try:
            return func()
        except OSError as exc:
            last_exc = exc
            if not _is_retryable_oserror(exc) or idx == attempts - 1:
                raise
            time.sleep(delay * (idx + 1))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Unexpected retry state while handling {description}.")


def _ensure_writable_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    probe_path = path / ".write_test.tmp"
    with probe_path.open("w", encoding="utf-8") as f:
        f.write("ok\n")
        f.flush()
        os.fsync(f.fileno())
    probe_path.unlink(missing_ok=True)


def _staging_root() -> Path:
    root = Path(os.environ.get("TMPDIR", "/tmp")).expanduser() / "chatgpt_plot_staging"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _new_local_temp_path(suffix: str) -> Path:
    tmp = tempfile.NamedTemporaryFile(prefix="artifact_", suffix=suffix, dir=_staging_root(), delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    return tmp_path


def _fallback_output_path(path: Path) -> Path:
    fallback_dir = _staging_root() / "fallback_outputs" / path.parent.name
    fallback_dir.mkdir(parents=True, exist_ok=True)
    return fallback_dir / path.name


def _copy_local_file_to_destination(local_path: Path, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    def _copy() -> None:
        tmp_path = dest_path.with_name(f".{dest_path.name}.tmp")
        with local_path.open("rb") as src, tmp_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, dest_path)

    _retry_io(_copy, description=f"publish file {dest_path}")


def _publish_local_temp_file(local_path: Path, dest_path: Path) -> Path:
    try:
        _copy_local_file_to_destination(local_path, dest_path)
        return dest_path
    except OSError as exc:
        if not _is_retryable_oserror(exc):
            raise
        fallback_path = _fallback_output_path(dest_path)
        shutil.copy2(local_path, fallback_path)
        print(
            f"[warning] Could not publish '{dest_path}' due to remote I/O. Saved to '{fallback_path}' instead.",
            file=sys.stderr,
        )
        return fallback_path
    finally:
        try:
            local_path.unlink(missing_ok=True)
        except OSError:
            pass


def resolve_output_dir(preferred: Path, *, fallback_name: str) -> Tuple[Path, str | None]:
    preferred = preferred.expanduser()
    candidates = [preferred]

    tmp_root = Path(os.environ.get("TMPDIR", "/tmp")).expanduser()
    fallback = tmp_root / fallback_name
    if fallback != preferred:
        candidates.append(fallback)

    errors = []
    for idx, candidate in enumerate(candidates):
        try:
            _retry_io(lambda c=candidate: _ensure_writable_directory(c), description=f"prepare output dir {candidate}")
            warning = None
            if idx > 0:
                warning = (
                    f"[warning] Could not write to requested out-dir '{preferred}'. "
                    f"Falling back to '{candidate}'."
                )
            return candidate, warning
        except OSError as exc:
            errors.append(f"{candidate}: [Errno {exc.errno}] {exc.strerror}")

    joined = " | ".join(errors) if errors else "unknown filesystem error"
    raise OSError(f"Failed to find a writable output directory. Tried: {joined}")


def save_csv_atomic(rows: List[Dict[str, float]], path: Path) -> Path:
    if not rows:
        raise ValueError("rows is empty")

    # Different methods carry different diagnostic columns. For example,
    # direct A-space baselines may not have WG loss terms, while WG variants do.
    # Build a stable union of keys instead of using only rows[0].keys().
    preferred = [
        "L", "p_chain", "p_back", "back_multiplier", "method",
        "back_push", "chain_mean_push", "selectivity", "active_mean_push",
        "gate_back", "gate_chain_mean", "gate_selectivity",
        "R_forward_1_to_L", "R_back_L_to_1",
        "loss_total", "loss_barrier", "loss_cycle",
        "gradM_norm", "gradZ_norm",
        "deltaA_M_absmax", "deltaA_Z_absmax", "deltaA_total_absmax",
    ]
    all_keys = set()
    for row in rows:
        all_keys.update(row.keys())
    fieldnames = [k for k in preferred if k in all_keys]
    fieldnames.extend(sorted(k for k in all_keys if k not in set(fieldnames)))

    local_tmp = _new_local_temp_path(".csv")
    with local_tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    return _publish_local_temp_file(local_tmp, path)


def save_figure_atomic(fig, path: Path, **savefig_kwargs) -> Path:
    local_tmp = _new_local_temp_path(path.suffix or ".bin")
    try:
        fig.savefig(local_tmp, **savefig_kwargs)
    except Exception:
        try:
            local_tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return _publish_local_temp_file(local_tmp, path)

def _set_log_xaxis_with_all_ticks(ax, xs: np.ndarray, *, labelsize: int = 12) -> None:
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return
    ticks = np.unique(xs)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [str(int(v)) if abs(v - round(v)) < 1e-9 else f"{v:g}" for v in ticks],
        rotation=15,
        ha="right",
    )
    ax.minorticks_off()
    ax.tick_params(axis="x", labelsize=labelsize, pad=4)


def safe_logit(p: float, eps: float = 1e-12) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p) - math.log(1.0 - p)


def hldet_torch(A: torch.Tensor, s: float) -> torch.Tensor:
    d = A.shape[0]
    I = torch.eye(d, device=A.device, dtype=A.dtype)
    M = float(s) * I - (A * A)
    sign, logabsdet = torch.linalg.slogdet(M)
    if torch.any(sign <= 0):
        raise RuntimeError(f"logdet domain violated for s={s}")
    return -logabsdet + float(d) * math.log(float(s))


def notears_expm(A: torch.Tensor) -> torch.Tensor:
    E = torch.matrix_exp(A * A)
    return torch.trace(E) - float(A.shape[0])


def newv2_cycle_loss_from_G(
    solver: DagmaTorchLinearWGNewV2,
    cfg: DagmaWGNewV2Config,
    G: torch.Tensor,
) -> torch.Tensor:
    """Cycle loss routed through debug newv2's selected closure head."""
    logG = torch.where(G > 0, torch.log(G.clamp_min(EPS)), torch.full_like(G, NEG_INF))
    logG = logG.masked_fill(solver.eye_bool.to(device=G.device), NEG_INF)
    raw_scale_scores = solver._smnc_scale_scores_from_logG(logG, cfg, normalize=False)
    scale_scores = solver._normalize_raw_scale_scores(raw_scale_scores, cfg)
    S_cycle = solver._cycle_logit_from_scores(logG, scale_scores, cfg, raw_scale_scores=raw_scale_scores)
    return solver._cycle_loss_from_logit(S_cycle, cfg)


# Backward-compatible names used by the original experiment logic.
# old_cycle_loss_from_G now means newv2_debug stable_gemm + cycle_head="unnorm".
old_cycle_loss_from_G = newv2_cycle_loss_from_G
# smnc_cycle_loss_from_G now means newv2_debug stable_gemm + cycle_head="smnc_final"
# because the cfg passed at call sites selects that head.
smnc_cycle_loss_from_G = newv2_cycle_loss_from_G


class BackPushProbe:
    def __init__(
        self,
        L: int,
        *,
        p_chain: float,
        p_back: float,
        p_off: float,
        barrier_s: float,
        tau_g: float,
        w_bound: float,
        target_w_active: float,
        mu_cycle: float,
        smnc_gamma: float,
        smnc_tau: float,
        smnc_scale_tau: float,
        old_order_or_tau: float,
        old_tc_backend: str,
        smnc_matmul_backend: str,
        smnc_logit_clip: float,
        gate_K: int,
        gate_include_direct: bool,
        gate_eps: float,
        gate_power: float,
        gate_active_only: bool,
        gate_rescale_active_mean: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.L = int(L)
        self.p_chain = float(p_chain)
        self.p_back = float(p_back)
        self.p_off = float(p_off)
        self.barrier_s = float(barrier_s)
        self.tau_g = float(tau_g)
        self.w_bound = float(w_bound)
        self.target_w_active = float(target_w_active)
        self.mu_cycle = float(mu_cycle)
        self.smnc_matmul_backend = str(smnc_matmul_backend)
        self.smnc_logit_clip = float(smnc_logit_clip)
        self.gate_K = int(gate_K)
        self.gate_include_direct = bool(gate_include_direct)
        self.gate_eps = float(gate_eps)
        self.gate_power = float(gate_power)
        self.gate_active_only = bool(gate_active_only)
        self.gate_rescale_active_mean = bool(gate_rescale_active_mean)
        self.device = device
        self.dtype = dtype

        if not (0.0 < self.p_off < 1.0):
            raise ValueError("p_off must lie in (0,1).")
        if not (0.0 < self.p_chain < 1.0):
            raise ValueError("p_chain must lie in (0,1).")
        if not (0.0 < self.p_back < 1.0):
            raise ValueError("p_back must lie in (0,1).")
        if self.barrier_s <= max(self.p_chain, self.p_back) ** 2:
            raise ValueError("Need barrier_s > max_active_A^2 so that the toy stays in the DAGMA domain.")
        if abs(self.target_w_active) >= self.w_bound:
            raise ValueError("target_w_active must satisfy |target_w_active| < w_bound.")

        self.I = torch.eye(self.L, device=self.device, dtype=self.dtype)
        self.mask_offdiag = torch.ones((self.L, self.L), device=self.device, dtype=self.dtype) - self.I
        self.active_mask = torch.zeros((self.L, self.L), device=self.device, dtype=self.dtype)
        for i in range(self.L - 1):
            self.active_mask[i, i + 1] = 1.0
        self.active_mask[self.L - 1, 0] = 1.0
        self.back_edge = (self.L - 1, 0)
        self.chain_edges = [(i, i + 1) for i in range(self.L - 1)]
        self.active_edges = self.chain_edges + [self.back_edge]

        # Preserve attribute/method names from the original scripts so the CSV/plot
        # format stays stable, but route both closure methods through newv2_debug.
        #   self.old_*  -> selectable backend + cycle_head="unnorm"
        #   self.smnc_* -> selectable backend + cycle_head="smnc_final"
        self.old_solver = DagmaTorchLinearWGNewV2(self.L, work_device=self.device, dtype=self.dtype, verbose=False)
        self.old_cfg = DagmaWGNewV2Config(
            mu_rel=0.0,
            mu_cycle=1.0,
            barrier_on="A",
            head_dtype="float64" if self.dtype == torch.float64 else "float32",
            smnc_gamma=float(smnc_gamma),
            smnc_tau=float(smnc_tau),
            smnc_scale_tau=float(smnc_scale_tau),
            smnc_matmul_backend=self.smnc_matmul_backend,
            smnc_logit_clip=self.smnc_logit_clip,
            cycle_head="unnorm",
            cycle_scales="all",
            verbose=False,
        )
        self.smnc_solver = DagmaTorchLinearWGNewV2(self.L, work_device=self.device, dtype=self.dtype, verbose=False)
        self.smnc_cfg = DagmaWGNewV2Config(
            mu_rel=0.0,
            mu_cycle=1.0,
            barrier_on="A",
            head_dtype="float64" if self.dtype == torch.float64 else "float32",
            smnc_gamma=float(smnc_gamma),
            smnc_tau=float(smnc_tau),
            smnc_scale_tau=float(smnc_scale_tau),
            smnc_matmul_backend=self.smnc_matmul_backend,
            smnc_logit_clip=self.smnc_logit_clip,
            cycle_head="smnc_final",
            cycle_scales="all",
            verbose=False,
        )

        self.M0, self.Z0 = self._build_initial_params()
        self.Wf0, self.G0, self.A0, self.dWf_dM0, self.dG_dZ0 = self._build_WGA(self.M0, self.Z0)

    def _build_initial_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        M = torch.zeros((self.L, self.L), device=self.device, dtype=self.dtype)
        Z = torch.full(
            (self.L, self.L),
            float(self.tau_g * safe_logit(self.p_off)),
            device=self.device,
            dtype=self.dtype,
        )
        Z.fill_diagonal_(-20.0)

        target_tanh = self.target_w_active / self.w_bound
        M_active = math.atanh(target_tanh)
        z_chain = float(self.tau_g * safe_logit(self.p_chain))
        z_back = float(self.tau_g * safe_logit(self.p_back))

        for i in range(self.L - 1):
            M[i, i + 1] = M_active
            Z[i, i + 1] = z_chain
        M[self.L - 1, 0] = M_active
        Z[self.L - 1, 0] = z_back
        return M, Z

    def _build_WGA(
        self,
        M: torch.Tensor,
        Z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tanh_M = torch.tanh(M)
        Wf = self.w_bound * tanh_M * self.mask_offdiag
        dWf_dM = self.w_bound * (1.0 - tanh_M * tanh_M) * self.mask_offdiag
        G = torch.sigmoid(Z / self.tau_g) * self.mask_offdiag
        dG_dZ = (G * (1.0 - G) / self.tau_g) * self.mask_offdiag
        A = (Wf * G) * self.mask_offdiag
        return Wf, G, A, dWf_dM, dG_dZ

    def _induced_deltaA_from_param_grads(
        self,
        gM: torch.Tensor,
        gZ: torch.Tensor,
        *,
        eta_M: float,
        eta_Z: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        deltaA_M = -float(eta_M) * (self.dWf_dM0 * gM) * self.G0
        deltaA_Z = -float(eta_Z) * self.Wf0 * self.dG_dZ0 * gZ
        deltaA_total = deltaA_M + deltaA_Z
        return deltaA_M, deltaA_Z, deltaA_total

    def _torch_direct_A_step(self, objective: str, *, eta_A: float) -> Tuple[torch.Tensor, float]:
        with torch.enable_grad():
            A_var = self.A0.detach().clone().requires_grad_(True)
            if objective == "dagma":
                loss = hldet_torch(A_var, self.barrier_s)
            elif objective == "notears":
                loss = notears_expm(A_var)
            else:
                raise ValueError(f"Unknown direct objective: {objective}")
            loss.backward()
            if A_var.grad is None:
                raise RuntimeError("autograd failed for direct A-step")
            gradA = A_var.grad.detach() * self.mask_offdiag
        deltaA = -float(eta_A) * gradA
        return deltaA, float(loss.item())


    def _make_multihop_reverse_gate_noisy_or(self, G: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detached multi-hop reverse gate for cycle_Z gradients.

        R[a,b] is a noisy-or soft reachability score from a to b using powers
        G, G^2, ..., G^K.  The edge gate is gate[u,v] = R[v,u], so an edge
        u->v is strongly penalized by the cycle head only when v can reach u.

        For this single-feedback probe, --gate-active-only is often cleaner:
        it computes the reverse evidence only on the chain+back support and
        prevents tiny off-support p_off paths from leaking into the gate.
        """
        if self.gate_K < 1:
            raise ValueError("gate_K must be >= 1.")

        eye = torch.eye(self.L, device=G.device, dtype=G.dtype)
        G0 = G.detach() * (1.0 - eye)
        if self.gate_active_only:
            G0 = G0 * self.active_mask

        not_reached = torch.ones_like(G0)
        P = G0.clone()
        for power in range(1, self.gate_K + 1):
            if self.gate_include_direct or power >= 2:
                P_clamped = P.clamp(min=0.0, max=1.0)
                not_reached = not_reached * (1.0 - P_clamped)
            P = P @ G0

        R = (1.0 - not_reached) * (1.0 - eye)
        if self.gate_eps > 0.0:
            R = R.clamp_min(self.gate_eps) * (1.0 - eye)
        gate = R.T * (1.0 - eye)

        # Optional sharpening. With product-style reverse evidence on the
        # single-feedback loop, the raw gate ratio is roughly
        # p_chain / p_back. Raising the detached gate to alpha keeps the same
        # ordering but makes the diagnostic selectivity easier to see. alpha=1
        # recovers the ordinary noisy-or reverse gate.
        if abs(self.gate_power - 1.0) > 1e-12:
            gate = gate.clamp_min(1e-300).pow(self.gate_power) * (1.0 - eye)

        if self.gate_rescale_active_mean:
            active_mean = (gate * self.active_mask).sum() / self.active_mask.sum().clamp_min(1.0)
            gate = gate / active_mean.clamp_min(1e-30)

        return gate.detach(), R.detach()

    def _wg_objective_deltaA(self, objective: str, *, eta_M: float, eta_Z: float) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.enable_grad():
            M_var = self.M0.detach().clone().requires_grad_(True)
            Z_var = self.Z0.detach().clone().requires_grad_(True)
            Wf, G, A, _, _ = self._build_WGA(M_var, Z_var)

            barrier_val = hldet_torch(A, self.barrier_s)
            cycle_val = torch.zeros((), device=self.device, dtype=self.dtype)
            gate = torch.ones_like(G).detach()
            R = torch.zeros_like(G).detach()

            if objective == "wg_backbone":
                loss = barrier_val
                loss.backward()
            elif objective in {"wg_old", "wg_smnc"}:
                if objective == "wg_old":
                    cycle_val = old_cycle_loss_from_G(self.old_solver, self.old_cfg, G)
                else:
                    cycle_val = smnc_cycle_loss_from_G(self.smnc_solver, self.smnc_cfg, G)
                loss = barrier_val + float(self.mu_cycle) * cycle_val
                loss.backward()
            elif objective == "wg_smnc_gated":
                # Main/barrier route is not gated. Only the SMNC cycle gradient
                # passing through Z is multiplied by the detached reverse-path gate.
                barrier_val.backward(retain_graph=True)
                gate, R = self._make_multihop_reverse_gate_noisy_or(G)
                handle = Z_var.register_hook(lambda grad: grad * gate)
                cycle_val = smnc_cycle_loss_from_G(self.smnc_solver, self.smnc_cfg, G)
                (float(self.mu_cycle) * cycle_val).backward()
                handle.remove()
                loss = barrier_val + float(self.mu_cycle) * cycle_val
            elif objective == "wg_smnc_gated_cycle":
                # Diagnostic-only row: isolate the gated closure-side Z route.
                # This removes the DAGMA barrier route so the figure can show
                # whether the reverse gate itself is doing what we expect.
                gate, R = self._make_multihop_reverse_gate_noisy_or(G)
                handle = Z_var.register_hook(lambda grad: grad * gate)
                cycle_val = smnc_cycle_loss_from_G(self.smnc_solver, self.smnc_cfg, G)
                loss = float(self.mu_cycle) * cycle_val
                loss.backward()
                handle.remove()
            else:
                raise ValueError(f"Unknown WG objective: {objective}")

            gM = torch.zeros_like(M_var) if M_var.grad is None else M_var.grad.detach()
            gZ = torch.zeros_like(Z_var) if Z_var.grad is None else Z_var.grad.detach()
            gM = gM * self.mask_offdiag
            gZ = gZ * self.mask_offdiag

        deltaA_M, deltaA_Z, deltaA_total = self._induced_deltaA_from_param_grads(gM, gZ, eta_M=eta_M, eta_Z=eta_Z)

        back_i, back_j = self.back_edge
        gate_chain_vals = torch.stack([gate[i, j] for (i, j) in self.chain_edges])
        aux = {
            "loss_total": float(loss.item()),
            "loss_barrier": float(barrier_val.item()),
            "loss_cycle": float(cycle_val.item()),
            "gradM_norm": float(gM.norm().item()),
            "gradZ_norm": float(gZ.norm().item()),
            "deltaA_M_absmax": float(deltaA_M.abs().max().item()),
            "deltaA_Z_absmax": float(deltaA_Z.abs().max().item()),
            "deltaA_total_absmax": float(deltaA_total.abs().max().item()),
            "gate_back": float(gate[back_i, back_j].item()),
            "gate_chain_mean": float(gate_chain_vals.mean().item()),
            "gate_selectivity": float(gate[back_i, back_j].item() / max(float(gate_chain_vals.mean().item()), 1e-30)),
            "R_forward_1_to_L": float(R[0, self.L - 1].item()) if self.L > 1 else 0.0,
            "R_back_L_to_1": float(R[self.L - 1, 0].item()) if self.L > 1 else 0.0,
        }
        return deltaA_total, aux

    def summarize_deltaA(self, deltaA: torch.Tensor) -> Dict[str, float]:
        A = self.A0
        push = torch.relu(-torch.sign(A) * deltaA) * self.active_mask
        back_i, back_j = self.back_edge
        back_push = float(push[back_i, back_j].item())
        chain_push_vals = torch.stack([push[i, j] for (i, j) in self.chain_edges])
        chain_mean_push = float(chain_push_vals.mean().item())
        active_vals = torch.stack([push[i, j] for (i, j) in self.active_edges])
        active_mean_push = float(active_vals.mean().item())
        active_max_push = float(active_vals.max().item())
        selectivity_ratio = back_push / max(chain_mean_push, 1e-18)
        return {
            "back_push": back_push,
            "chain_mean_push": chain_mean_push,
            "active_mean_push": active_mean_push,
            "active_max_push": active_max_push,
            "selectivity_ratio": selectivity_ratio,
            "deltaA_back": float(deltaA[back_i, back_j].item()),
            "deltaA_back_abs": float(abs(deltaA[back_i, back_j].item())),
        }

    def run_all_methods(self, *, eta_A: float, eta_M: float, eta_Z: float) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for method in ["wg_backbone", "wg_old", "wg_smnc", "wg_smnc_gated", "wg_smnc_gated_cycle"]:
            deltaA, aux = self._wg_objective_deltaA(method, eta_M=eta_M, eta_Z=eta_Z)
            stats = self.summarize_deltaA(deltaA)
            stats.update(aux)
            out[method] = stats
        for method in ["dagma", "notears"]:
            deltaA, loss_val = self._torch_direct_A_step(method, eta_A=eta_A)
            stats = self.summarize_deltaA(deltaA)
            stats.update({
                "loss_total": float(loss_val),
                "loss_cycle": 0.0,
                "gradM_norm": 0.0,
                "gradZ_norm": 0.0,
                "deltaA_M_absmax": 0.0,
                "deltaA_Z_absmax": 0.0,
                "deltaA_total_absmax": float(deltaA.abs().max().item()),
                "gate_back": 1.0,
                "gate_chain_mean": 1.0,
                "gate_selectivity": 1.0,
                "R_forward_1_to_L": 0.0,
                "R_back_L_to_1": 0.0,
            })
            out[method] = stats
        return out


def make_probe(
    L: int,
    *,
    p_chain: float,
    back_multiplier: float,
    p_min: float,
    p_max: float,
    **kwargs,
) -> Tuple[BackPushProbe, float]:
    p_back = min(max(float(p_chain) * float(back_multiplier), float(p_min)), float(p_max))
    probe = BackPushProbe(L, p_chain=p_chain, p_back=p_back, **kwargs)
    return probe, p_back


def plot_metric_grid(
    rows: List[Dict[str, float]],
    *,
    metric: str,
    ylabel: str,
    out_path: Path,
    back_multipliers: Sequence[float],
    p_chain: float,
    logy: bool,
    panel_width: float,
    panel_height: float,
    legend_y: float,
    legend_fontsize: float,
) -> Path:
    ncols = len(back_multipliers)
    fig, axes = plt.subplots(1, ncols, figsize=(panel_width * ncols, panel_height), sharey=False)
    if ncols == 1:
        axes = [axes]

    for ax, mult in zip(axes, back_multipliers):
        sub = [r for r in rows if abs(r["back_multiplier"] - float(mult)) < 1e-12]
        if not sub:
            continue
        xs_panel = np.array(sorted({float(r["L"]) for r in sub}), dtype=float)
        for method in METHOD_ORDER:
            sty = METHOD_STYLES[method]
            method_rows = [r for r in sub if r["method"] == method]
            method_rows.sort(key=lambda r: r["L"])
            xs = np.array([r["L"] for r in method_rows], dtype=float)
            ys = np.array([r[metric] for r in method_rows], dtype=float)
            if logy:
                ys = np.maximum(ys, 1e-18)
            ax.plot(
                xs * float(sty["x_mul"]),
                ys,
                label=str(sty["label"]),
                color=str(sty["color"]),
                marker=str(sty["marker"]),
                linestyle=sty["linestyle"],
                fillstyle=str(sty["fillstyle"]),
                linewidth=2.15,
                markersize=6.1,
                markeredgewidth=0.95,
            )
        p_back = sub[0]["p_back"]
        relation = "<" if p_back < p_chain - 1e-12 else (">" if p_back > p_chain + 1e-12 else "=")
        ax.set_title(
            rf"$p_{{\mathrm{{back}}}} {relation} p_{{\mathrm{{chain}}}}$" + f"\n({p_back:.3f} vs {p_chain:.3f})",
            fontsize=15.0,
        )
        ax.set_xlabel(r"cycle length $L$", fontsize=13.0, labelpad=1.5)
        if logy:
            ax.set_yscale("log")
        _set_log_xaxis_with_all_ticks(ax, xs_panel, labelsize=10.5)
        ax.tick_params(axis="y", labelsize=10.5, pad=1.5)
        ax.grid(True, which="major", ls="--", alpha=0.35)
        ax.grid(True, which="minor", ls=":", alpha=0.18)
    axes[0].set_ylabel(ylabel, fontsize=13.0, labelpad=2.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=min(5, len(labels)),
        frameon=False,
        fontsize=legend_fontsize,
        columnspacing=1.10,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=(0.01, 0.045, 0.995, 0.82), w_pad=1.8)
    saved_path = save_figure_atomic(fig, out_path, bbox_inches="tight")
    plt.close(fig)
    return saved_path



def save_csv(rows: List[Dict[str, float]], path: Path) -> Path:
    return save_csv_atomic(rows, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="C1b non-symmetric back-edge selectivity probe with optional multi-hop noisy-or reverse-gated SMNC cycle gradients.")
    parser.add_argument("--out-dir", type=Path, default=Path("c1b_exp"))
    parser.add_argument("--L-values", type=str, default="4,6,8,12,16,24,32")
    parser.add_argument("--p-chain", type=float, default=0.6)
    parser.add_argument("--back-multipliers", type=str, default="0.5,1.0,1.5")
    parser.add_argument("--p-min", type=float, default=1e-4)
    parser.add_argument("--p-max", type=float, default=0.95)
    parser.add_argument("--p-off", type=float, default=1e-6)
    parser.add_argument("--barrier-s", type=float, default=1.1)
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--w-bound", type=float, default=2.0)
    parser.add_argument("--target-w-active", type=float, default=1.0)
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--old-order-or-tau", type=float, default=0.1, help="kept for CLI/backward compatibility; unused by the newv2 closure heads")
    parser.add_argument("--old-tc-backend", type=str, default="floyd", choices=["auto", "floyd", "squaring"], help="kept for CLI/backward compatibility; unused by the newv2 closure heads")
    parser.add_argument("--smnc-matmul-backend", type=str, default="stable_gemm", choices=["exact", "stable_gemm", "legacy_clamp"], help="exact avoids shifted-GEMM long-path underflow; stable_gemm is faster but approximate for very weak long paths")
    parser.add_argument("--smnc-logit-clip", type=float, default=0.0, help="SMNC head logit clipping. Use 0.0 to disable; debug default 50 can create artificial cliffs for unnormalized long cycles.")
    parser.add_argument("--gate-K", type=int, default=0, help="Max reverse-path length for noisy-or gate. 0 means use L-1 separately for each probe.")
    parser.add_argument("--gate-include-direct", action=argparse.BooleanOptionalAction, default=True, help="Include length-1 reverse evidence in the noisy-or gate.")
    parser.add_argument("--gate-eps", type=float, default=0.0, help="Optional lower bound applied to non-diagonal reverse gate entries before rescaling.")
    parser.add_argument("--gate-power", type=float, default=1.0, help="Optional detached reverse-gate sharpening exponent. 1.0 gives the ordinary noisy-or gate; 2.0 makes ratios more visible.")
    parser.add_argument("--gate-active-only", action=argparse.BooleanOptionalAction, default=True, help="Compute reverse reachability only on the active chain+back support.")
    parser.add_argument("--gate-rescale-active-mean", action=argparse.BooleanOptionalAction, default=True, help="Rescale the gate so its active-edge mean is one; preserves absolute signal scale while keeping selectivity.")
    parser.add_argument("--eta-A", type=float, default=1.0)
    parser.add_argument("--eta-M", type=float, default=1.0)
    parser.add_argument("--eta-Z", type=float, default=1.0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    parser.add_argument("--panel-width", type=float, default=6.8)
    parser.add_argument("--panel-height", type=float, default=5.55)
    parser.add_argument("--legend-y", type=float, default=0.925)
    parser.add_argument("--legend-fontsize", type=float, default=12.8)
    args = parser.parse_args()

    L_values = parse_int_list(args.L_values)
    back_multipliers = parse_float_list(args.back_multipliers)
    if str(args.smnc_matmul_backend) == "exact" and max(L_values) > 32:
        print("[warning] exact backend is O(d^3) and can be very slow/memory-heavy for L > 32.", file=sys.stderr)
    device = torch.device(args.device) if args.device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    torch.set_default_dtype(dtype)

    rows: List[Dict[str, float]] = []
    for mult in back_multipliers:
        for L in L_values:
            probe, p_back = make_probe(
                int(L),
                p_chain=float(args.p_chain),
                back_multiplier=float(mult),
                p_min=float(args.p_min),
                p_max=float(args.p_max),
                p_off=float(args.p_off),
                barrier_s=float(args.barrier_s),
                tau_g=float(args.tau_g),
                w_bound=float(args.w_bound),
                target_w_active=float(args.target_w_active),
                mu_cycle=float(args.mu_cycle),
                smnc_gamma=float(args.smnc_gamma),
                smnc_tau=float(args.smnc_tau),
                smnc_scale_tau=float(args.smnc_scale_tau),
                old_order_or_tau=float(args.old_order_or_tau),
                old_tc_backend=str(args.old_tc_backend),
                smnc_matmul_backend=str(args.smnc_matmul_backend),
                smnc_logit_clip=float(args.smnc_logit_clip),
                gate_K=(int(args.gate_K) if int(args.gate_K) > 0 else max(int(L) - 1, 1)),
                gate_include_direct=bool(args.gate_include_direct),
                gate_eps=float(args.gate_eps),
                gate_power=float(args.gate_power),
                gate_active_only=bool(args.gate_active_only),
                gate_rescale_active_mean=bool(args.gate_rescale_active_mean),
                device=device,
                dtype=dtype,
            )
            res = probe.run_all_methods(eta_A=float(args.eta_A), eta_M=float(args.eta_M), eta_Z=float(args.eta_Z))
            for method in METHOD_ORDER:
                row = {
                    "L": int(L),
                    "method": method,
                    "p_chain": float(args.p_chain),
                    "p_back": float(p_back),
                    "back_multiplier": float(mult),
                    "smnc_matmul_backend": str(args.smnc_matmul_backend),
                    "smnc_logit_clip": float(args.smnc_logit_clip),
                    "gate_K": int(args.gate_K) if int(args.gate_K) > 0 else max(int(L) - 1, 1),
                    "gate_include_direct": int(bool(args.gate_include_direct)),
                    "gate_eps": float(args.gate_eps),
                    "gate_power": float(args.gate_power),
                    "gate_active_only": int(bool(args.gate_active_only)),
                    "gate_rescale_active_mean": int(bool(args.gate_rescale_active_mean)),
                    "p_off": float(args.p_off),
                    "barrier_s": float(args.barrier_s),
                    "eta_A": float(args.eta_A),
                    "eta_M": float(args.eta_M),
                    "eta_Z": float(args.eta_Z),
                }
                row.update(res[method])
                rows.append(row)

    out_dir, out_dir_warning = resolve_output_dir(args.out_dir, fallback_name="c1b_exp")
    if out_dir_warning is not None:
        print(out_dir_warning, file=sys.stderr)
    saved_csv = save_csv(rows, out_dir / "c1b_backpush_gated.csv")
    saved_selectivity = plot_metric_grid(
        rows,
        metric="selectivity_ratio",
        ylabel=r"selectivity ratio $p_{\mathrm{back}}/(\bar p_{\mathrm{chain}}+\varepsilon)$",
        out_path=out_dir / "c1b_backpush_gated_selectivity.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    saved_backedge = plot_metric_grid(
        rows,
        metric="back_push",
        ylabel=r"back-edge toward-zero push",
        out_path=out_dir / "c1b_backpush_gated_backedge.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    saved_chainmean = plot_metric_grid(
        rows,
        metric="chain_mean_push",
        ylabel=r"chain-edge mean toward-zero push",
        out_path=out_dir / "c1b_backpush_gated_chainmean.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )
    saved_gate_selectivity = plot_metric_grid(
        rows,
        metric="gate_selectivity",
        ylabel=r"reverse-gate ratio $C_{\mathrm{back}}/(\bar C_{\mathrm{chain}}+\varepsilon)$",
        out_path=out_dir / "c1b_backpush_gated_gate_ratio.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_fontsize=float(args.legend_fontsize),
    )

    print("=" * 88)
    print("Done.")
    print(f"device            : {device}")
    print(f"L values           : {L_values}")
    print(f"p_chain            : {args.p_chain}")
    print(f"back_multipliers   : {back_multipliers}")
    print(f"backend            : {args.smnc_matmul_backend}")
    print(f"smnc_logit_clip    : {args.smnc_logit_clip}")
    print(f"out_dir            : {out_dir}")
    print("saved files:")
    for saved_path in [saved_csv, saved_selectivity, saved_backedge, saved_chainmean, saved_gate_selectivity]:
        print(f"  - {saved_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
