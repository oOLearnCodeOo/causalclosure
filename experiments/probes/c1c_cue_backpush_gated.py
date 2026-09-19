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

from differentiable_order_wg_newv2_debug import DagmaTorchLinearWGNewV2, DagmaWGNewV2Config

EPS = 1e-30
NEG_INF = -1e30


def apply_paper_style() -> None:
    """Readable full-width appendix plotting defaults.

    C1c has many cue variants, so keep the legend compact but do not shrink the
    panels.  The legend remains external and close to the panels.
    """
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 12.5,
        "axes.titlesize": 14.5,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 10.8,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.8,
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
        "x_mul": 2 ** (-0.070),
    },
    "notears": {
        "label": "NOTEARS",
        "color": "C3",
        "marker": "D",
        "linestyle": ":",
        "fillstyle": "none",
        "x_mul": 2 ** (-0.054),
    },
    # "wg_old_cycle": {
    #     "label": "Legacy WG + unnorm.",
    #     "color": "#9467bd",
    #     "marker": "v",
    #     "linestyle": "--",
    #     "fillstyle": "none",
    #     "x_mul": 2 ** (-0.038),
    # },
    # "wg_old_pos": {
    #     "label": r"Legacy WG + unnorm. + $1\leadsto L$",
    #     "color": "#8c564b",
    #     "marker": "<",
    #     "linestyle": "-.",
    #     "fillstyle": "none",
    #     "x_mul": 2 ** (-0.022),
    # },
    # "wg_old_neg": {
    #     "label": r"Legacy WG + unnorm. + $L\not\leadsto 1$",
    #     "color": "#e377c2",
    #     "marker": ">",
    #     "linestyle": ":",
    #     "fillstyle": "none",
    #     "x_mul": 2 ** (-0.006),
    # },
    # "wg_old_both": {
    #     "label": "Legacy WG + unnorm. + both",
    #     "color": "#7f7f7f",
    #     "marker": "P",
    #     "linestyle": (0, (5, 2)),
    #     "fillstyle": "none",
    #     "x_mul": 2 ** (0.010),
    # },
    "wg_smnc_cycle": {
        "label": "bounded WG + SMNC",
        "color": "C2",
        "marker": "^",
        "linestyle": "--",
        "fillstyle": "none",
        "x_mul": 2 ** (0.026),
    },
    "wg_smnc_pos": {
        "label": r"bounded WG + SMNC + $1\leadsto L$",
        "color": "#17becf",
        "marker": "*",
        "linestyle": "-.",
        "fillstyle": "none",
        "x_mul": 2 ** (0.042),
    },
    "wg_smnc_neg": {
        "label": r"bounded WG + SMNC + $L\not\leadsto 1$",
        "color": "#2ca02c",
        "marker": "X",
        "linestyle": ":",
        "fillstyle": "none",
        "x_mul": 2 ** (0.058),
    },
    "wg_smnc_both": {
        "label": "bounded WG + SMNC + both",
        "color": "#bcbd22",
        "marker": "h",
        "linestyle": (0, (3, 1, 1, 1)),
        "fillstyle": "none",
        "x_mul": 2 ** (0.074),
    },
    "wg_smnc_cycle_gated": {
        "label": "bounded WG + gated SMNC",
        "color": "#2ca02c",
        "marker": "P",
        "linestyle": "--",
        "fillstyle": "none",
        "x_mul": 2 ** (0.090),
    },
    "wg_smnc_pos_gated": {
        "label": r"bounded WG + gated SMNC + $1\leadsto L$",
        "color": "#1f9d55",
        "marker": "p",
        "linestyle": "-.",
        "fillstyle": "none",
        "x_mul": 2 ** (0.106),
    },
    "wg_smnc_neg_gated": {
        "label": r"bounded WG + gated SMNC + $L\not\leadsto 1$",
        "color": "#006d2c",
        "marker": "X",
        "linestyle": ":",
        "fillstyle": "none",
        "x_mul": 2 ** (0.122),
    },
    "wg_smnc_both_gated": {
        "label": "bounded WG + gated SMNC + both",
        "color": "#238b45",
        "marker": "H",
        "linestyle": (0, (3, 1, 1, 1)),
        "fillstyle": "none",
        "x_mul": 2 ** (0.138),
    },
}
METHOD_ORDER = list(METHOD_STYLES.keys())
# OLD_VARIANTS = ["wg_old_cycle", "wg_old_pos", "wg_old_neg", "wg_old_both"]
SMNC_BASE_VARIANTS = ["wg_smnc_cycle", "wg_smnc_pos", "wg_smnc_neg", "wg_smnc_both"]
SMNC_GATED_VARIANTS = [f"{name}_gated" for name in SMNC_BASE_VARIANTS]
SMNC_VARIANTS = SMNC_BASE_VARIANTS + SMNC_GATED_VARIANTS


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

    preferred = [
        "L", "L1", "L2", "rho_dom", "rho_weak", "rho_weak_over_dom",
        "p_chain", "p_back", "back_multiplier", "method",
        "back_push", "chain_mean_push", "selectivity", "active_mean_push",
        "q1", "q2", "mask_ratio", "weak_total",
        "gate_back", "gate_chain_mean", "gate_selectivity",
        "gate_dom_mean", "gate_weak_mean", "gate_weak_over_dom",
        "R_forward_1_to_L", "R_back_L_to_1",
        "loss_total", "loss_barrier", "loss_cycle", "loss_rel",
        "gradM_norm", "gradZ_norm",
        "deltaA_M_absmax", "deltaA_Z_absmax", "deltaA_total_absmax",
    ]
    all_keys = set()
    for row in rows:
        all_keys.update(row.keys())

    fieldnames = [k for k in preferred if k in all_keys]
    seen = set(fieldnames)
    fieldnames.extend(sorted(k for k in all_keys if k not in seen))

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


def _set_log_xaxis_with_all_ticks(ax, xs: np.ndarray, *, labelsize: int = 13) -> None:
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


class CueBackPushProbe:
    """
    Non-symmetric single-feedback probe with BCE reachability cues.

    Graph:
        1 -> 2 -> ... -> L
        L -> 1  (unique feedback edge)
    """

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
        mu_rel: float,
        smnc_gamma: float,
        smnc_tau: float,
        smnc_scale_tau: float,
        old_order_or_tau: float,
        old_tc_backend: str,
        smnc_matmul_backend: str,
        smnc_logit_clip: float,
        gate_power: float,
        gate_include_direct: bool,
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
        self.mu_rel = float(mu_rel)
        self.smnc_matmul_backend = str(smnc_matmul_backend)
        self.smnc_logit_clip = float(smnc_logit_clip)
        self.gate_power = float(gate_power)
        self.gate_include_direct = bool(gate_include_direct)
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
            raise ValueError("Need barrier_s > max_active_A^2 so the toy stays in the DAGMA domain.")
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

        # Preserve the original variant keys / output format, but route both closure
        # families through newv2_debug with the stable GEMM backend.
        #   old variants  -> selectable backend + cycle_head="unnorm"
        #   smnc variants -> selectable backend + cycle_head="smnc_final"
        self.old_solver = DagmaTorchLinearWGNewV2(self.L, work_device=self.device, dtype=self.dtype, verbose=False)
        self.old_cfg = DagmaWGNewV2Config(
            mu_rel=1.0,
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
            mu_rel=1.0,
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
        self.R0_smnc = self._smnc_relation_prob(self.G0)
        self.R0_old = self._old_relation_prob(self.G0)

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

    def _build_WGA(self, M: torch.Tensor, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tanh_M = torch.tanh(M)
        Wf = self.w_bound * tanh_M * self.mask_offdiag
        dWf_dM = self.w_bound * (1.0 - tanh_M * tanh_M) * self.mask_offdiag
        G = torch.sigmoid(Z / self.tau_g) * self.mask_offdiag
        dG_dZ = (G * (1.0 - G) / self.tau_g) * self.mask_offdiag
        A = (Wf * G) * self.mask_offdiag
        return Wf, G, A, dWf_dM, dG_dZ

    def _newv2_selected_logit_and_prob(
        self,
        solver: DagmaTorchLinearWGNewV2,
        cfg: DagmaWGNewV2Config,
        G: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the selected debug-head logit/probability for cue and cycle probes."""
        logG = torch.where(G > 0, torch.log(G.clamp_min(EPS)), torch.full_like(G, NEG_INF))
        logG = logG.masked_fill(solver.eye_bool.to(device=G.device), NEG_INF)
        raw_scale_scores = solver._smnc_scale_scores_from_logG(logG, cfg, normalize=False)
        scale_scores = solver._normalize_raw_scale_scores(raw_scale_scores, cfg)
        S = solver._cycle_logit_from_scores(logG, scale_scores, cfg, raw_scale_scores=raw_scale_scores)
        R = torch.sigmoid(S)
        return S, R

    def _old_logit_and_prob(self, G: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._newv2_selected_logit_and_prob(self.old_solver, self.old_cfg, G)

    def _old_relation_prob(self, G: torch.Tensor) -> torch.Tensor:
        _, R = self._old_logit_and_prob(G)
        return R.detach()

    def _old_cycle_loss_from_G(self, G: torch.Tensor) -> torch.Tensor:
        S, _ = self._old_logit_and_prob(G)
        return self.old_solver._cycle_loss_from_logit(S, self.old_cfg)

    def _old_cue_bce_loss(self, S: torch.Tensor, variant: str) -> torch.Tensor:
        # Despite the historical "old" name, S is a selected newv2 debug logit:
        # selected backend + cycle_head="unnorm".
        pos_pair = (0, self.L - 1)
        neg_pair = (self.L - 1, 0)
        loss = torch.zeros((), device=S.device, dtype=S.dtype)
        if variant in {"wg_old_pos", "wg_old_both"}:
            loss = loss + F.softplus(-S[pos_pair])
        if variant in {"wg_old_neg", "wg_old_both"}:
            loss = loss + F.softplus(S[neg_pair])
        return loss

    def _smnc_relation_logit_and_prob(self, G: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._newv2_selected_logit_and_prob(self.smnc_solver, self.smnc_cfg, G)

    def _smnc_relation_prob(self, G: torch.Tensor) -> torch.Tensor:
        _, R = self._smnc_relation_logit_and_prob(G)
        return R.detach()

    def _smnc_cycle_loss_from_G(self, G: torch.Tensor) -> torch.Tensor:
        S, _ = self._smnc_relation_logit_and_prob(G)
        return self.smnc_solver._cycle_loss_from_logit(S, self.smnc_cfg)

    def _smnc_cue_bce_loss(self, S: torch.Tensor, variant: str) -> torch.Tensor:
        # S is the selected newv2 debug logit: selected backend + cycle_head="smnc_final".
        base_variant = self._base_variant(variant)
        pos_pair = (0, self.L - 1)
        neg_pair = (self.L - 1, 0)
        loss = torch.zeros((), device=S.device, dtype=S.dtype)
        if base_variant in {"wg_smnc_pos", "wg_smnc_both"}:
            loss = loss + F.softplus(-S[pos_pair])
        if base_variant in {"wg_smnc_neg", "wg_smnc_both"}:
            loss = loss + F.softplus(S[neg_pair])
        return loss

    @staticmethod
    def _base_variant(variant: str) -> str:
        return variant[:-6] if variant.endswith("_gated") else variant

    @staticmethod
    def _is_gated_variant(variant: str) -> bool:
        return variant.endswith("_gated")

    def _make_multihop_reverse_gate_noisy_or(self, G: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detached reverse-reachability gate C_uv = R_vu on the active support.

        The gate is used only as a hook on the cycle-loss Z-gradient. Barrier and
        cue gradients are deliberately left ungated.
        """
        d = int(G.shape[0])
        eye = torch.eye(d, device=G.device, dtype=G.dtype)
        G0 = G.detach().clamp(min=0.0, max=1.0) * self.active_mask * (1.0 - eye)
        K = max(1, int(self.L) - 1)
        not_reached = torch.ones_like(G0)
        P = G0.clone()
        for power_idx in range(1, K + 1):
            if self.gate_include_direct or power_idx >= 2:
                P_clamped = P.clamp(min=0.0, max=1.0)
                not_reached = not_reached * (1.0 - P_clamped)
            if power_idx != K:
                P = P @ G0
        R = (1.0 - not_reached) * (1.0 - eye)
        gate = R.T * (1.0 - eye)
        if self.gate_power != 1.0:
            gate = gate.clamp_min(0.0).pow(float(self.gate_power))
        if self.gate_rescale_active_mean:
            active = self.active_mask.to(dtype=torch.bool)
            if bool(active.any().item()):
                gate = gate / gate[active].mean().clamp_min(1e-300)
        return gate.detach(), R.detach()

    def _induced_deltaA_from_param_grads(self, gM: torch.Tensor, gZ: torch.Tensor, *, eta_M: float, eta_Z: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        deltaA_M = -float(eta_M) * (self.dWf_dM0 * gM) * self.G0
        deltaA_Z = -float(eta_Z) * self.Wf0 * self.dG_dZ0 * gZ
        deltaA_total = deltaA_M + deltaA_Z
        return deltaA_M, deltaA_Z, deltaA_total

    def _wg_objective_deltaA(self, variant: str, *, eta_M: float, eta_Z: float) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.enable_grad():
            M_var = self.M0.detach().clone().requires_grad_(True)
            Z_var = self.Z0.detach().clone().requires_grad_(True)
            Wf, G, A, _, _ = self._build_WGA(M_var, Z_var)
            barrier = hldet_torch(A, self.barrier_s)
            cyc = torch.zeros((), device=self.device, dtype=self.dtype)
            rel = torch.zeros((), device=self.device, dtype=self.dtype)
            R_old_new = None
            R_smnc_new = None

            gate_used = torch.full_like(self.A0, float("nan"))
            R_gate = torch.full_like(self.A0, float("nan"))
            if variant == "wg_backbone":
                loss = barrier
                loss.backward()
            # elif variant in OLD_VARIANTS:
            #     S_old, R_old = self._old_logit_and_prob(G)
            #     cyc = self.old_solver._cycle_loss_from_logit(S_old, self.old_cfg)
            #     rel = self._old_cue_bce_loss(S_old, variant)
            #     loss = barrier + float(self.mu_cycle) * cyc + float(self.mu_rel) * rel
            #     R_old_new = R_old
            elif variant in SMNC_VARIANTS:
                S_all, R_smnc = self._smnc_relation_logit_and_prob(G)
                cyc = self.smnc_solver._cycle_loss_from_logit(S_all, self.smnc_cfg)
                rel = self._smnc_cue_bce_loss(S_all, variant)
                loss = barrier + float(self.mu_cycle) * cyc + float(self.mu_rel) * rel
                R_smnc_new = R_smnc
                if self._is_gated_variant(variant):
                    barrier.backward(retain_graph=True)
                    gate_used, R_gate = self._make_multihop_reverse_gate_noisy_or(G)
                    handle = Z_var.register_hook(lambda grad: grad * gate_used)
                    (float(self.mu_cycle) * cyc).backward(retain_graph=True)
                    handle.remove()
                    if float(self.mu_rel) != 0.0 and bool(rel.requires_grad):
                        (float(self.mu_rel) * rel).backward()
                else:
                    loss.backward()
            else:
                raise ValueError(f"Unknown WG variant: {variant}")

            if M_var.grad is None or Z_var.grad is None:
                raise RuntimeError("autograd failed for WG cue objective")
            gM = M_var.grad.detach() * self.mask_offdiag
            gZ = Z_var.grad.detach() * self.mask_offdiag

            with torch.no_grad():
                M_new = self.M0 - float(eta_M) * gM
                Z_new = self.Z0 - float(eta_Z) * gZ
                _, G_new, _, _, _ = self._build_WGA(M_new, Z_new)
                # if variant in OLD_VARIANTS:
                #     R_new = self._old_relation_prob(G_new)
                #     R_old0 = self.R0_old
                if variant in SMNC_VARIANTS:
                    R_new = self._smnc_relation_prob(G_new)
                    R_old0 = self.R0_smnc
                else:
                    R_new = torch.full_like(self.A0, float("nan"))
                    R_old0 = torch.full_like(self.A0, float("nan"))

        deltaA_M, deltaA_Z, deltaA_total = self._induced_deltaA_from_param_grads(gM, gZ, eta_M=eta_M, eta_Z=eta_Z)
        aux = {
            "loss_total": float(loss.item()),
            "loss_cycle": float(cyc.item()),
            "loss_rel": float(rel.item()),
            "gradM_norm": float(gM.norm().item()),
            "gradZ_norm": float(gZ.norm().item()),
            "deltaA_M_absmax": float(deltaA_M.abs().max().item()),
            "deltaA_Z_absmax": float(deltaA_Z.abs().max().item()),
            "deltaA_total_absmax": float(deltaA_total.abs().max().item()),
            "R_1L_old": float(R_old0[0, self.L - 1].item()) if torch.isfinite(R_old0[0, self.L - 1]) else float("nan"),
            "R_1L_new": float(R_new[0, self.L - 1].item()) if torch.isfinite(R_new[0, self.L - 1]) else float("nan"),
            "R_L1_old": float(R_old0[self.L - 1, 0].item()) if torch.isfinite(R_old0[self.L - 1, 0]) else float("nan"),
            "R_L1_new": float(R_new[self.L - 1, 0].item()) if torch.isfinite(R_new[self.L - 1, 0]) else float("nan"),
            "delta_R_pos": float((R_new[0, self.L - 1] - R_old0[0, self.L - 1]).item()) if torch.isfinite(R_new[0, self.L - 1]) else float("nan"),
            "delta_R_neg": float((R_old0[self.L - 1, 0] - R_new[self.L - 1, 0]).item()) if torch.isfinite(R_new[self.L - 1, 0]) else float("nan"),
            "gate_power": float(self.gate_power),
            "gate_include_direct": float(self.gate_include_direct),
            "gate_rescale_active_mean": float(self.gate_rescale_active_mean),
            "gate_back": float(gate_used[self.L - 1, 0].item()) if torch.isfinite(gate_used[self.L - 1, 0]) else float("nan"),
            "gate_chain_mean": float(torch.stack([gate_used[i, j] for (i, j) in self.chain_edges]).mean().item()) if torch.isfinite(gate_used[self.L - 1, 0]) else float("nan"),
            "gate_selectivity": float(gate_used[self.L - 1, 0].item() / max(float(torch.stack([gate_used[i, j] for (i, j) in self.chain_edges]).mean().item()), 1e-300)) if torch.isfinite(gate_used[self.L - 1, 0]) else float("nan"),
        }
        return deltaA_total, aux

    def _direct_A_step(self, objective: str, *, eta_A: float) -> Tuple[torch.Tensor, Dict[str, float]]:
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
                raise RuntimeError("autograd failed for direct A objective")
            gradA = A_var.grad.detach() * self.mask_offdiag
        deltaA = -float(eta_A) * gradA
        aux = {
            "loss_total": float(loss.item()),
            "loss_cycle": 0.0,
            "loss_rel": 0.0,
            "gradM_norm": 0.0,
            "gradZ_norm": 0.0,
            "deltaA_M_absmax": 0.0,
            "deltaA_Z_absmax": 0.0,
            "deltaA_total_absmax": float(deltaA.abs().max().item()),
            "R_1L_old": float("nan"),
            "R_1L_new": float("nan"),
            "R_L1_old": float("nan"),
            "R_L1_new": float("nan"),
            "delta_R_pos": float("nan"),
            "delta_R_neg": float("nan"),
        }
        return deltaA, aux

    def summarize_deltaA(self, deltaA: torch.Tensor) -> Dict[str, float]:
        A = self.A0
        signA = torch.sign(A)

        # Toward-zero push: positive only when the update reduces an active edge magnitude.
        push_zero = torch.relu(-signA * deltaA) * self.active_mask

        # Toward-one / edge-strengthening push: positive only when the update increases
        # an active edge magnitude. This is the complementary diagnostic for cases where
        # chain_mean_push becomes zero because the cue is protecting/strengthening the chain.
        push_one = torch.relu(signA * deltaA) * self.active_mask

        back_i, back_j = self.back_edge
        back_push = float(push_zero[back_i, back_j].item())

        chain_push_vals = torch.stack([push_zero[i, j] for (i, j) in self.chain_edges])
        chain_toward_one_vals = torch.stack([push_one[i, j] for (i, j) in self.chain_edges])
        chain_deltaA_vals = torch.stack([deltaA[i, j] for (i, j) in self.chain_edges])
        chain_signed_strength_vals = torch.stack([signA[i, j] * deltaA[i, j] for (i, j) in self.chain_edges])

        chain_mean_push = float(chain_push_vals.mean().item())
        chain_toward_one_push = float(chain_toward_one_vals.mean().item())
        chain_signed_mean_deltaA = float(chain_deltaA_vals.mean().item())
        chain_signed_mean_strength_delta = float(chain_signed_strength_vals.mean().item())

        active_vals = torch.stack([push_zero[i, j] for (i, j) in self.active_edges])
        active_mean_push = float(active_vals.mean().item())
        active_max_push = float(active_vals.max().item())
        selectivity_ratio = back_push / max(chain_mean_push, 1e-18)
        return {
            "back_push": back_push,
            "chain_mean_push": chain_mean_push,
            "chain_toward_one_push": chain_toward_one_push,
            "chain_signed_mean_deltaA": chain_signed_mean_deltaA,
            "chain_signed_mean_strength_delta": chain_signed_mean_strength_delta,
            "active_mean_push": active_mean_push,
            "active_max_push": active_max_push,
            "selectivity_ratio": selectivity_ratio,
            "deltaA_back": float(deltaA[back_i, back_j].item()),
            "deltaA_back_abs": float(abs(deltaA[back_i, back_j].item())),
        }

    def run_all_methods(self, *, eta_A: float, eta_M: float, eta_Z: float) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for variant in ["dagma", "notears"]:
            deltaA, aux = self._direct_A_step(variant, eta_A=eta_A)
            stats = self.summarize_deltaA(deltaA)
            stats.update(aux)
            out[variant] = stats
        # for variant in ["wg_backbone", *OLD_VARIANTS, *SMNC_VARIANTS]:
        #     deltaA, aux = self._wg_objective_deltaA(variant, eta_M=eta_M, eta_Z=eta_Z)
        #     stats = self.summarize_deltaA(deltaA)
        #     stats.update(aux)
        #     out[variant] = stats
        for variant in ["wg_backbone", *SMNC_VARIANTS]:
            deltaA, aux = self._wg_objective_deltaA(variant, eta_M=eta_M, eta_Z=eta_Z)
            stats = self.summarize_deltaA(deltaA)
            stats.update(aux)
            out[variant] = stats
        return out


def make_probe(
    L: int,
    *,
    p_chain: float,
    back_multiplier: float,
    p_min: float,
    p_max: float,
    **kwargs,
) -> Tuple[CueBackPushProbe, float]:
    p_back = min(max(float(p_chain) * float(back_multiplier), float(p_min)), float(p_max))
    probe = CueBackPushProbe(L, p_chain=p_chain, p_back=p_back, **kwargs)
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
    legend_ncol: int,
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
                linewidth=1.95,
                markersize=5.8,
                markeredgewidth=0.90,
            )
        p_back = sub[0]["p_back"]
        relation = "<" if p_back < p_chain - 1e-12 else (">" if p_back > p_chain + 1e-12 else "=")
        ax.set_title(
            rf"$p_{{\mathrm{{back}}}} {relation} p_{{\mathrm{{chain}}}}$" + f"\n({p_back:.3f} vs {p_chain:.3f})",
            fontsize=14.5,
        )
        ax.set_xlabel(r"cycle length $L$", fontsize=13.0, labelpad=1.5)
        if logy:
            ax.set_yscale("log")
        else:
            ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.45, zorder=0)
        _set_log_xaxis_with_all_ticks(ax, xs_panel, labelsize=10.0)
        ax.tick_params(axis="y", labelsize=10.0, pad=1.5)
        ax.grid(True, which="major", ls="--", alpha=0.35)
        ax.grid(True, which="minor", ls=":", alpha=0.18)
    axes[0].set_ylabel(ylabel, fontsize=13.0, labelpad=2.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=min(legend_ncol, len(labels)),
        frameon=False,
        fontsize=legend_fontsize,
        columnspacing=0.86,
        handletextpad=0.38,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=(0.01, 0.045, 0.995, 0.76), w_pad=1.8)
    saved_path = save_figure_atomic(fig, out_path, bbox_inches="tight")
    plt.close(fig)
    return saved_path


def save_csv(rows: List[Dict[str, float]], path: Path) -> Path:
    return save_csv_atomic(rows, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="C1c cue-augmented single-feedback selectivity probe using newv2_debug {stable_gemm, exact} + {smnc_final, unnorm} closure heads.")
    parser.add_argument("--out-dir", type=Path, default=Path("c1c_exp_gated"))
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
    parser.add_argument("--mu-rel", type=float, default=1.0)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--old-order-or-tau", type=float, default=0.1, help="kept for CLI/backward compatibility; unused by the newv2 closure heads")
    parser.add_argument("--old-tc-backend", type=str, default="floyd", choices=["auto", "floyd", "squaring"], help="kept for CLI/backward compatibility; unused by the newv2 closure heads")
    parser.add_argument("--smnc-matmul-backend", type=str, default="stable_gemm", choices=["exact", "stable_gemm", "legacy_clamp"], help="exact avoids shifted-GEMM long-path underflow; stable_gemm is faster but approximate for very weak long paths")
    parser.add_argument("--smnc-logit-clip", type=float, default=0.0, help="SMNC head logit clipping. Use 0.0 to disable; debug default 50 can create artificial cliffs for unnormalized long cycles.")
    parser.add_argument("--gate-power", type=float, default=1.0, help="Power used to sharpen the detached reverse-reachability gate.")
    parser.add_argument("--gate-include-direct", action=argparse.BooleanOptionalAction, default=True, help="Include direct paths in the noisy-or reverse gate.")
    parser.add_argument("--gate-rescale-active-mean", action=argparse.BooleanOptionalAction, default=True, help="Rescale the detached gate so its active-edge mean is one for each setting.")
    parser.add_argument("--eta-A", type=float, default=1.0)
    parser.add_argument("--eta-M", type=float, default=1.0)
    parser.add_argument("--eta-Z", type=float, default=1.0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    parser.add_argument("--panel-width", type=float, default=6.8)
    parser.add_argument("--panel-height", type=float, default=5.55)
    parser.add_argument("--legend-y", type=float, default=0.965)
    parser.add_argument("--legend-ncol", type=int, default=5)
    parser.add_argument("--legend-fontsize", type=float, default=10.8)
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
                mu_rel=float(args.mu_rel),
                smnc_gamma=float(args.smnc_gamma),
                smnc_tau=float(args.smnc_tau),
                smnc_scale_tau=float(args.smnc_scale_tau),
                old_order_or_tau=float(args.old_order_or_tau),
                old_tc_backend=str(args.old_tc_backend),
                smnc_matmul_backend=str(args.smnc_matmul_backend),
                smnc_logit_clip=float(args.smnc_logit_clip),
                gate_power=float(args.gate_power),
                gate_include_direct=bool(args.gate_include_direct),
                gate_rescale_active_mean=bool(args.gate_rescale_active_mean),
                device=device,
                dtype=dtype,
            )
            res = probe.run_all_methods(
                eta_A=float(args.eta_A),
                eta_M=float(args.eta_M),
                eta_Z=float(args.eta_Z),
            )
            for method in METHOD_ORDER:
                row = {
                    "L": int(L),
                    "method": method,
                    "p_chain": float(args.p_chain),
                    "p_back": float(p_back),
                    "back_multiplier": float(mult),
                    "smnc_matmul_backend": str(args.smnc_matmul_backend),
                    "smnc_logit_clip": float(args.smnc_logit_clip),
                    "p_off": float(args.p_off),
                    "barrier_s": float(args.barrier_s),
                    "eta_A": float(args.eta_A),
                    "eta_M": float(args.eta_M),
                    "eta_Z": float(args.eta_Z),
                    "mu_cycle": float(args.mu_cycle),
                    "mu_rel": float(args.mu_rel),
                    "gate_power": float(args.gate_power),
                    "gate_include_direct": float(bool(args.gate_include_direct)),
                    "gate_rescale_active_mean": float(bool(args.gate_rescale_active_mean)),
                }
                row.update(res[method])
                rows.append(row)

    out_dir, out_dir_warning = resolve_output_dir(args.out_dir, fallback_name="c1c_exp_gated")
    if out_dir_warning is not None:
        print(out_dir_warning, file=sys.stderr)
    saved_csv = save_csv(rows, out_dir / "c1c_cue_backpush_gated.csv")
    saved_backedge = plot_metric_grid(
        rows,
        metric="back_push",
        ylabel=r"back-edge toward-zero push",
        out_path=out_dir / "c1c_cue_backpush_backedge_gated.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_ncol=int(args.legend_ncol),
        legend_fontsize=float(args.legend_fontsize),
    )
    saved_chainmean = plot_metric_grid(
        rows,
        metric="chain_mean_push",
        ylabel=r"chain-edge mean toward-zero push",
        out_path=out_dir / "c1c_cue_backpush_chainmean_gated.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_ncol=int(args.legend_ncol),
        legend_fontsize=float(args.legend_fontsize),
    )
    saved_selectivity = plot_metric_grid(
        rows,
        metric="selectivity_ratio",
        ylabel=r"selectivity ratio $p_{\mathrm{back}}^{\downarrow}/(\bar p_{\mathrm{chain}}^{\downarrow}+\varepsilon)$",
        out_path=out_dir / "c1c_cue_backpush_selectivity_gated.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_ncol=int(args.legend_ncol),
        legend_fontsize=float(args.legend_fontsize),
    )
    saved_chain_signed = plot_metric_grid(
        rows,
        metric="chain_signed_mean_deltaA",
        ylabel=r"chain-edge signed mean $\Delta A$",
        out_path=out_dir / "c1c_cue_backpush_chain_signed_deltaA_gated.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=False,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_ncol=int(args.legend_ncol),
        legend_fontsize=float(args.legend_fontsize),
    )
    saved_chain_toward_one = plot_metric_grid(
        rows,
        metric="chain_toward_one_push",
        ylabel=r"chain-edge mean toward-one push",
        out_path=out_dir / "c1c_cue_backpush_chain_toward_one_gated.pdf",
        back_multipliers=back_multipliers,
        p_chain=float(args.p_chain),
        logy=True,
        panel_width=float(args.panel_width),
        panel_height=float(args.panel_height),
        legend_y=float(args.legend_y),
        legend_ncol=int(args.legend_ncol),
        legend_fontsize=float(args.legend_fontsize),
    )

    print("=" * 88)
    print("Done.")
    print(f"device            : {device}")
    print(f"L values          : {L_values}")
    print(f"p_chain           : {args.p_chain}")
    print(f"back_multipliers  : {back_multipliers}")
    print(f"backend           : {args.smnc_matmul_backend}")
    print(f"smnc_logit_clip   : {args.smnc_logit_clip}")
    print(f"out_dir           : {out_dir}")
    print("saved files:")
    for saved_path in [saved_csv, saved_backedge, saved_chainmean, saved_selectivity, saved_chain_signed, saved_chain_toward_one]:
        print(f"  - {saved_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
