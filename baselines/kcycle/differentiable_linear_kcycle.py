# dagma_wg_linear.py
#
# Linear Gaussian SEM DAG learning via a DAGMA(l2)-style barrier, with optional W/G
# factorization and differentiable reachability supervision.
#
# + Added: k-truncated cycle loss (KCYCLE)
#   - Computes k-truncated reachability:
#         T_k = P ⊕ P^{⊗2} ⊕ ... ⊕ P^{⊗k}
#     under the log-sum-exp semiring (log-domain), then penalizes diag(T_k).
#   - You can set mu_cycle=0 to disable full-closure cycle loss and only use KCYCLE.
#
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union, Literal

import numpy as np
import torch
import torch.nn.functional as F

NEG_INF = -1e30

# =========================
# Config
# =========================
@dataclass
class DagmaWGConfig:
    # ===== DAGMA outer loop =====
    T: int = 5
    mu_init: float = 1.0
    mu_factor: float = 0.1
    s: Union[List[float], float] = (1.0, 0.9, 0.8, 0.7, 0.6)

    # ===== where to apply DAGMA barrier =====
    barrier_on: Literal["A", "G"] = "A"     # "A" = original, "G" = Scheme-A

    # ===== optional numeric rescaling for cov (GLOBAL SCALAR) =====
    cov_scale: bool = False
    cov_scale_mode: Literal["mean_diag", "trace"] = "mean_diag"
    cov_scale_eps: float = 1e-12

    # ===== inner loop =====
    warm_iter: int = 30000
    max_iter: int = 60000
    lr: float = 1e-2
    checkpoint: int = 1000
    tol: float = 1e-6

    # ===== penalties =====
    lambda1: float = 0.01
    w_threshold: float = 0.1

    # ===== Adam (DAGMA) =====
    beta_1: float = 0.99
    beta_2: float = 0.999
    adam_eps: float = 1e-8

    # ===== retry strategy =====
    s_increase: float = 0.1
    lr_shrink: float = 0.5
    max_retry: int = 30

    # ===== domain/backtrack =====
    inv_neg_tol: float = 0.0
    lr_min: float = 1e-16

    # ===== W/G options =====
    use_gate: bool = True
    tau_g: float = 1.0
    z_diag: float = -20.0
    z_init_offdiag: float = -5.0   # important for barrier_on="G"

    weight_bounded: bool = False
    w_max: float = 5.0

    # Optional extra regularizers (these live inside "mu * (...)")
    lambda_g: float = 0.0
    lambda_w2: float = 0.0

    # ===== ORDER options (use mu_order schedule, NOT lambda_order) =====
    mu_order: float = 0.0
    mu_order_factor: float = 1.0
    order_every: int = 1
    order_edge_source: Literal["G", "A"] = "G"
    order_or_tau: float = 0.1
    order_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    order_eps_bce: float = 1e-4
    order_balance: bool = True

    # Maximum path length for ORDER reachability.
    # If None, defaults to kcycle_k (typically set in the run script).
    korder_k: Optional[int] = None

    # ===== CYCLE options (closure-based, uses mu_cycle schedule) =====
    mu_cycle: float = 0.0
    mu_cycle_factor: float = 1.0
    cycle_every: int = 1
    cycle_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    cycle_eps_bce: float = 1e-4

    # ===== KCYCLE options (k-truncated closure for cycles; uses mu_kcycle schedule) =====
    # Computes k-truncated reachability:
    #   T_k = G ⊕ G^{⊗2} ⊕ ... ⊕ G^{⊗k}   (log-domain, log-sum-exp semiring)
    # and penalizes diag(T_k). This is a k-limited alternative to full transitive closure.
    mu_kcycle: float = 0.0
    mu_kcycle_factor: float = 1.0
    kcycle_every: int = 1
    kcycle_k: int = 2

    # ===== shared =====
    clip_logt: bool = True

    # ===== ORDER cache =====
    order_cache: bool = True
    order_cache_drop_raw: bool = True

    # ===== SPEED knobs for ORDER/CYCLE =====
    order_dtype: Literal["float32", "float64"] = "float32"

    # transitive closure backend:
    tc_backend: Literal["floyd", "squaring", "auto"] = "auto"
    tc_auto_threshold: int = 64

    # reduce checkpoint extra compute (order/cycle forward for logging)
    log_order_in_checkpoint: bool = True

    verbose: bool = True

    # ===== diagnostics (optional; no effect on optimization) =====
    diag_order_stats: bool = False
    diag_reach_stats: bool = False
    diag_reach_thresh: float = 0.99
    diag_grad_conflict: bool = False
    diag_grad_conflict_every: int = 200


class DagmaTorchLinearWGFaithfulFast:
    """
    DAGMA(l2) faithful backbone + W/G separation:
        A = W ∘ G   (if use_gate=True)
        A = W       (if use_gate=False)

    + ORDER supervision via differentiable reachability closure (soft semiring closure)
    + optional CYCLE loss on diag(T) of closure
    + optional KCYCLE loss on diag(T_k) of k-truncated reachability (paths of length 1..k)

    Scheme-A supported:
      - cfg.barrier_on="G": DAGMA barrier h(.) applied to G (structure) instead of A.
        Data loss + L1 stay on A.
    """

    def __init__(self, d: int, work_device: torch.device, dtype: torch.dtype = torch.float64, verbose: bool = True):
        self.d = int(d)
        self.work_device = work_device
        self.dtype = dtype
        self.vprint = print if verbose else (lambda *a, **k: None)

        self.I = torch.eye(self.d, device=self.work_device, dtype=self.dtype)
        self.mask_offdiag = (torch.ones((self.d, self.d), device=self.work_device, dtype=self.dtype) - self.I)
        self.eye_bool = torch.eye(self.d, device=self.work_device, dtype=torch.bool)

        self.cov: Optional[torch.Tensor] = None
        self._cov_scale_factor: float = 1.0

        # order supervision cache
        self.order_O: Optional[torch.Tensor] = None
        self.order_M: Optional[torch.Tensor] = None
        self._ord_s: Optional[torch.Tensor] = None
        self._ord_n: Optional[torch.Tensor] = None
        self._ord_denom: Optional[torch.Tensor] = None
        self._ord_pos_weight: Optional[torch.Tensor] = None

        self.A_est: Optional[torch.Tensor] = None
        self.W_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None

        self.mask_offdiag_f32 = self.mask_offdiag.to(torch.float32)

    # -------------------------
    # order dtype
    # -------------------------
    def _get_order_dtype(self, cfg: DagmaWGConfig) -> torch.dtype:
        return torch.float32 if cfg.order_dtype == "float32" else self.dtype

    # -------------------------
    # order supervision cache
    # -------------------------
    def _has_order_supervision(self) -> bool:
        if self._ord_denom is not None and float(self._ord_denom.item()) >= 1.0:
            return True
        if self.order_O is not None and self.order_M is not None:
            return True
        return False

    def clear_order_supervision(self) -> None:
        self.order_O = None
        self.order_M = None
        self._ord_s = None
        self._ord_n = None
        self._ord_denom = None
        self._ord_pos_weight = None

    @torch.no_grad()
    def prepare_order_stats(self, G_obs: torch.Tensor, Mask: torch.Tensor) -> None:
        device = self.work_device
        y = G_obs.to(device=device, dtype=self.dtype)
        m = (Mask.to(device=device) > 0).to(dtype=self.dtype)

        if y.dim() == 2:
            y = y.unsqueeze(0)
        if m.dim() == 2:
            m = m.unsqueeze(0)

        # ORDER ignores diag
        y = y.masked_fill(self.eye_bool, 0.0)
        m = m.masked_fill(self.eye_bool, 0.0)

        n_ij = m.sum(dim=0)
        s_ij = (m * y).sum(dim=0)
        denom = n_ij.sum()

        pos = s_ij.sum()
        neg = (n_ij - s_ij).sum()
        pos_weight = (neg / (pos + 1e-12)).clamp(1e-3, 1e3)

        self._ord_s = s_ij
        self._ord_n = n_ij
        self._ord_denom = denom
        self._ord_pos_weight = pos_weight

    def set_order_supervision(self, order_O: torch.Tensor, order_M: torch.Tensor, cfg: DagmaWGConfig) -> None:
        if order_O is None or order_M is None:
            self.clear_order_supervision()
            return

        O = order_O.to(device=self.work_device, dtype=self.dtype)
        M = order_M.to(device=self.work_device, dtype=self.dtype)

        self.order_O = O
        self.order_M = M

        if cfg.order_cache:
            self.prepare_order_stats(O, M)

            if bool(cfg.diag_order_stats):
                denom = float(self._ord_denom.item()) if self._ord_denom is not None else 0.0
                pos = float(self._ord_s.sum().item()) if self._ord_s is not None else 0.0
                nall = float(self._ord_n.sum().item()) if self._ord_n is not None else 0.0
                neg = nall - pos
                pw = float(self._ord_pos_weight.item()) if self._ord_pos_weight is not None else 1.0
                self.vprint(f"[order stats] denom={denom:.0f} pos={pos:.0f} neg={neg:.0f} pos_weight={pw:.3g}")

            if cfg.order_cache_drop_raw:
                self.order_O = None
                self.order_M = None

    # -------------------------
    # helper: enforce diag constraints
    # -------------------------
    @torch.no_grad()
    def _enforce_diag_(self, U: torch.Tensor, Z: torch.Tensor, cfg: DagmaWGConfig) -> None:
        U.mul_(self.mask_offdiag)
        Z.mul_(self.mask_offdiag)
        if cfg.use_gate:
            Z.fill_diagonal_(float(cfg.z_diag))
        else:
            Z.fill_diagonal_(0.0)

    # -------------------------
    # build W, G, A
    # -------------------------
    @torch.no_grad()
    def _build_WGA(
        self, U: torch.Tensor, Z: torch.Tensor, cfg: DagmaWGConfig
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if cfg.weight_bounded:
            W = float(cfg.w_max) * torch.tanh(U)
            dW_dU = float(cfg.w_max) * (1.0 - torch.tanh(U) ** 2)
        else:
            W = U
            dW_dU = torch.ones_like(U)

        if cfg.use_gate:
            tg = float(max(cfg.tau_g, 1e-12))
            G = torch.sigmoid(Z / tg)
            dG_dZ = (G * (1.0 - G)) / tg
        else:
            G = self.mask_offdiag
            dG_dZ = torch.zeros_like(Z)

        A = (W * G) * self.mask_offdiag
        return A, W, G, dW_dU, dG_dZ

    # -------------------------
    # score rhs
    # -------------------------
    @torch.no_grad()
    def _rhs(self, A: torch.Tensor) -> torch.Tensor:
        return self.cov @ (self.I - A)

    # -------------------------
    # barrier value
    # -------------------------
    @torch.no_grad()
    def _h_value(self, S: torch.Tensor, s: float) -> torch.Tensor:
        M = float(s) * self.I - (S * S)
        sign, logabsdet = torch.linalg.slogdet(M)
        return -logabsdet + float(self.d) * math.log(float(s))

    # -------------------------
    # inv + grad_h
    # -------------------------
    @torch.no_grad()
    def _inv_and_grad_h(self, S: torch.Tensor, s: float, add_eps: float = 1e-16) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M = float(s) * self.I - (S * S)
        invM, info = torch.linalg.inv_ex(M)
        invM = invM + float(add_eps)
        grad_h = 2.0 * S * invM.T
        return invM, grad_h, info

    @torch.no_grad()
    def _barrier_struct(self, A: torch.Tensor, G: torch.Tensor, cfg: DagmaWGConfig) -> torch.Tensor:
        if cfg.barrier_on == "A":
            return A
        if cfg.barrier_on == "G":
            if not cfg.use_gate:
                raise ValueError('cfg.barrier_on="G" requires cfg.use_gate=True')
            return (G * self.mask_offdiag)  # force diag=0
        raise ValueError(f"Unknown barrier_on={cfg.barrier_on}")

    # -------------------------
    # Adam step
    # -------------------------
    @torch.no_grad()
    def _adam_step(
        self,
        grad: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        beta1: float,
        beta2: float,
        beta1_pow: float,
        beta2_pow: float,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
        v.mul_(beta2).addcmul_(grad, grad, value=(1.0 - beta2))
        m_hat = m / (1.0 - beta1_pow)
        v_hat = v / (1.0 - beta2_pow)
        step = m_hat / (torch.sqrt(v_hat) + float(eps))
        return step, m, v

    # -------------------------
    # ORDER/CYCLE/KCYCLE helpers
    # -------------------------
    @staticmethod
    def _log1mexp(logx: torch.Tensor) -> torch.Tensor:
        """Compute log(1-exp(logx)) for logx<=0 stably."""
        log_half = -0.6931471805599453
        out = torch.empty_like(logx)
        m = logx < log_half
        out[m] = torch.log1p(-torch.exp(logx[m]))
        out[~m] = torch.log(-torch.expm1(logx[~m]))
        return out

    def _log_or(self, a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
        """Smooth OR: tau->0 => max(a,b)."""
        tau = float(max(tau, 1e-12))
        if tau == 1.0:
            return torch.logaddexp(a, b)
        return tau * torch.logaddexp(a / tau, b / tau)

    def _tc_log_floyd(self, log_p: torch.Tensor, tau: float, *, keep_diag: bool) -> torch.Tensor:
        logT = log_p
        tau_ = float(max(tau, 1e-12))
        d = self.d

        for k in range(d):
            via = logT[:, k].unsqueeze(1) + logT[k, :].unsqueeze(0)
            via[k, :] = NEG_INF
            via[:, k] = NEG_INF
            logT = self._log_or(logT, via, tau=tau_)
            if not keep_diag:
                logT = logT.masked_fill(self.eye_bool, NEG_INF)
        return logT

    def _tc_log_squaring(self, log_p: torch.Tensor, tau: float, *, keep_diag: bool) -> torch.Tensor:
        logT = log_p
        tau_ = float(max(tau, 1e-12))

        if not keep_diag:
            logT = logT.masked_fill(self.eye_bool, NEG_INF)

        if self.d <= 2:
            return logT
        rounds = int(math.ceil(math.log2(self.d - 1)))

        for _ in range(rounds):
            logT_nd = logT.masked_fill(self.eye_bool, NEG_INF)
            path2 = logT_nd.unsqueeze(2) + logT_nd.unsqueeze(0)      # (d,d,d)
            log_paths = tau_ * torch.logsumexp(path2 / tau_, dim=1)  # (d,d)
            logT = self._log_or(logT, log_paths, tau=tau_)
            if not keep_diag:
                logT = logT.masked_fill(self.eye_bool, NEG_INF)
        return logT

    def _tc_log(self, log_p: torch.Tensor, cfg: DagmaWGConfig, *, keep_diag: bool) -> torch.Tensor:
        backend = cfg.tc_backend
        if backend == "auto":
            if (self.work_device.type == "cuda") and (self.d <= int(cfg.tc_auto_threshold)):
                backend = "squaring"
            else:
                backend = "floyd"

        if backend == "squaring":
            return self._tc_log_squaring(log_p, tau=float(cfg.order_or_tau), keep_diag=keep_diag)
        return self._tc_log_floyd(log_p, tau=float(cfg.order_or_tau), keep_diag=keep_diag)

    @staticmethod
    def _clip_logprob_(x: torch.Tensor) -> torch.Tensor:
        # map any real to (-inf, 0], same as log(sigmoid(x))
        return -F.softplus(-x)

    def _semiring_matmul_log(self, A_log: torch.Tensor, B_log: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Log-sum-exp semiring matrix multiply:
          (A ⊗ B)[i,j] = tau * logsumexp_m( (A[i,m] + B[m,j]) / tau )

        This corresponds in real(probability)-domain to:
          (a ⊗ b)[i,j] = sum_m a[i,m] * b[m,j]
        """
        tau_ = float(max(tau, 1e-12))
        # shape (d, d, d): [i, m, j]
        path2 = A_log.unsqueeze(2) + B_log.unsqueeze(0)
        return tau_ * torch.logsumexp(path2 / tau_, dim=1)

    def _kstep_logp_from_logp(self, log_p: torch.Tensor, cfg: DagmaWGConfig, k: int) -> torch.Tensor:
        """
        Compute log-prob matrix for paths of length exactly k under log-sum-exp semiring.
        Input log_p should have diag masked to NEG_INF already.
        """
        k = int(k)
        if k <= 1:
            # length-1 just returns edge log-prob
            out = log_p
            if bool(cfg.clip_logt):
                out = self._clip_logprob_(out)
            return out

        tau_ = float(cfg.order_or_tau)
        logPk = log_p
        for _t in range(2, k + 1):
            logPk = self._semiring_matmul_log(logPk, log_p, tau=tau_)
        if bool(cfg.clip_logt):
            logPk = self._clip_logprob_(logPk)
        return logPk

    def _kclosure_log_from_logp(self, log_p: torch.Tensor, cfg: DagmaWGConfig, *, k: int, keep_diag: bool) -> torch.Tensor:
        """
        k-truncated reachability in the log-sum-exp semiring:

            T_k = P ⊕ P^{⊗2} ⊕ ... ⊕ P^{⊗k}

        where P is the base edge log-probability matrix (diag should already be NEG_INF).

        If keep_diag=False, we keep the diagonal masked at every step so cyclic paths do not
        contribute as intermediates (this matches the previous keep_diag=False behavior of
        the closure backend).
        """
        k = int(k)
        if k <= 1:
            out = log_p
            if not keep_diag:
                out = out.masked_fill(self.eye_bool, NEG_INF)
            if bool(cfg.clip_logt):
                out = self._clip_logprob_(out)
            return out

        tau_ = float(cfg.order_or_tau)

        # length-1
        logP = log_p
        logT = log_p

        if not keep_diag:
            logP = logP.masked_fill(self.eye_bool, NEG_INF)
            logT = logT.masked_fill(self.eye_bool, NEG_INF)

        # lengths 2..k
        for _t in range(2, k + 1):
            logP = self._semiring_matmul_log(logP, log_p, tau=tau_)
            if not keep_diag:
                logP = logP.masked_fill(self.eye_bool, NEG_INF)
            logT = self._log_or(logT, logP, tau=tau_)
            if not keep_diag:
                logT = logT.masked_fill(self.eye_bool, NEG_INF)

        if bool(cfg.clip_logt):
            logT = self._clip_logprob_(logT)
        return logT

    # -------------------------
    # losses from logT / logPk
    # -------------------------
    def _order_loss_from_Tlogp(self, T_logp: torch.Tensor, *, mode: str, eps_bce: float, ord_balance: bool) -> torch.Tensor:
        if self._ord_denom is None or float(self._ord_denom.item()) < 1.0:
            return torch.zeros((), device=T_logp.device, dtype=T_logp.dtype)

        s_ij = self._ord_s.to(device=T_logp.device, dtype=T_logp.dtype)
        n_ij = self._ord_n.to(device=T_logp.device, dtype=T_logp.dtype)
        denom = self._ord_denom.to(device=T_logp.device, dtype=T_logp.dtype)

        pos_w = float(self._ord_pos_weight.item()) if (ord_balance and self._ord_pos_weight is not None) else 1.0

        eps_prob = min(float(eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(T_logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        valid = (n_ij > 0)
        logp = torch.where(valid, logp, torch.zeros_like(logp))
        log1mp = torch.where(valid, log1mp, torch.zeros_like(log1mp))

        if mode == "bce_logits":
            z = logp - log1mp
            loss_ij = (pos_w * s_ij) * F.softplus(-z) + (n_ij - s_ij) * F.softplus(z)
            return loss_ij.sum() / denom

        if mode == "softplus_logp":
            log_eps = math.log(float(eps_bce))
            loss_ij = (pos_w * s_ij) * F.softplus(log1mp - log_eps) + (n_ij - s_ij) * F.softplus(logp - log_eps)
            return loss_ij.sum() / denom

        pos_term = -logp
        neg_term = -log1mp
        loss_ij = (pos_w * s_ij) * pos_term + (n_ij - s_ij) * neg_term
        return loss_ij.sum() / denom

    def _cycle_loss_from_Tlogp(self, T_logp: torch.Tensor, *, mode: str, eps_bce: float) -> torch.Tensor:
        logp = torch.diagonal(T_logp, 0)

        eps_prob = min(float(eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        if mode == "bce_logits":
            z = logp - log1mp
            return F.softplus(z).mean()

        if mode == "softplus_logp":
            log_eps = math.log(float(eps_bce))
            return F.softplus(logp - log_eps).mean()

        return (-log1mp).mean()

    # -------------------------
    # edge_logit -> logT
    # (kept for convenience; internally it calls tc_log)
    # -------------------------
    def _edge_logit_to_logT(self, edge_logit: torch.Tensor, cfg: DagmaWGConfig, *, keep_diag: bool) -> torch.Tensor:
        log_p = F.logsigmoid(edge_logit)
        log_p = log_p.masked_fill(self.eye_bool, NEG_INF)
        logT = self._tc_log(log_p, cfg, keep_diag=keep_diag)
        if bool(cfg.clip_logt):
            logT = self._clip_logprob_(logT)
        return logT

    def _order_cycle_kcycle_gradZ(
        self,
        U: torch.Tensor,
        Z: torch.Tensor,
        cfg: DagmaWGConfig,
        *,
        mu_order_eff: float,
        mu_cycle_eff: float,
        mu_kcycle_eff: float,
        korder_k: int,
        kcycle_k: int,
    ) -> torch.Tensor:
        """
        Extra gradients on Z from:
          - ORDER loss (uses k-truncated reachability up to korder_k)
          - optional closure-based CYCLE loss (full closure; legacy, uses mu_cycle_eff)
          - KCYCLE loss (uses k-truncated reachability up to kcycle_k)

        When ORDER and KCYCLE share the same k (korder_k == kcycle_k) and both are active,
        we compute a single k-truncated reachability matrix with keep_diag=True and reuse it,
        matching the classical behavior where ORDER shares the same reachability logits as CYCLE
        (but ORDER itself ignores the diagonal entries).
        """
        if (mu_order_eff == 0.0) and (mu_cycle_eff == 0.0) and (mu_kcycle_eff == 0.0):
            return torch.zeros_like(Z)
        if not cfg.use_gate:
            return torch.zeros_like(Z)

        has_order = self._has_order_supervision()
        if (mu_order_eff != 0.0) and (not has_order):
            mu_order_eff = 0.0

        korder_k = int(korder_k)
        kcycle_k = int(kcycle_k)

        # k=1 cycle is self-loop; we forbid diag edges, so it contributes nothing.
        if mu_kcycle_eff != 0.0 and kcycle_k < 2:
            mu_kcycle_eff = 0.0

        if (mu_order_eff == 0.0) and (mu_cycle_eff == 0.0) and (mu_kcycle_eff == 0.0):
            return torch.zeros_like(Z)

        odtype = self._get_order_dtype(cfg)
        mask = self.mask_offdiag_f32 if odtype == torch.float32 else self.mask_offdiag

        with torch.enable_grad():
            Z_var = Z.detach().to(dtype=odtype).clone().requires_grad_(True)
            U_fixed = U.detach().to(dtype=odtype)

            # choose edge source consistent with existing order/cycle
            if cfg.order_edge_source == "G":
                tg = float(max(cfg.tau_g, 1e-12))
                edge_logit = (Z_var / tg) * mask
            else:
                if cfg.weight_bounded:
                    W = float(cfg.w_max) * torch.tanh(U_fixed)
                else:
                    W = U_fixed
                tg = float(max(cfg.tau_g, 1e-12))
                G = torch.sigmoid(Z_var / tg)
                A = (W * G) * mask
                edge_logit = A.abs()

            # base edge log-prob (diag masked)
            log_p = F.logsigmoid(edge_logit).masked_fill(self.eye_bool, NEG_INF)

            # ----- full closure (legacy) for mu_cycle -----
            logT_full = None
            if mu_cycle_eff != 0.0:
                logT_full = self._tc_log(log_p, cfg, keep_diag=True)
                if bool(cfg.clip_logt):
                    logT_full = self._clip_logprob_(logT_full)

            # ----- k-truncated reachability for ORDER / KCYCLE -----
            logT_order = None
            logT_kcycle = None

            need_order = (mu_order_eff != 0.0)
            need_kcycle = (mu_kcycle_eff != 0.0)

            if need_order or need_kcycle:
                if need_order and need_kcycle and (korder_k == kcycle_k):
                    # share a single reachability matrix with diagonal kept (cycle needs diag)
                    logT_shared = self._kclosure_log_from_logp(log_p, cfg, k=kcycle_k, keep_diag=True)
                    logT_order = logT_shared
                    logT_kcycle = logT_shared
                else:
                    if need_order:
                        logT_order = self._kclosure_log_from_logp(log_p, cfg, k=korder_k, keep_diag=False)
                    if need_kcycle:
                        logT_kcycle = self._kclosure_log_from_logp(log_p, cfg, k=kcycle_k, keep_diag=True)

            loss = torch.zeros((), device=Z_var.device, dtype=Z_var.dtype)

            if mu_order_eff != 0.0 and logT_order is not None:
                L_order = self._order_loss_from_Tlogp(
                    logT_order,
                    mode=str(cfg.order_loss_mode),
                    eps_bce=float(cfg.order_eps_bce),
                    ord_balance=bool(cfg.order_balance),
                )
                loss = loss + float(mu_order_eff) * L_order

            if mu_cycle_eff != 0.0 and logT_full is not None:
                L_cycle = self._cycle_loss_from_Tlogp(
                    logT_full,
                    mode=str(cfg.cycle_loss_mode),
                    eps_bce=float(cfg.cycle_eps_bce),
                )
                loss = loss + float(mu_cycle_eff) * L_cycle

            if mu_kcycle_eff != 0.0 and logT_kcycle is not None:
                L_kcycle = self._cycle_loss_from_Tlogp(
                    logT_kcycle,
                    mode=str(cfg.cycle_loss_mode),
                    eps_bce=float(cfg.cycle_eps_bce),
                )
                loss = loss + float(mu_kcycle_eff) * L_kcycle

            loss.backward()
            if Z_var.grad is None:
                return torch.zeros_like(Z)

            grad = Z_var.grad.detach()
            if grad.dtype != Z.dtype:
                grad = grad.to(dtype=Z.dtype)
            return grad * self.mask_offdiag

    # -------------------------
    # minimize: one outer stage
    # -------------------------
    @torch.no_grad()
    def minimize(
        self,
        U_init: torch.Tensor,
        Z_init: torch.Tensor,
        *,
        mu: float,
        mu_order: float,
        mu_cycle: float,
        mu_kcycle: float,
        s: float,
        max_iter: int,
        lr: float,
        cfg: DagmaWGConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, float]:
        U = U_init.clone()
        Z = Z_init.clone()
        self._enforce_diag_(U, Z, cfg)

        mU = torch.zeros_like(U)
        vU = torch.zeros_like(U)
        mZ = torch.zeros_like(Z)
        vZ = torch.zeros_like(Z)

        obj_prev = torch.tensor(1e16, device=U.device, dtype=U.dtype)
        step_prev_U: Optional[torch.Tensor] = None
        step_prev_Z: Optional[torch.Tensor] = None

        beta1_pow = 1.0
        beta2_pow = 1.0

        # cov_scale compensation
        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        lambda_g_eff = float(cfg.lambda_g) / scale
        lambda_w2_eff = float(cfg.lambda_w2) / scale

        for it in range(1, int(max_iter) + 1):
            A, W, G, dW_dU, dG_dZ = self._build_WGA(U, Z, cfg)

            # ----- barrier on struct (A or G) -----
            S = self._barrier_struct(A, G, cfg)
            invM, grad_hS, info = self._inv_and_grad_h(S, s=float(s), add_eps=1e-16)

            out_domain = (int(info.item()) != 0)
            if not out_domain:
                if torch.any(invM < float(cfg.inv_neg_tol)):
                    out_domain = True
                if not torch.isfinite(invM).all():
                    out_domain = True

            # rollback loop (domain failure)
            while out_domain:
                if it == 1 or float(s) <= 0.9 or step_prev_U is None:
                    return U, Z, False, lr

                U.add_(step_prev_U, alpha=float(lr))
                if step_prev_Z is not None:
                    Z.add_(step_prev_Z, alpha=float(lr))

                lr *= 0.5
                if lr <= float(cfg.lr_min):
                    return U, Z, True, lr

                U.add_(step_prev_U, alpha=-float(lr))
                if step_prev_Z is not None:
                    Z.add_(step_prev_Z, alpha=-float(lr))

                self._enforce_diag_(U, Z, cfg)

                A, W, G, dW_dU, dG_dZ = self._build_WGA(U, Z, cfg)
                S = self._barrier_struct(A, G, cfg)
                invM, grad_hS, info = self._inv_and_grad_h(S, s=float(s), add_eps=1e-16)

                out_domain = (int(info.item()) != 0)
                if not out_domain:
                    if torch.any(invM < float(cfg.inv_neg_tol)):
                        out_domain = True
                    if not torch.isfinite(invM).all():
                        out_domain = True

            # ----- data grad wrt A -----
            rhs = self._rhs(A)
            G_score_A = -float(mu) * rhs
            G_l1_A = float(mu) * float(lambda1_eff) * torch.sign(A)

            if cfg.barrier_on == "A":
                # original: barrier gradient is wrt A, so add into A-gradient
                Gobj_A = G_score_A + G_l1_A + grad_hS
                gU = Gobj_A * G * dW_dU
                if cfg.use_gate:
                    gZ = Gobj_A * W * dG_dZ
                else:
                    gZ = torch.zeros_like(Z)
            else:
                # Scheme-A: barrier gradient is wrt G; keep data+L1 on A only
                Gobj_A = G_score_A + G_l1_A
                gU = Gobj_A * G * dW_dU
                if cfg.use_gate:
                    gZ = Gobj_A * W * dG_dZ
                    # add barrier grad through G
                    gZ = gZ + (grad_hS * dG_dZ)
                else:
                    gZ = torch.zeros_like(Z)

            # optional L1 on gate (inside mu)
            if cfg.use_gate and float(lambda_g_eff) != 0.0:
                gZ = gZ + float(mu) * float(lambda_g_eff) * dG_dZ

            # optional L2 on W (inside mu)
            if float(lambda_w2_eff) != 0.0:
                gU = gU + float(mu) * float(lambda_w2_eff) * (2.0 * W) * dW_dU

            # ORDER + CYCLE + KCYCLE grads (only affect Z)
            do_order = (
                cfg.use_gate
                and (float(mu_order) != 0.0)
                and self._has_order_supervision()
                and int(cfg.order_every) > 0
                and (it % int(cfg.order_every) == 0)
            )
            do_cycle = (
                cfg.use_gate
                and (float(mu_cycle) != 0.0)
                and int(cfg.cycle_every) > 0
                and (it % int(cfg.cycle_every) == 0)
            )
            do_kcycle = (
                cfg.use_gate
                and (float(mu_kcycle) != 0.0)
                and int(cfg.kcycle_every) > 0
                and (it % int(cfg.kcycle_every) == 0)
                and int(cfg.kcycle_k) >= 2
            )

            gradZ_extra = None
            if do_order or do_cycle or do_kcycle:
                gradZ_extra = self._order_cycle_kcycle_gradZ(
                    U,
                    Z,
                    cfg,
                    mu_order_eff=float(mu_order) if do_order else 0.0,
                    mu_cycle_eff=float(mu_cycle) if do_cycle else 0.0,
                    mu_kcycle_eff=float(mu_kcycle) if do_kcycle else 0.0,
                    korder_k=int(cfg.korder_k) if (cfg.korder_k is not None) else int(cfg.kcycle_k),
                    kcycle_k=int(cfg.kcycle_k),
                )

                # diagnostics: gradient conflict
                if bool(cfg.diag_grad_conflict) and int(cfg.diag_grad_conflict_every) > 0 and (it % int(cfg.diag_grad_conflict_every) == 0):
                    a = (gZ * self.mask_offdiag).flatten()
                    b = (gradZ_extra * self.mask_offdiag).flatten()
                    dot = float((a * b).sum().item())
                    na = float(torch.sqrt((a * a).sum() + 1e-12).item())
                    nb = float(torch.sqrt((b * b).sum() + 1e-12).item())
                    cos = dot / (na * nb + 1e-12)
                    self.vprint(f"[diag grad conflict] it={it}  cos(gZ_main, gZ_extra)={cos:.4g}")

                gZ = gZ + gradZ_extra

            gU = gU * self.mask_offdiag
            gZ = gZ * self.mask_offdiag

            # Adam update
            beta1_pow *= float(cfg.beta_1)
            beta2_pow *= float(cfg.beta_2)

            stepU, mU, vU = self._adam_step(
                gU,
                mU,
                vU,
                beta1=float(cfg.beta_1),
                beta2=float(cfg.beta_2),
                beta1_pow=float(beta1_pow),
                beta2_pow=float(beta2_pow),
                eps=float(cfg.adam_eps),
            )
            stepZ, mZ, vZ = self._adam_step(
                gZ,
                mZ,
                vZ,
                beta1=float(cfg.beta_1),
                beta2=float(cfg.beta_2),
                beta1_pow=float(beta1_pow),
                beta2_pow=float(beta2_pow),
                eps=float(cfg.adam_eps),
            )

            step_prev_U = stepU.clone()
            step_prev_Z = stepZ.clone() if cfg.use_gate else None

            U.add_(stepU, alpha=-float(lr))
            if cfg.use_gate:
                Z.add_(stepZ, alpha=-float(lr))

            self._enforce_diag_(U, Z, cfg)

            # checkpoint
            if (cfg.checkpoint is not None) and (it % int(cfg.checkpoint) == 0 or it == max_iter):
                A_ck, W_ck, G_ck, _, _ = self._build_WGA(U, Z, cfg)
                rhs_ck = self._rhs(A_ck)
                dif = self.I - A_ck
                score = 0.5 * torch.trace(dif.T @ rhs_ck)

                # barrier value depends on cfg.barrier_on
                S_ck = self._barrier_struct(A_ck, G_ck, cfg)
                h = self._h_value(S_ck, s=float(s))

                L1 = A_ck.abs().sum()
                obj_new = float(mu) * (float(score.item()) + float(lambda1_eff) * float(L1.item())) + float(h.item())

                ord_loss = torch.zeros((), device=U.device, dtype=U.dtype)
                cyc_loss = torch.zeros((), device=U.device, dtype=U.dtype)
                kcyc_loss = torch.zeros((), device=U.device, dtype=U.dtype)

                # effective ks (ORDER defaults to KCYCLE when not provided)
                kcycle_k_eff = int(cfg.kcycle_k)
                korder_k_eff = int(cfg.korder_k) if (cfg.korder_k is not None) else kcycle_k_eff

                # compute extra terms for logging/objective
                if cfg.use_gate and bool(cfg.log_order_in_checkpoint) and (
                    (self._has_order_supervision() and float(mu_order) != 0.0)
                    or (float(mu_cycle) != 0.0)
                    or (float(mu_kcycle) != 0.0)
                    or bool(cfg.diag_reach_stats)
                ):
                    # choose edge source consistent with order_edge_source
                    if cfg.order_edge_source == "G":
                        tg = float(max(cfg.tau_g, 1e-12))
                        edge_logit_dbg = (Z / tg) * self.mask_offdiag
                    else:
                        edge_logit_dbg = A_ck.abs()

                    # base edge log-prob
                    log_p_dbg = F.logsigmoid(edge_logit_dbg).masked_fill(self.eye_bool, NEG_INF)

                    # ----- legacy full-closure cycle (mu_cycle) -----
                    logT_full_dbg = None
                    if float(mu_cycle) != 0.0:
                        logT_full_dbg = self._tc_log(log_p_dbg, cfg, keep_diag=True)
                        if bool(cfg.clip_logt):
                            logT_full_dbg = self._clip_logprob_(logT_full_dbg)

                    # ----- k-truncated reachability for ORDER / KCYCLE -----
                    logT_order_dbg = None
                    logT_kcycle_dbg = None

                    need_order_dbg = self._has_order_supervision() and float(mu_order) != 0.0
                    need_kcycle_dbg = (float(mu_kcycle) != 0.0) and (kcycle_k_eff >= 2)
                    need_stats_dbg = bool(cfg.diag_reach_stats)

                    if need_order_dbg or need_kcycle_dbg or need_stats_dbg:
                        if need_order_dbg and need_kcycle_dbg and (korder_k_eff == kcycle_k_eff):
                            # share the same logits (keep_diag=True for cycles)
                            logT_shared_dbg = self._kclosure_log_from_logp(log_p_dbg, cfg, k=kcycle_k_eff, keep_diag=True)
                            logT_order_dbg = logT_shared_dbg
                            logT_kcycle_dbg = logT_shared_dbg
                        else:
                            if need_order_dbg or need_stats_dbg:
                                logT_order_dbg = self._kclosure_log_from_logp(log_p_dbg, cfg, k=korder_k_eff, keep_diag=False)
                            if need_kcycle_dbg:
                                logT_kcycle_dbg = self._kclosure_log_from_logp(log_p_dbg, cfg, k=kcycle_k_eff, keep_diag=True)

                    # diagnostics: reachability saturation on off-diagonal
                    if need_stats_dbg:
                        logT_for_stats = logT_order_dbg
                        if logT_for_stats is None:
                            logT_for_stats = logT_kcycle_dbg
                        if logT_for_stats is None:
                            logT_for_stats = logT_full_dbg

                        if logT_for_stats is not None:
                            p = torch.exp(logT_for_stats).masked_fill(self.eye_bool, 0.0)
                            off = p[self.mask_offdiag.bool()]
                            q50 = float(off.quantile(0.5).item()) if off.numel() > 0 else 0.0
                            q90 = float(off.quantile(0.9).item()) if off.numel() > 0 else 0.0
                            q99 = float(off.quantile(0.99).item()) if off.numel() > 0 else 0.0
                            frac = float((off > float(cfg.diag_reach_thresh)).float().mean().item()) if off.numel() > 0 else 0.0
                            self.vprint(f"[diag reach] it={it}  q50={q50:.3g} q90={q90:.3g} q99={q99:.3g} frac>{cfg.diag_reach_thresh}={frac:.3g}")

                    # ORDER loss (k-truncated)
                    if need_order_dbg and (logT_order_dbg is not None):
                        ord_loss = self._order_loss_from_Tlogp(
                            logT_order_dbg,
                            mode=str(cfg.order_loss_mode),
                            eps_bce=float(cfg.order_eps_bce),
                            ord_balance=bool(cfg.order_balance),
                        )
                        obj_new = obj_new + float(mu_order) * float(ord_loss.item())

                    # full-closure CYCLE loss (legacy)
                    if float(mu_cycle) != 0.0 and (logT_full_dbg is not None):
                        cyc_loss = self._cycle_loss_from_Tlogp(
                            logT_full_dbg,
                            mode=str(cfg.cycle_loss_mode),
                            eps_bce=float(cfg.cycle_eps_bce),
                        )
                        obj_new = obj_new + float(mu_cycle) * float(cyc_loss.item())

                    # KCYCLE loss (k-truncated diag)
                    if need_kcycle_dbg and (logT_kcycle_dbg is not None):
                        kcyc_loss = self._cycle_loss_from_Tlogp(
                            logT_kcycle_dbg,
                            mode=str(cfg.cycle_loss_mode),
                            eps_bce=float(cfg.cycle_eps_bce),
                        )
                        obj_new = obj_new + float(mu_kcycle) * float(kcyc_loss.item())

                self.vprint(
                    f"[inner {it}] mu={mu:g} s={s:g} lr={lr:.2e}  "
                    f"score={float(score.item()):.4g}  h={float(h.item()):.4g}  "
                    f"ord(k={korder_k_eff})={float(ord_loss.item()):.4g}  cyc={float(cyc_loss.item()):.4g}  "
                    f"kcyc(k={kcycle_k_eff})={float(kcyc_loss.item()):.4g}  "
                    f"obj={float(obj_new):.4g}  barrier_on={cfg.barrier_on}"
                )

                rel = torch.abs((obj_prev - obj_new) / obj_prev)
                if float(rel.item()) <= float(cfg.tol):
                    break
                obj_prev = torch.tensor(float(obj_new), device=U.device, dtype=U.dtype)

        return U, Z, True, lr

    # -------------------------
    # fit (outer loop)
    # -------------------------
    def fit(
        self,
        X: torch.Tensor,
        cfg: DagmaWGConfig,
        return_device: Optional[torch.device] = None,
        *,
        order_O: Optional[torch.Tensor] = None,
        order_M: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if return_device is None:
            return_device = X.device

        X = X.to(self.work_device, dtype=self.dtype)
        Xc = X - X.mean(0, keepdim=True)
        n = int(Xc.shape[0])
        cov = (Xc.T @ Xc) / float(n)

        # cov_scale + compensation
        self._cov_scale_factor = 1.0
        if bool(cfg.cov_scale):
            eps = float(cfg.cov_scale_eps)
            if cfg.cov_scale_mode == "mean_diag":
                scale = float(cov.diag().mean().clamp(min=eps).item())
            else:
                scale = float((cov.trace() / float(self.d)).clamp(min=eps).item())
            cov = cov / scale
            self._cov_scale_factor = scale

        self.cov = cov

        if order_O is not None and order_M is not None and float(cfg.mu_order) != 0.0:
            self.set_order_supervision(order_O, order_M, cfg)
        else:
            self.clear_order_supervision()

        # s schedule
        if isinstance(cfg.s, (float, int)):
            s_list = [float(cfg.s)] * int(cfg.T)
        else:
            s_list = list(map(float, cfg.s))
            if len(s_list) < int(cfg.T):
                s_list = s_list + [s_list[-1]] * (int(cfg.T) - len(s_list))

        # init parameters
        U = torch.zeros((self.d, self.d), device=self.work_device, dtype=self.dtype)
        if cfg.use_gate:
            Z = torch.full((self.d, self.d), float(cfg.z_init_offdiag), device=self.work_device, dtype=self.dtype)
        else:
            Z = torch.zeros((self.d, self.d), device=self.work_device, dtype=self.dtype)
        self._enforce_diag_(U, Z, cfg)

        # score weight
        mu = float(cfg.mu_init) * float(self._cov_scale_factor)
        mu_order = float(cfg.mu_order)
        mu_cycle = float(cfg.mu_cycle)
        mu_kcycle = float(cfg.mu_kcycle)

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if (t == int(cfg.T) - 1) else int(cfg.warm_iter)
            s_t = float(s_list[t])
            lr_t = float(cfg.lr)

            self.vprint(
                f"\n[outer {t+1}/{cfg.T}] start mu={mu:g}  mu_order={mu_order:g}  mu_cycle={mu_cycle:g}  mu_kcycle={mu_kcycle:g}  "
                f"s={s_t:g}  steps={inner_iters}  lr={lr_t:.2e}  "
                f"lambda1={cfg.lambda1:g} (eff={cfg.lambda1/float(self._cov_scale_factor):g})  "
                f"cov_scale={cfg.cov_scale} (factor={self._cov_scale_factor:.3g})  "
                f"barrier_on={cfg.barrier_on}  z_init_offdiag={cfg.z_init_offdiag:g}  "
                f"korder_k={int(cfg.korder_k) if (cfg.korder_k is not None) else int(cfg.kcycle_k)}  kcycle_k={int(cfg.kcycle_k)}"
            )

            success = False
            for r in range(int(cfg.max_retry)):
                U_new, Z_new, ok, lr_out = self.minimize(
                    U,
                    Z,
                    mu=mu,
                    mu_order=mu_order,
                    mu_cycle=mu_cycle,
                    mu_kcycle=mu_kcycle,
                    s=s_t,
                    max_iter=inner_iters,
                    lr=lr_t,
                    cfg=cfg,
                )
                if ok:
                    U, Z = U_new, Z_new
                    success = True
                    break

                lr_t *= float(cfg.lr_shrink)
                s_t += float(cfg.s_increase)
                self.vprint(f"  -> retry {r+1}: minimize failed, increase s to {s_t:g}, shrink lr to {lr_t:.2e}")
                if lr_t <= float(cfg.lr_min):
                    break

            if not success:
                self.vprint(f"!!! outer {t+1} failed after retries. Stop early.")
                break

            mu *= float(cfg.mu_factor)
            mu_order *= float(cfg.mu_order_factor)
            mu_cycle *= float(cfg.mu_cycle_factor)
            mu_kcycle *= float(cfg.mu_kcycle_factor)

        # final A
        with torch.no_grad():
            A, W, G, _, _ = self._build_WGA(U, Z, cfg)
            A_out = A.clone()
            A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0

        self.A_est = A_out
        self.W_est = W
        self.G_est = G
        return A_out.to(return_device)