from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

NEG_INF = -1e30


@dataclass
class DagmaWGConfig:
    # ===== DAGMA outer loop =====
    T: int = 5
    mu_init: float = 1.0
    mu_factor: float = 0.1
    s: Union[List[float], float] = (1.0, 0.9, 0.8, 0.7, 0.6)

    # ===== where to apply DAGMA barrier =====
    barrier_on: Literal["A", "G"] = "A"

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
    z_init_offdiag: float = -5.0

    weight_bounded: bool = False
    w_max: float = 5.0

    # Optional extra regularizers (inside mu * (...))
    lambda_g: float = 0.0
    lambda_w2: float = 0.0
    lambda_couple: float = 0.0

    # ===== hard direct-edge pruning from zero-target order =====
    hard_forbid_direct_from_order: bool = False

    # ===== ORDER options =====
    mu_order: float = 0.0
    mu_order_factor: float = 1.0
    order_every: int = 1
    order_edge_source: Literal["G", "A"] = "G"
    order_or_tau: float = 0.1
    order_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    order_eps_bce: float = 1e-4
    order_balance: bool = True

    # hybrid backends:
    #   positives (T_ij = 1) default to semiring closure
    #   negatives (T_ji = 0) default to normal matrix walk-sum surrogate
    order_pos_backend: Literal["semiring", "normal"] = "semiring"
    order_neg_backend: Literal["semiring", "normal"] = "normal"

    # ===== CYCLE options =====
    mu_cycle: float = 0.0
    mu_cycle_factor: float = 1.0
    cycle_every: int = 1
    cycle_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    cycle_eps_bce: float = 1e-4
    cycle_backend: Literal["semiring", "normal"] = "normal"

    # ===== normal matrix walk-sum backend =====
    # Sum powers up to K via doubling; K=0 => auto (d-1 for offdiag, d for diag)
    normal_max_power: int = 0
    # map walk-sum S to probability-like p = 1 - exp(-clip(S, 0, normal_clip_max))
    normal_clip_max: float = 50.0

    # ===== shared =====
    clip_logt: bool = True

    # ===== ORDER cache =====
    order_cache: bool = True
    order_cache_drop_raw: bool = True

    # ===== SPEED knobs for ORDER/CYCLE =====
    order_dtype: Literal["float32", "float64"] = "float32"

    # transitive closure backend for semiring closure
    tc_backend: Literal["floyd", "squaring", "auto"] = "auto"
    tc_auto_threshold: int = 64

    # reduce checkpoint extra compute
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
    DAGMA(l2) backbone + W/G separation:
        A = W ∘ G

    Order/cycle supervision supports hybrid backends:
      - semiring closure (log-sum-exp OR)
      - normal matrix walk-sum surrogate: P + P^2 + ... + P^K

    Recommended default:
      - order_pos_backend="semiring"
      - order_neg_backend="normal"
      - cycle_backend="normal"
    """

    def __init__(self, d: int, work_device: torch.device, dtype: torch.dtype = torch.float64, verbose: bool = True):
        self.d = int(d)
        self.work_device = work_device
        self.dtype = dtype
        self.vprint = print if verbose else (lambda *a, **k: None)

        self.I = torch.eye(self.d, device=self.work_device, dtype=self.dtype)
        self.mask_offdiag = torch.ones((self.d, self.d), device=self.work_device, dtype=self.dtype) - self.I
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

        # estimates
        self.A_est: Optional[torch.Tensor] = None
        self.A_raw_est: Optional[torch.Tensor] = None
        self.W_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None

        self.mask_offdiag_f32 = self.mask_offdiag.to(torch.float32)

        # hard direct-edge forbid mask induced by zero-target order entries
        self.order_forbid_mask: Optional[torch.Tensor] = None
        self.edge_allowed_mask = self.mask_offdiag.clone()
        self.edge_allowed_mask_f32 = self.edge_allowed_mask.to(torch.float32)
        self.edge_allowed_bool = self.edge_allowed_mask.bool()

    # -------------------------
    # order dtype / counts
    # -------------------------
    def _get_order_dtype(self, cfg: DagmaWGConfig) -> torch.dtype:
        return torch.float32 if cfg.order_dtype == "float32" else self.dtype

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

        self.order_forbid_mask = None
        self._refresh_edge_allowed_mask()

    @torch.no_grad()
    def prepare_order_stats(self, G_obs: torch.Tensor, Mask: torch.Tensor) -> None:
        device = self.work_device
        y = G_obs.to(device=device, dtype=self.dtype)
        m = (Mask.to(device=device) > 0).to(dtype=self.dtype)

        if y.dim() == 2:
            y = y.unsqueeze(0)
        if m.dim() == 2:
            m = m.unsqueeze(0)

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
        self._update_hard_forbid_from_order(O, M, cfg)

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

    def _order_counts(self, device: torch.device, dtype: torch.dtype, ord_balance: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if self._ord_denom is None or float(self._ord_denom.item()) < 1.0:
            z = torch.zeros((self.d, self.d), device=device, dtype=dtype)
            return z, z, torch.zeros((), device=device, dtype=dtype), 1.0

        pos = self._ord_s.to(device=device, dtype=dtype)
        n = self._ord_n.to(device=device, dtype=dtype)
        neg = n - pos
        denom = self._ord_denom.to(device=device, dtype=dtype)
        pos_w = float(self._ord_pos_weight.item()) if (ord_balance and self._ord_pos_weight is not None) else 1.0
        return pos, neg, denom, pos_w

    # -------------------------
    # helper: hard forbid / masks
    # -------------------------
    @torch.no_grad()
    def _refresh_edge_allowed_mask(self) -> None:
        if self.order_forbid_mask is None:
            self.edge_allowed_mask = self.mask_offdiag.clone()
        else:
            allowed_bool = self.mask_offdiag.bool() & (~self.order_forbid_mask.bool())
            self.edge_allowed_mask = allowed_bool.to(device=self.work_device, dtype=self.dtype)

        self.edge_allowed_mask_f32 = self.edge_allowed_mask.to(torch.float32)
        self.edge_allowed_bool = self.edge_allowed_mask.bool()

    @torch.no_grad()
    def _update_hard_forbid_from_order(self, O: torch.Tensor, M: torch.Tensor, cfg: DagmaWGConfig) -> None:
        if not bool(cfg.hard_forbid_direct_from_order):
            self.order_forbid_mask = None
            self._refresh_edge_allowed_mask()
            return

        zero_tgt = torch.isclose(O, torch.zeros_like(O))
        forbid = (M > 0) & zero_tgt
        forbid = forbid.masked_fill(self.eye_bool, False)

        self.order_forbid_mask = forbid
        self._refresh_edge_allowed_mask()

    def _mask_invalid_edge_logits(self, edge_logit: torch.Tensor) -> torch.Tensor:
        return edge_logit.masked_fill(~self.edge_allowed_bool, NEG_INF)

    @torch.no_grad()
    def _enforce_diag_(self, U: torch.Tensor, Z: torch.Tensor, cfg: DagmaWGConfig) -> None:
        U.mul_(self.edge_allowed_mask)
        Z.mul_(self.edge_allowed_mask)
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
        edge_mask = self.edge_allowed_mask

        if cfg.weight_bounded:
            W_raw = float(cfg.w_max) * torch.tanh(U)
            dW_dU_raw = float(cfg.w_max) * (1.0 - torch.tanh(U) ** 2)
        else:
            W_raw = U
            dW_dU_raw = torch.ones_like(U)

        W = W_raw * edge_mask
        dW_dU = dW_dU_raw * edge_mask

        if cfg.use_gate:
            tg = float(max(cfg.tau_g, 1e-12))
            G_raw = torch.sigmoid(Z / tg)
            dG_dZ_raw = (G_raw * (1.0 - G_raw)) / tg

            G = G_raw * edge_mask
            dG_dZ = dG_dZ_raw * edge_mask
        else:
            G = edge_mask
            dG_dZ = torch.zeros_like(Z)

        A = W * G
        return A, W, G, dW_dU, dG_dZ

    # -------------------------
    # score / barrier
    # -------------------------
    @torch.no_grad()
    def _rhs(self, A: torch.Tensor) -> torch.Tensor:
        return self.cov @ (self.I - A)

    @torch.no_grad()
    def _h_value(self, S: torch.Tensor, s: float) -> torch.Tensor:
        M = float(s) * self.I - (S * S)
        _, logabsdet = torch.linalg.slogdet(M)
        return -logabsdet + float(self.d) * math.log(float(s))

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
            return G * self.mask_offdiag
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
    # semiring ORDER/CYCLE helpers
    # -------------------------
    @staticmethod
    def _log1mexp(logx: torch.Tensor) -> torch.Tensor:
        log_half = -0.6931471805599453
        out = torch.empty_like(logx)
        m = logx < log_half
        out[m] = torch.log1p(-torch.exp(logx[m]))
        out[~m] = torch.log(-torch.expm1(logx[~m]))
        return out

    def _log_or(self, a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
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
            path2 = logT_nd.unsqueeze(2) + logT_nd.unsqueeze(0)
            log_paths = tau_ * torch.logsumexp(path2 / tau_, dim=1)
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

    # -------------------------
    # normal matrix walk-sum helpers
    # -------------------------
    def _normal_max_power(self, cfg: DagmaWGConfig, *, keep_diag: bool) -> int:
        if int(cfg.normal_max_power) > 0:
            return int(cfg.normal_max_power)
        return int(self.d) if keep_diag else max(int(self.d) - 1, 1)

    def _power_sum_normal(self, P: torch.Tensor, cfg: DagmaWGConfig, *, keep_diag: bool) -> torch.Tensor:
        """
        Compute finite walk-sum surrogate S = P + P^2 + ... + P^K.
        Uses binary-doubling blocks, so O(log K) dense matmuls.

        For DAGs and K >= d-1, off-diagonal walk-sum covers all path lengths up to the
        maximum possible simple path length. For cyclic soft graphs, this is a walk-mass
        surrogate, which is exactly what we want for zero-target penalties.
        """
        K = self._normal_max_power(cfg, keep_diag=keep_diag)
        if K <= 0:
            return torch.zeros_like(P)

        P = P.clamp(min=0.0)
        if not keep_diag:
            P = P.masked_fill(self.eye_bool, 0.0)

        # Build doubling blocks for lengths 1,2,4,...
        blocks: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        blk_len = 1
        blk_sum = P
        blk_pow = P
        while blk_len <= K:
            if not keep_diag:
                blk_sum = blk_sum.masked_fill(self.eye_bool, 0.0)
                blk_pow = blk_pow.masked_fill(self.eye_bool, 0.0)
            blocks.append((blk_len, blk_sum, blk_pow))
            blk_sum_next = blk_sum + blk_pow @ blk_sum
            blk_pow_next = blk_pow @ blk_pow
            blk_len *= 2
            blk_sum, blk_pow = blk_sum_next, blk_pow_next

        # Binary-decompose K into those blocks.
        total_sum = torch.zeros_like(P)
        total_pow = self.I.to(device=P.device, dtype=P.dtype)
        rem = K
        for length, bsum, bpow in reversed(blocks):
            if rem >= length:
                total_sum = total_sum + total_pow @ bsum
                total_pow = total_pow @ bpow
                rem -= length

        if not keep_diag:
            total_sum = total_sum.masked_fill(self.eye_bool, 0.0)

        clip_max = float(cfg.normal_clip_max)
        if clip_max > 0:
            total_sum = total_sum.clamp(min=0.0, max=clip_max)
        return total_sum

    def _normal_to_logp(self, T_normal: torch.Tensor, eps_bce: float, clip_max: float) -> torch.Tensor:
        # map walk-sum S >= 0 to probability-like p = 1 - exp(-S) in [0,1)
        S = T_normal.clamp(min=0.0, max=float(clip_max)) if clip_max > 0 else T_normal.clamp(min=0.0)
        p = -torch.expm1(-S)
        eps_prob = min(float(eps_bce), 1e-6)
        p = p.clamp(min=eps_prob, max=1.0 - eps_prob)
        return torch.log(p)

    # -------------------------
    # losses from cached counts
    # -------------------------
    def _binary_loss_from_logp_counts(
        self,
        logp: torch.Tensor,
        *,
        pos_counts: torch.Tensor,
        neg_counts: torch.Tensor,
        denom: torch.Tensor,
        pos_weight: float,
        mode: str,
        eps_bce: float,
    ) -> torch.Tensor:
        if float(denom.item()) < 1.0:
            return torch.zeros((), device=logp.device, dtype=logp.dtype)

        eps_prob = min(float(eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        valid = (pos_counts + neg_counts) > 0
        logp = torch.where(valid, logp, torch.zeros_like(logp))
        log1mp = torch.where(valid, log1mp, torch.zeros_like(log1mp))

        if mode == "bce_logits":
            z = logp - log1mp
            loss_ij = (float(pos_weight) * pos_counts) * F.softplus(-z) + neg_counts * F.softplus(z)
            return loss_ij.sum() / denom

        if mode == "softplus_logp":
            log_eps = math.log(float(eps_bce))
            loss_ij = (float(pos_weight) * pos_counts) * F.softplus(log1mp - log_eps) + neg_counts * F.softplus(logp - log_eps)
            return loss_ij.sum() / denom

        pos_term = -logp
        neg_term = -log1mp
        loss_ij = (float(pos_weight) * pos_counts) * pos_term + neg_counts * neg_term
        return loss_ij.sum() / denom

    def _order_loss_from_Tlogp(self, T_logp: torch.Tensor, *, mode: str, eps_bce: float, ord_balance: bool) -> torch.Tensor:
        pos_counts, neg_counts, denom, pos_weight = self._order_counts(T_logp.device, T_logp.dtype, ord_balance)
        return self._binary_loss_from_logp_counts(
            T_logp,
            pos_counts=pos_counts,
            neg_counts=neg_counts,
            denom=denom,
            pos_weight=pos_weight,
            mode=mode,
            eps_bce=eps_bce,
        )

    def _order_loss_from_Tnormal(self, T_normal: torch.Tensor, *, mode: str, eps_bce: float, ord_balance: bool, clip_max: float) -> torch.Tensor:
        logp = self._normal_to_logp(T_normal, eps_bce=eps_bce, clip_max=clip_max)
        pos_counts, neg_counts, denom, pos_weight = self._order_counts(T_normal.device, T_normal.dtype, ord_balance)
        return self._binary_loss_from_logp_counts(
            logp,
            pos_counts=pos_counts,
            neg_counts=neg_counts,
            denom=denom,
            pos_weight=pos_weight,
            mode=mode,
            eps_bce=eps_bce,
        )

    def _order_loss_hybrid(
        self,
        *,
        logT_semiring: Optional[torch.Tensor],
        T_normal: Optional[torch.Tensor],
        cfg: DagmaWGConfig,
    ) -> torch.Tensor:
        if self._ord_denom is None or float(self._ord_denom.item()) < 1.0:
            ref = logT_semiring if logT_semiring is not None else T_normal
            if ref is None:
                return torch.zeros((), device=self.work_device, dtype=self.dtype)
            return torch.zeros((), device=ref.device, dtype=ref.dtype)

        ref = logT_semiring if logT_semiring is not None else T_normal
        assert ref is not None
        pos_counts, neg_counts, denom, pos_weight = self._order_counts(ref.device, ref.dtype, bool(cfg.order_balance))

        loss = torch.zeros((), device=ref.device, dtype=ref.dtype)

        if pos_counts.sum().item() > 0:
            if cfg.order_pos_backend == "semiring":
                if logT_semiring is None:
                    raise RuntimeError("order_pos_backend='semiring' requires semiring closure")
                loss = loss + self._binary_loss_from_logp_counts(
                    logT_semiring,
                    pos_counts=pos_counts,
                    neg_counts=torch.zeros_like(neg_counts),
                    denom=denom,
                    pos_weight=pos_weight,
                    mode=str(cfg.order_loss_mode),
                    eps_bce=float(cfg.order_eps_bce),
                )
            else:
                if T_normal is None:
                    raise RuntimeError("order_pos_backend='normal' requires normal walk-sum")
                logp_normal = self._normal_to_logp(T_normal, eps_bce=float(cfg.order_eps_bce), clip_max=float(cfg.normal_clip_max))
                loss = loss + self._binary_loss_from_logp_counts(
                    logp_normal,
                    pos_counts=pos_counts,
                    neg_counts=torch.zeros_like(neg_counts),
                    denom=denom,
                    pos_weight=pos_weight,
                    mode=str(cfg.order_loss_mode),
                    eps_bce=float(cfg.order_eps_bce),
                )

        if neg_counts.sum().item() > 0:
            if cfg.order_neg_backend == "semiring":
                if logT_semiring is None:
                    raise RuntimeError("order_neg_backend='semiring' requires semiring closure")
                loss = loss + self._binary_loss_from_logp_counts(
                    logT_semiring,
                    pos_counts=torch.zeros_like(pos_counts),
                    neg_counts=neg_counts,
                    denom=denom,
                    pos_weight=1.0,
                    mode=str(cfg.order_loss_mode),
                    eps_bce=float(cfg.order_eps_bce),
                )
            else:
                if T_normal is None:
                    raise RuntimeError("order_neg_backend='normal' requires normal walk-sum")
                logp_normal = self._normal_to_logp(T_normal, eps_bce=float(cfg.order_eps_bce), clip_max=float(cfg.normal_clip_max))
                loss = loss + self._binary_loss_from_logp_counts(
                    logp_normal,
                    pos_counts=torch.zeros_like(pos_counts),
                    neg_counts=neg_counts,
                    denom=denom,
                    pos_weight=1.0,
                    mode=str(cfg.order_loss_mode),
                    eps_bce=float(cfg.order_eps_bce),
                )

        return loss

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

    def _cycle_loss_from_Tnormal(self, T_normal: torch.Tensor, *, mode: str, eps_bce: float, clip_max: float) -> torch.Tensor:
        diagS = torch.diagonal(T_normal, 0)
        S = diagS.clamp(min=0.0, max=float(clip_max)) if clip_max > 0 else diagS.clamp(min=0.0)
        p = -torch.expm1(-S)
        eps_prob = min(float(eps_bce), 1e-6)
        p = p.clamp(min=eps_prob, max=1.0 - eps_prob)
        logp = torch.log(p)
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

    def _cycle_loss_hybrid(
        self,
        *,
        logT_semiring: Optional[torch.Tensor],
        T_normal: Optional[torch.Tensor],
        cfg: DagmaWGConfig,
    ) -> torch.Tensor:
        if cfg.cycle_backend == "semiring":
            if logT_semiring is None:
                raise RuntimeError("cycle_backend='semiring' requires semiring closure")
            return self._cycle_loss_from_Tlogp(logT_semiring, mode=str(cfg.cycle_loss_mode), eps_bce=float(cfg.cycle_eps_bce))
        if T_normal is None:
            raise RuntimeError("cycle_backend='normal' requires normal walk-sum")
        diagS = torch.diagonal(T_normal, 0)
        S = diagS.clamp(min=0.0, max=float(cfg.normal_clip_max)) if float(cfg.normal_clip_max) > 0 else diagS.clamp(min=0.0)
        p = -torch.expm1(-S)
        eps_prob = min(float(cfg.cycle_eps_bce), 1e-6)
        p = p.clamp(min=eps_prob, max=1.0 - eps_prob)
        logp = torch.log(p)
        # inline version of _cycle_loss_from_Tlogp for vector logp
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(logp, max=logp_max)
        log1mp = self._log1mexp(logp)
        if cfg.cycle_loss_mode == "bce_logits":
            z = logp - log1mp
            return F.softplus(z).mean()
        if cfg.cycle_loss_mode == "softplus_logp":
            log_eps = math.log(float(cfg.cycle_eps_bce))
            return F.softplus(logp - log_eps).mean()
        return (-log1mp).mean()

    # -------------------------
    # edge source -> semiring / normal targets
    # -------------------------
    def _edge_logit_to_logT(self, edge_logit: torch.Tensor, cfg: DagmaWGConfig, *, keep_diag: bool) -> torch.Tensor:
        log_p = F.logsigmoid(edge_logit)
        log_p = log_p.masked_fill(self.eye_bool, NEG_INF)
        logT = self._tc_log(log_p, cfg, keep_diag=keep_diag)
        if bool(cfg.clip_logt):
            logT = -F.softplus(-logT)
        return logT

    def _edge_prob_from_edge_logit(self, edge_logit: torch.Tensor, *, keep_diag: bool) -> torch.Tensor:
        P = torch.sigmoid(edge_logit)
        if not keep_diag:
            P = P.masked_fill(self.eye_bool, 0.0)
        return P * self.edge_allowed_mask.to(device=P.device, dtype=P.dtype)

    def _need_semiring_backend(self, cfg: DagmaWGConfig, do_order: bool, do_cycle: bool) -> bool:
        if do_order and ((cfg.order_pos_backend == "semiring") or (cfg.order_neg_backend == "semiring")):
            return True
        if do_cycle and (cfg.cycle_backend == "semiring"):
            return True
        return False

    def _need_normal_backend(self, cfg: DagmaWGConfig, do_order: bool, do_cycle: bool) -> bool:
        if do_order and ((cfg.order_pos_backend == "normal") or (cfg.order_neg_backend == "normal")):
            return True
        if do_cycle and (cfg.cycle_backend == "normal"):
            return True
        return False

    def _order_cycle_gradZ(
        self,
        U: torch.Tensor,
        Z: torch.Tensor,
        cfg: DagmaWGConfig,
        *,
        mu_order_eff: float,
        mu_cycle_eff: float,
    ) -> torch.Tensor:
        if (mu_order_eff == 0.0) and (mu_cycle_eff == 0.0):
            return torch.zeros_like(Z)
        if not cfg.use_gate:
            return torch.zeros_like(Z)

        has_order = self._has_order_supervision()
        if (mu_order_eff != 0.0) and (not has_order):
            mu_order_eff = 0.0
        if (mu_order_eff == 0.0) and (mu_cycle_eff == 0.0):
            return torch.zeros_like(Z)

        odtype = self._get_order_dtype(cfg)
        edge_mask = self.edge_allowed_mask_f32 if odtype == torch.float32 else self.edge_allowed_mask

        do_order = mu_order_eff != 0.0
        do_cycle = mu_cycle_eff != 0.0
        need_semiring = self._need_semiring_backend(cfg, do_order, do_cycle)
        need_normal = self._need_normal_backend(cfg, do_order, do_cycle)

        with torch.enable_grad():
            Z_var = Z.detach().to(dtype=odtype).clone().requires_grad_(True)
            U_fixed = U.detach().to(dtype=odtype)

            if cfg.order_edge_source == "G":
                tg = float(max(cfg.tau_g, 1e-12))
                edge_logit = Z_var / tg
            else:
                if cfg.weight_bounded:
                    W = float(cfg.w_max) * torch.tanh(U_fixed)
                    W = W * edge_mask
                else:
                    W = U_fixed * edge_mask
                tg = float(max(cfg.tau_g, 1e-12))
                G = torch.sigmoid(Z_var / tg) * edge_mask
                A = W * G
                edge_logit = A.abs()

            edge_logit = self._mask_invalid_edge_logits(edge_logit)

            logT_semiring = None
            T_normal = None
            if need_semiring:
                keep_diag_semiring = bool(do_cycle and (cfg.cycle_backend == "semiring"))
                logT_semiring = self._edge_logit_to_logT(edge_logit, cfg, keep_diag=keep_diag_semiring)
            if need_normal:
                keep_diag_normal = bool(do_cycle and (cfg.cycle_backend == "normal"))
                P_prob = self._edge_prob_from_edge_logit(edge_logit, keep_diag=keep_diag_normal)
                T_normal = self._power_sum_normal(P_prob, cfg, keep_diag=keep_diag_normal)

            loss = torch.zeros((), device=Z_var.device, dtype=Z_var.dtype)

            if do_order:
                L_order = self._order_loss_hybrid(
                    logT_semiring=logT_semiring,
                    T_normal=T_normal,
                    cfg=cfg,
                )
                loss = loss + float(mu_order_eff) * L_order

            if do_cycle:
                L_cycle = self._cycle_loss_hybrid(
                    logT_semiring=logT_semiring,
                    T_normal=T_normal,
                    cfg=cfg,
                )
                loss = loss + float(mu_cycle_eff) * L_cycle

            loss.backward()
            if Z_var.grad is None:
                return torch.zeros_like(Z)

            grad = Z_var.grad.detach()
            if grad.dtype != Z.dtype:
                grad = grad.to(dtype=Z.dtype)
            return grad * self.edge_allowed_mask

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

        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        lambda_g_eff = float(cfg.lambda_g) / scale
        lambda_w2_eff = float(cfg.lambda_w2) / scale
        lambda_couple_eff = float(cfg.lambda_couple) / scale

        for it in range(1, int(max_iter) + 1):
            A, W, G, dW_dU, dG_dZ = self._build_WGA(U, Z, cfg)

            S = self._barrier_struct(A, G, cfg)
            invM, grad_hS, info = self._inv_and_grad_h(S, s=float(s), add_eps=1e-16)

            out_domain = (int(info.item()) != 0)
            if not out_domain:
                if torch.any(invM < float(cfg.inv_neg_tol)):
                    out_domain = True
                if not torch.isfinite(invM).all():
                    out_domain = True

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

            rhs = self._rhs(A)
            G_score_A = -float(mu) * rhs
            G_l1_A = float(mu) * float(lambda1_eff) * torch.sign(A)

            if cfg.barrier_on == "A":
                Gobj_A = G_score_A + G_l1_A + grad_hS
                gU = Gobj_A * G * dW_dU
                gZ = Gobj_A * W * dG_dZ if cfg.use_gate else torch.zeros_like(Z)
            else:
                Gobj_A = G_score_A + G_l1_A
                gU = Gobj_A * G * dW_dU
                if cfg.use_gate:
                    gZ = Gobj_A * W * dG_dZ
                    gZ = gZ + (grad_hS * dG_dZ)
                else:
                    gZ = torch.zeros_like(Z)

            if cfg.use_gate and float(lambda_g_eff) != 0.0:
                gZ = gZ + float(mu) * float(lambda_g_eff) * dG_dZ

            if float(lambda_w2_eff) != 0.0:
                gU = gU + float(mu) * float(lambda_w2_eff) * (2.0 * W) * dW_dU

            if cfg.use_gate and float(lambda_couple_eff) != 0.0:
                gU = gU + float(mu) * float(lambda_couple_eff) * (2.0 * W * (1.0 - G)) * dW_dU
                gZ = gZ + float(mu) * float(lambda_couple_eff) * (-(W * W) * dG_dZ)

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

            gradZ_extra = None
            if do_order or do_cycle:
                gradZ_extra = self._order_cycle_gradZ(
                    U,
                    Z,
                    cfg,
                    mu_order_eff=float(mu_order) if do_order else 0.0,
                    mu_cycle_eff=float(mu_cycle) if do_cycle else 0.0,
                )

                if bool(cfg.diag_grad_conflict) and int(cfg.diag_grad_conflict_every) > 0 and (it % int(cfg.diag_grad_conflict_every) == 0):
                    a = (gZ * self.mask_offdiag).flatten()
                    b = (gradZ_extra * self.mask_offdiag).flatten()
                    dot = float((a * b).sum().item())
                    na = float(torch.sqrt((a * a).sum() + 1e-12).item())
                    nb = float(torch.sqrt((b * b).sum() + 1e-12).item())
                    cos = dot / (na * nb + 1e-12)
                    self.vprint(f"[diag grad conflict] it={it}  cos(gZ_main, gZ_extra)={cos:.4g}")

                gZ = gZ + gradZ_extra

            gU = gU * self.edge_allowed_mask
            gZ = gZ * self.edge_allowed_mask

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

            if (cfg.checkpoint is not None) and (it % int(cfg.checkpoint) == 0 or it == max_iter):
                A_ck, W_ck, G_ck, _, _ = self._build_WGA(U, Z, cfg)
                rhs_ck = self._rhs(A_ck)
                dif = self.I - A_ck
                score = 0.5 * torch.trace(dif.T @ rhs_ck)

                S_ck = self._barrier_struct(A_ck, G_ck, cfg)
                h = self._h_value(S_ck, s=float(s))

                L1 = A_ck.abs().sum()
                obj_new = float(mu) * (float(score.item()) + float(lambda1_eff) * float(L1.item())) + float(h.item())

                ord_loss = torch.zeros((), device=U.device, dtype=U.dtype)
                cyc_loss = torch.zeros((), device=U.device, dtype=U.dtype)
                couple = torch.zeros((), device=U.device, dtype=U.dtype)

                if cfg.use_gate and float(lambda_couple_eff) != 0.0:
                    couple = ((1.0 - G_ck) * (W_ck * W_ck)).sum()
                    obj_new = obj_new + float(mu) * float(lambda_couple_eff) * float(couple.item())

                logT_dbg = None
                Tn_dbg = None
                if cfg.use_gate and bool(cfg.log_order_in_checkpoint) and (
                    (self._has_order_supervision() and float(mu_order) != 0.0) or (float(mu_cycle) != 0.0) or bool(cfg.diag_reach_stats)
                ):
                    if cfg.order_edge_source == "G":
                        tg = float(max(cfg.tau_g, 1e-12))
                        edge_logit_dbg = Z / tg
                    else:
                        edge_logit_dbg = A_ck.abs()

                    edge_logit_dbg = self._mask_invalid_edge_logits(edge_logit_dbg)

                    need_semiring = self._need_semiring_backend(cfg, float(mu_order) != 0.0 and self._has_order_supervision(), float(mu_cycle) != 0.0)
                    need_normal = self._need_normal_backend(cfg, float(mu_order) != 0.0 and self._has_order_supervision(), float(mu_cycle) != 0.0)

                    if need_semiring or bool(cfg.diag_reach_stats):
                        keep_diag_dbg = bool((float(mu_cycle) != 0.0) and (cfg.cycle_backend == "semiring"))
                        logT_dbg = self._edge_logit_to_logT(edge_logit_dbg, cfg, keep_diag=keep_diag_dbg)

                    if need_normal:
                        keep_diag_n = bool((float(mu_cycle) != 0.0) and (cfg.cycle_backend == "normal"))
                        P_dbg = self._edge_prob_from_edge_logit(edge_logit_dbg, keep_diag=keep_diag_n)
                        Tn_dbg = self._power_sum_normal(P_dbg, cfg, keep_diag=keep_diag_n)

                    if bool(cfg.diag_reach_stats) and (logT_dbg is not None):
                        p = torch.exp(logT_dbg).masked_fill(self.eye_bool, 0.0)
                        off = p[self.mask_offdiag.bool()]
                        q50 = float(off.quantile(0.5).item()) if off.numel() > 0 else 0.0
                        q90 = float(off.quantile(0.9).item()) if off.numel() > 0 else 0.0
                        q99 = float(off.quantile(0.99).item()) if off.numel() > 0 else 0.0
                        frac = float((off > float(cfg.diag_reach_thresh)).float().mean().item()) if off.numel() > 0 else 0.0
                        self.vprint(f"[diag reach] it={it}  q50={q50:.3g} q90={q90:.3g} q99={q99:.3g} frac>{cfg.diag_reach_thresh}={frac:.3g}")

                    if self._has_order_supervision() and float(mu_order) != 0.0:
                        ord_loss = self._order_loss_hybrid(logT_semiring=logT_dbg, T_normal=Tn_dbg, cfg=cfg)
                        obj_new = obj_new + float(mu_order) * float(ord_loss.item())

                    if float(mu_cycle) != 0.0:
                        cyc_loss = self._cycle_loss_hybrid(logT_semiring=logT_dbg, T_normal=Tn_dbg, cfg=cfg)
                        obj_new = obj_new + float(mu_cycle) * float(cyc_loss.item())

                self.vprint(
                    f"[inner {it}] mu={mu:g} s={s:g} lr={lr:.2e}  "
                    f"score={float(score.item()):.4g}  h={float(h.item()):.4g}  "
                    f"ord={float(ord_loss.item()):.4g}  cyc={float(cyc_loss.item()):.4g}  "
                    f"cpl={float(couple.item()):.4g}  obj={float(obj_new):.4g}  "
                    f"barrier_on={cfg.barrier_on}"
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

        if order_O is not None and order_M is not None and (
            float(cfg.mu_order) != 0.0 or bool(cfg.hard_forbid_direct_from_order)
        ):
            self.set_order_supervision(order_O, order_M, cfg)
        else:
            self.clear_order_supervision()

        if isinstance(cfg.s, (float, int)):
            s_list = [float(cfg.s)] * int(cfg.T)
        else:
            s_list = list(map(float, cfg.s))
            if len(s_list) < int(cfg.T):
                s_list = s_list + [s_list[-1]] * (int(cfg.T) - len(s_list))

        U = torch.zeros((self.d, self.d), device=self.work_device, dtype=self.dtype)
        if cfg.use_gate:
            Z = torch.full((self.d, self.d), float(cfg.z_init_offdiag), device=self.work_device, dtype=self.dtype)
        else:
            Z = torch.zeros((self.d, self.d), device=self.work_device, dtype=self.dtype)
        self._enforce_diag_(U, Z, cfg)

        mu = float(cfg.mu_init) * float(self._cov_scale_factor)
        mu_order = float(cfg.mu_order)
        mu_cycle = float(cfg.mu_cycle)

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if (t == int(cfg.T) - 1) else int(cfg.warm_iter)
            s_t = float(s_list[t])
            lr_t = float(cfg.lr)

            self.vprint(
                f"\n[outer {t+1}/{cfg.T}] start mu={mu:g}  mu_order={mu_order:g}  mu_cycle={mu_cycle:g}  "
                f"s={s_t:g}  steps={inner_iters}  lr={lr_t:.2e}  "
                f"lambda1={cfg.lambda1:g} (eff={cfg.lambda1/float(self._cov_scale_factor):g})  "
                f"cov_scale={cfg.cov_scale} (factor={self._cov_scale_factor:.3g})  "
                f"barrier_on={cfg.barrier_on}  z_init_offdiag={cfg.z_init_offdiag:g}"
            )

            success = False
            for r in range(int(cfg.max_retry)):
                U_new, Z_new, ok, _ = self.minimize(
                    U,
                    Z,
                    mu=mu,
                    mu_order=mu_order,
                    mu_cycle=mu_cycle,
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

        with torch.no_grad():
            A, W, G, _, _ = self._build_WGA(U, Z, cfg)
            self.A_raw_est = A.clone()
            A_out = A.clone()
            A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0

        self.A_est = A_out
        self.W_est = W
        self.G_est = G
        return A_out.to(return_device)
