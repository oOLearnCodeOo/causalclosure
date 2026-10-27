# nonlinear_v9_dagma_wg_order_cycle_weightgate.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e30

# ============================================================
# 0) Config
# ============================================================
@dataclass
class DagmaNonlinearWGConfig:
    # ===== outer loop (DAGMA-style) =====
    T: int = 5
    mu_init: float = 1.0
    mu_factor: float = 0.1
    s: Union[List[float], float] = (1.0, 0.9, 0.8, 0.7, 0.6)

    # ===== inner loop =====
    warm_iter: int = 30000
    max_iter: int = 60000
    lr: float = 1e-2
    checkpoint: int = 1000
    tol: float = 1e-6

    # ===== Adam =====
    beta_1: float = 0.99
    beta_2: float = 0.999
    adam_eps: float = 1e-8

    # ===== retry strategy (outer-stage retry) =====
    s_increase: float = 0.1
    lr_shrink: float = 0.5
    max_retry: int = 30

    # ===== domain/backtrack =====
    inv_neg_tol: float = 0.0
    lr_min: float = 1e-16
    backtrack_max: int = 50

    # ===== gate =====
    use_gate: bool = True
    tau_g: float = 1.0
    z_diag: float = -20.0  # keep self-loop prob near 0
    g_init: float = 0.05   # off-diagonal init prob

    # NEW: residual gate floor to avoid cutting gradients completely
    gate_eps: float = 0.0  # e.g. 0.05 helps "init_decoder_zero" not stuck

    # ===== decoder =====
    hidden: int = 16
    init_decoder_zero: bool = False  # NOTE: if True, we still keep it trainable (see decoder init)
    init_decoder_scale: float = 1e-3  # tiny init scale (used when init_decoder_zero=False)

    # activation for decoder
    act: Literal["leaky_relu", "silu", "elu"] = "leaky_relu"
    leaky_slope: float = 0.01

    # ===== data loss =====
    data_loss: Literal["mse", "log_mse"] = "mse"

    # ===== L1 regs (all INSIDE mu * (...)) =====
    lambda_A_l1: float = 0.01
    lambda_G_l1: float = 0.0
    lambda_dec_l1: float = 0.0  # L1 on decoder fc1 weights

    # ===== log-det barrier targets =====
    barrier_on: Literal["A", "G", "both", "none"] = "both"
    barrier_w_A: float = 1.0
    barrier_w_G: float = 1.0
    w_threshold: float = 0.1

    # ===== ORDER options (scheduled by mu_order) =====
    mu_order: float = 0.0
    mu_order_factor: float = 1.0
    order_every: int = 1
    order_edge_source: Literal["G", "A"] = "G"
    order_or_tau: float = 0.1
    order_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    order_eps_bce: float = 1e-4
    order_balance: bool = True

    # ===== CYCLE options (scheduled by mu_cycle) =====
    mu_cycle: float = 0.0
    mu_cycle_factor: float = 1.0
    cycle_every: int = 1
    cycle_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    cycle_eps_bce: float = 1e-4

    # ===== closure backend =====
    clip_logt: bool = True
    tc_backend: Literal["floyd", "squaring", "auto"] = "auto"
    tc_auto_threshold: int = 64
    order_dtype: Literal["float32", "float64"] = "float32"

    # ===== cache order stats =====
    order_cache: bool = True
    order_cache_drop_raw: bool = True

    verbose: bool = True

# ============================================================
# 1) Decoder: Weight-Gated Per-Node MLP (NO X ∘ m)
#    Gate acts on fc1 columns: W1_j[:, i] *= G_prob[i, j]
# ============================================================
class WeightGatedPerNodeMLP(nn.Module):
    """
    For each node j: y_j = MLP_j(X), but gate is applied to fc1 weights per-input-dimension:
        W1[j, :, i] <- W1[j, :, i] * m[i,j]
    So we do NOT build X_masked = X ∘ m.

    Vectorized forward via batched bmm:
      X: [n, d]
      W1: [d, h, d]
      b1: [d, h]
      W2: [d, h]
      b2: [d]
      m:  [d, d]  (i -> j)
    """

    def __init__(
        self,
        d: int,
        hidden: int = 16,
        *,
        init_zero: bool = False,
        init_scale: float = 1e-3,
        act: str = "leaky_relu",
        leaky_slope: float = 0.01,
    ):
        super().__init__()
        self.d = int(d)
        self.hidden = int(hidden)
        self.act = str(act)
        self.leaky_slope = float(leaky_slope)

        # Parameters packed for vectorization
        # W1[j, h, i], b1[j, h], W2[j, h], b2[j]
        self.W1 = nn.Parameter(torch.empty(self.d, self.hidden, self.d))
        self.b1 = nn.Parameter(torch.zeros(self.d, self.hidden))
        self.W2 = nn.Parameter(torch.empty(self.d, self.hidden))
        self.b2 = nn.Parameter(torch.zeros(self.d))

        self.reset_parameters(init_zero=init_zero, init_scale=init_scale)

    @torch.no_grad()
    def reset_parameters(self, *, init_zero: bool, init_scale: float) -> None:
        if init_zero:
            # "safe zero": keep fc1 at 0 for stability, but W2 small random so gradients can flow to W1.
            self.W1.zero_()
            self.b1.zero_()
            nn.init.normal_(self.W2, mean=0.0, std=float(max(init_scale, 1e-4)))
            self.b2.zero_()
        else:
            # tiny init (stable but trainable)
            s = float(max(init_scale, 1e-8))
            nn.init.normal_(self.W1, mean=0.0, std=s)
            self.b1.zero_()
            nn.init.normal_(self.W2, mean=0.0, std=s)
            self.b2.zero_()

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.act == "silu":
            return F.silu(x)
        if self.act == "elu":
            return F.elu(x)
        # default leaky_relu
        return F.leaky_relu(x, negative_slope=self.leaky_slope)

    def forward(self, X: torch.Tensor, G_prob: torch.Tensor, *, gate_eps: float = 0.0) -> torch.Tensor:
        """
        X: [n,d]
        G_prob: [d,d] (i->j)
        Return: [n,d]
        """
        n, d = X.shape
        assert d == self.d

        # residual gate floor (optional): m_eff = eps + (1-eps)*m
        eps = float(max(gate_eps, 0.0))
        if eps > 0.0:
            m_eff = eps + (1.0 - eps) * G_prob
        else:
            m_eff = G_prob

        # Gate columns of W1: for node j, scale input i by m[i,j]
        # W1: [j,h,i], m_eff.T: [j,i]
        W1_gated = self.W1 * m_eff.T.unsqueeze(1)  # [d,h,d]

        # Batched linear: for each j, H_j = X @ W1_gated[j].T + b1[j]
        Xb = X.unsqueeze(0).expand(self.d, -1, -1)             # [d,n,d] (view)
        Wb = W1_gated.permute(0, 2, 1).contiguous()            # [d,d,h]
        H = torch.bmm(Xb, Wb).permute(1, 0, 2)                 # [n,d,h]
        H = H + self.b1.unsqueeze(0)                           # [n,d,h]
        A = self._activate(H)                                  # [n,d,h]

        # Output: y_j = sum_h A[n,j,h] * W2[j,h] + b2[j]
        Y = (A * self.W2.unsqueeze(0)).sum(dim=2) + self.b2.unsqueeze(0)  # [n,d]
        return Y

    def fc1_l1_reg(self) -> torch.Tensor:
        return self.W1.abs().sum()

    def fc1_to_Wmag(self) -> torch.Tensor:
        """
        induced weight magnitude matrix W_mag[i,j] = || W1_j[:, i] ||_2
        Here W1 is raw (ungated). Effective magnitude is W_mag * G_prob (handled outside).
        """
        # W1: [j,h,i] -> l2 over h => [j,i]
        col_l2 = torch.sqrt((self.W1 * self.W1).sum(dim=1) + 1e-12)  # [d,d] (j,i)
        W_mag = col_l2.T.contiguous()  # [i,j]
        return W_mag

# ============================================================
# 2) Nonlinear DAGMA-WG with ORDER + CYCLE
# ============================================================
class DagmaTorchNonlinearWGOrderCycle:
    def __init__(
        self,
        d: int,
        device: torch.device,
        dtype: torch.dtype = torch.float64,
        verbose: bool = True,
        hidden: int = 16,
        init_decoder_zero: bool = False,
        init_decoder_scale: float = 1e-3,
        act: str = "leaky_relu",
        leaky_slope: float = 0.01,
    ):
        self.d = int(d)
        self.device = device
        self.dtype = dtype
        self.vprint = print if verbose else (lambda *a, **k: None)

        self.I = torch.eye(self.d, device=device, dtype=dtype)
        self.eye_bool = torch.eye(self.d, device=device, dtype=torch.bool)
        self.mask_offdiag = (torch.ones((self.d, self.d), device=device, dtype=dtype) - self.I)
        self.mask_offdiag_f32 = self.mask_offdiag.to(torch.float32)

        # params
        self.Z = torch.zeros((self.d, self.d), device=device, dtype=dtype, requires_grad=True)

        self.decoder = WeightGatedPerNodeMLP(
            self.d,
            hidden=int(hidden),
            init_zero=bool(init_decoder_zero),
            init_scale=float(init_decoder_scale),
            act=str(act),
            leaky_slope=float(leaky_slope),
        ).to(device=device, dtype=dtype)

        # order supervision (raw)
        self.order_O: Optional[torch.Tensor] = None
        self.order_M: Optional[torch.Tensor] = None
        # cached stats
        self._ord_s: Optional[torch.Tensor] = None
        self._ord_n: Optional[torch.Tensor] = None
        self._ord_denom: Optional[torch.Tensor] = None
        self._ord_pos_weight: Optional[torch.Tensor] = None

        # outputs
        self.A_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None
        self.W_mag_est: Optional[torch.Tensor] = None

    # -------------------------
    # helpers
    # -------------------------
    def _get_order_dtype(self, cfg: DagmaNonlinearWGConfig) -> torch.dtype:
        return torch.float32 if cfg.order_dtype == "float32" else self.dtype

    @torch.no_grad()
    def _enforce_Z_diag_(self, cfg: DagmaNonlinearWGConfig) -> None:
        self.Z.mul_(self.mask_offdiag)
        if cfg.use_gate:
            self.Z.fill_diagonal_(float(cfg.z_diag))
        else:
            self.Z.fill_diagonal_(0.0)

    def _build_G_prob(self, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        if not cfg.use_gate:
            return self.mask_offdiag
        tg = float(max(cfg.tau_g, 1e-12))
        G = torch.sigmoid(self.Z / tg).to(dtype=self.dtype)
        return (G * self.mask_offdiag)

    def _build_A_Wmag_G(self, cfg: DagmaNonlinearWGConfig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        G_prob = self._build_G_prob(cfg)
        W_mag = self.decoder.fc1_to_Wmag()
        A = (W_mag * G_prob) * self.mask_offdiag
        return A, W_mag, G_prob

    # -------------------------
    # losses: data
    # -------------------------
    @staticmethod
    def _log_mse_loss(X_hat: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        n, d = X.shape
        mse_sum = torch.sum((X_hat - X) ** 2)
        return 0.5 * float(d) * torch.log(mse_sum / float(n) + 1e-12)

    def _data_loss(self, X_hat: torch.Tensor, X: torch.Tensor, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        if cfg.data_loss == "log_mse":
            return self._log_mse_loss(X_hat, X)
        return F.mse_loss(X_hat, X)

    # -------------------------
    # log-det barrier + domain check
    # -------------------------
    @torch.no_grad()
    def _invM_info(self, M: torch.Tensor, add_eps: float = 1e-16) -> Tuple[torch.Tensor, torch.Tensor]:
        invM, info = torch.linalg.inv_ex(M)
        invM = invM + float(add_eps)
        return invM, info

    @torch.no_grad()
    def _h_value(self, A: torch.Tensor, s: float) -> torch.Tensor:
        M = float(s) * self.I - (A * A)
        sign, logabsdet = torch.linalg.slogdet(M)
        return -logabsdet + float(self.d) * math.log(float(s))

    @torch.no_grad()
    def _in_domain(self, cfg: DagmaNonlinearWGConfig, s: float) -> bool:
        if cfg.barrier_on == "none":
            return True

        A, _, G = self._build_A_Wmag_G(cfg)

        ok = True
        if cfg.barrier_on in ("A", "both"):
            M = float(s) * self.I - (A * A)
            invM, info = self._invM_info(M)
            if int(info.item()) != 0:
                ok = False
            if ok and torch.any(invM < float(cfg.inv_neg_tol)):
                ok = False
            if ok and (not torch.isfinite(invM).all()):
                ok = False

        if ok and cfg.barrier_on in ("G", "both"):
            M = float(s) * self.I - (G * G)
            invM, info = self._invM_info(M)
            if int(info.item()) != 0:
                ok = False
            if ok and torch.any(invM < float(cfg.inv_neg_tol)):
                ok = False
            if ok and (not torch.isfinite(invM).all()):
                ok = False

        return ok

    # -------------------------
    # ORDER/CYCLE: closure utils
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
            path2 = logT_nd.unsqueeze(2) + logT_nd.unsqueeze(0)      # (d,d,d)
            log_paths = tau_ * torch.logsumexp(path2 / tau_, dim=1)  # (d,d)
            logT = self._log_or(logT, log_paths, tau=tau_)
            if not keep_diag:
                logT = logT.masked_fill(self.eye_bool, NEG_INF)
        return logT

    def _tc_log(self, log_p: torch.Tensor, cfg: DagmaNonlinearWGConfig, *, keep_diag: bool) -> torch.Tensor:
        backend = cfg.tc_backend
        if backend == "auto":
            if (self.device.type == "cuda") and (self.d <= int(cfg.tc_auto_threshold)):
                backend = "squaring"
            else:
                backend = "floyd"
        if backend == "squaring":
            return self._tc_log_squaring(log_p, tau=float(cfg.order_or_tau), keep_diag=keep_diag)
        return self._tc_log_floyd(log_p, tau=float(cfg.order_or_tau), keep_diag=keep_diag)

    def _edge_logit_to_logT(self, edge_logit: torch.Tensor, cfg: DagmaNonlinearWGConfig, *, keep_diag: bool) -> torch.Tensor:
        log_p = F.logsigmoid(edge_logit)
        log_p = log_p.masked_fill(self.eye_bool, NEG_INF)
        logT = self._tc_log(log_p, cfg, keep_diag=keep_diag)
        if bool(cfg.clip_logt):
            logT = -F.softplus(-logT)  # <=0
        return logT

    # -------------------------
    # ORDER supervision cache
    # -------------------------
    def clear_order_supervision(self) -> None:
        self.order_O = None
        self.order_M = None
        self._ord_s = None
        self._ord_n = None
        self._ord_denom = None
        self._ord_pos_weight = None

    def _has_order_supervision(self) -> bool:
        if self._ord_denom is not None and float(self._ord_denom.item()) >= 1.0:
            return True
        if self.order_O is not None and self.order_M is not None:
            return True
        return False

    @torch.no_grad()
    def prepare_order_stats(self, G_obs: torch.Tensor, Mask: torch.Tensor) -> None:
        y = G_obs.to(device=self.device, dtype=self.dtype)
        m = (Mask.to(device=self.device) > 0).to(dtype=self.dtype)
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

    def set_order_supervision(self, order_O: torch.Tensor, order_M: torch.Tensor, cfg: DagmaNonlinearWGConfig) -> None:
        if order_O is None or order_M is None:
            self.clear_order_supervision()
            return
        O = order_O.to(device=self.device, dtype=self.dtype)
        M = order_M.to(device=self.device, dtype=self.dtype)
        self.order_O = O
        self.order_M = M
        if cfg.order_cache:
            self.prepare_order_stats(O, M)
            if cfg.order_cache_drop_raw:
                self.order_O = None
                self.order_M = None

    # -------------------------
    # ORDER/CYCLE losses from logT
    # -------------------------
    def _order_loss_from_Tlogp(self, T_logp: torch.Tensor, *, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        if self._ord_denom is None or float(self._ord_denom.item()) < 1.0:
            return torch.zeros((), device=T_logp.device, dtype=T_logp.dtype)

        s_ij = self._ord_s.to(device=T_logp.device, dtype=T_logp.dtype)
        n_ij = self._ord_n.to(device=T_logp.device, dtype=T_logp.dtype)
        denom = self._ord_denom.to(device=T_logp.device, dtype=T_logp.dtype)

        pos_w = float(self._ord_pos_weight.item()) if (cfg.order_balance and self._ord_pos_weight is not None) else 1.0

        eps_prob = min(float(cfg.order_eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(T_logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        valid = (n_ij > 0)
        logp = torch.where(valid, logp, torch.zeros_like(logp))
        log1mp = torch.where(valid, log1mp, torch.zeros_like(log1mp))

        mode = str(cfg.order_loss_mode)
        if mode == "bce_logits":
            z = logp - log1mp
            loss_ij = (pos_w * s_ij) * F.softplus(-z) + (n_ij - s_ij) * F.softplus(z)
            return loss_ij.sum() / denom

        if mode == "softplus_logp":
            log_eps = math.log(float(cfg.order_eps_bce))
            loss_ij = (pos_w * s_ij) * F.softplus(log1mp - log_eps) + (n_ij - s_ij) * F.softplus(logp - log_eps)
            return loss_ij.sum() / denom

        loss_ij = (pos_w * s_ij) * (-logp) + (n_ij - s_ij) * (-log1mp)
        return loss_ij.sum() / denom

    def _cycle_loss_from_Tlogp(self, T_logp: torch.Tensor, *, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        logp = torch.diagonal(T_logp, 0)
        eps_prob = min(float(cfg.cycle_eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        mode = str(cfg.cycle_loss_mode)
        if mode == "bce_logits":
            z = logp - log1mp
            return F.softplus(z).mean()
        if mode == "softplus_logp":
            log_eps = math.log(float(cfg.cycle_eps_bce))
            return F.softplus(logp - log_eps).mean()
        return (-log1mp).mean()

    # -------------------------
    # objective (autograd)
    # -------------------------
    def _objective(
        self,
        X: torch.Tensor,
        cfg: DagmaNonlinearWGConfig,
        *,
        mu: float,
        mu_order: float,
        mu_cycle: float,
        s: float,
        it: int,
    ) -> Tuple[torch.Tensor, dict]:
        A, W_mag, G = self._build_A_Wmag_G(cfg)
        X_hat = self.decoder(X, G, gate_eps=float(cfg.gate_eps))

        L_data = self._data_loss(X_hat, X, cfg)

        L1_A = A.abs().sum()
        L1_G = G.abs().sum()
        L1_dec = self.decoder.fc1_l1_reg()

        hA = torch.zeros((), device=self.device, dtype=self.dtype)
        hG = torch.zeros((), device=self.device, dtype=self.dtype)
        if cfg.barrier_on in ("A", "both"):
            hA = self._h_value(A, s=float(s)) * float(cfg.barrier_w_A)
        if cfg.barrier_on in ("G", "both"):
            hG = self._h_value(G, s=float(s)) * float(cfg.barrier_w_G)

        ord_loss = torch.zeros((), device=self.device, dtype=self.dtype)
        cyc_loss = torch.zeros((), device=self.device, dtype=self.dtype)

        do_order = (cfg.use_gate and (mu_order != 0.0) and self._has_order_supervision()
                    and int(cfg.order_every) > 0 and (it % int(cfg.order_every) == 0))
        do_cycle = (cfg.use_gate and (mu_cycle != 0.0)
                    and int(cfg.cycle_every) > 0 and (it % int(cfg.cycle_every) == 0))

        if do_order or do_cycle:
            odtype = self._get_order_dtype(cfg)
            mask = self.mask_offdiag_f32 if odtype == torch.float32 else self.mask_offdiag

            if cfg.order_edge_source == "G":
                tg = float(max(cfg.tau_g, 1e-12))
                edge_logit = (self.Z.to(dtype=odtype) / tg) * mask
            else:
                edge_logit = A.detach().to(dtype=odtype).abs() * mask

            keep_diag = bool(do_cycle)
            logT = self._edge_logit_to_logT(edge_logit, cfg, keep_diag=keep_diag)

            if do_order:
                ord_loss = self._order_loss_from_Tlogp(logT, cfg=cfg)
            if do_cycle:
                cyc_loss = self._cycle_loss_from_Tlogp(logT, cfg=cfg)

        obj = (
            float(mu) * (
                L_data
                + float(cfg.lambda_A_l1) * L1_A
                + float(cfg.lambda_G_l1) * L1_G
                + float(cfg.lambda_dec_l1) * L1_dec
            )
            + hA + hG
            + float(mu_order) * ord_loss.to(dtype=self.dtype)
            + float(mu_cycle) * cyc_loss.to(dtype=self.dtype)
        )

        info = dict(
            L_data=L_data.detach(),
            L1_A=L1_A.detach(),
            L1_G=L1_G.detach(),
            L1_dec=L1_dec.detach(),
            hA=hA.detach(),
            hG=hG.detach(),
            ord=ord_loss.detach().to(dtype=self.dtype),
            cyc=cyc_loss.detach().to(dtype=self.dtype),
        )
        return obj, info

    # -------------------------
    # custom Adam step (rollback-friendly)
    # -------------------------
    @torch.no_grad()
    def _adam_step_params(
        self,
        params: List[torch.Tensor],
        grads: List[Optional[torch.Tensor]],
        m: List[torch.Tensor],
        v: List[torch.Tensor],
        beta1: float,
        beta2: float,
        beta1_pow: float,
        beta2_pow: float,
        eps: float,
    ) -> List[torch.Tensor]:
        steps: List[torch.Tensor] = []
        for p, g, mi, vi in zip(params, grads, m, v):
            if g is None:
                steps.append(torch.zeros_like(p))
                continue
            mi.mul_(beta1).add_(g, alpha=(1.0 - beta1))
            vi.mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
            m_hat = mi / (1.0 - beta1_pow)
            v_hat = vi / (1.0 - beta2_pow)
            step = m_hat / (torch.sqrt(v_hat) + float(eps))
            steps.append(step)
        return steps

    # -------------------------
    # minimize one outer stage (with in-domain backtracking)
    # -------------------------
    def minimize(
        self,
        X: torch.Tensor,
        cfg: DagmaNonlinearWGConfig,
        *,
        mu: float,
        mu_order: float,
        mu_cycle: float,
        s: float,
        max_iter: int,
        lr: float,
    ) -> Tuple[bool, float]:
        params: List[torch.Tensor] = [self.Z] + [p for p in self.decoder.parameters() if p.requires_grad]
        m = [torch.zeros_like(p) for p in params]
        v = [torch.zeros_like(p) for p in params]

        beta1_pow = 1.0
        beta2_pow = 1.0

        obj_prev = torch.tensor(1e16, device=self.device, dtype=self.dtype)

        self._enforce_Z_diag_(cfg)
        if not self._in_domain(cfg, s=float(s)):
            return False, float(lr)

        # --------------------------------------------
        # KEY CHANGE:
        # lr_base: every backtrack step starts from this "target lr"
        # lr_used_last: used only for printing/returning, no longer permanently lowers lr_base
        # --------------------------------------------
        lr_base = float(lr)
        lr_used_last = lr_base

        for it in range(1, int(max_iter) + 1):
            for p in params:
                if p.grad is not None:
                    p.grad = None

            obj, info = self._objective(
                X, cfg,
                mu=float(mu),
                mu_order=float(mu_order),
                mu_cycle=float(mu_cycle),
                s=float(s),
                it=int(it),
            )
            obj.backward()

            grads = [p.grad.detach() if p.grad is not None else None for p in params]

            beta1_pow *= float(cfg.beta_1)
            beta2_pow *= float(cfg.beta_2)

            steps = self._adam_step_params(
                params, grads, m, v,
                beta1=float(cfg.beta_1),
                beta2=float(cfg.beta_2),
                beta1_pow=float(beta1_pow),
                beta2_pow=float(beta2_pow),
                eps=float(cfg.adam_eps),
            )

            # each step tries starting from lr_base (does not inherit the previous step's shrink)
            lr_try = lr_base
            ok_domain = False
            lr_used = None

            for _bt in range(int(cfg.backtrack_max)):
                with torch.no_grad():
                    for p, st in zip(params, steps):
                        p.add_(st, alpha=-float(lr_try))
                    self._enforce_Z_diag_(cfg)

                if self._in_domain(cfg, s=float(s)):
                    ok_domain = True
                    lr_used = float(lr_try)
                    break

                # rollback
                with torch.no_grad():
                    for p, st in zip(params, steps):
                        p.add_(st, alpha=+float(lr_try))
                    self._enforce_Z_diag_(cfg)

                lr_try *= 0.5
                if lr_try <= float(cfg.lr_min):
                    break

            if not ok_domain:
                # failure: return False, and also return the most recent successfully used lr (so you can see whether an extreme shrink occurred)
                return False, float(lr_used_last)

            lr_used_last = float(lr_used)

            if (cfg.checkpoint is not None) and (it % int(cfg.checkpoint) == 0 or it == max_iter):
                obj_new = obj.detach()
                self.vprint(
                    f"[inner {it}] mu={mu:g} s={s:g} lr={lr_used_last:.2e}  "
                    f"data={float(info['L_data']):.4g}  "
                    f"hA={float(info['hA']):.4g} hG={float(info['hG']):.4g}  "
                    f"ord={float(info['ord']):.4g} cyc={float(info['cyc']):.4g}  "
                    f"obj={float(obj_new):.4g}"
                )
                rel = torch.abs((obj_prev - obj_new) / obj_prev)
                if float(rel.item()) <= float(cfg.tol):
                    break
                obj_prev = obj_new

        return True, float(lr_used_last)

    # -------------------------
    # fit (outer loop)
    # -------------------------
    def fit(
        self,
        X: torch.Tensor,
        cfg: DagmaNonlinearWGConfig,
        *,
        order_O: Optional[torch.Tensor] = None,
        order_M: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        X = X.to(self.device, dtype=self.dtype)

        if order_O is not None and order_M is not None:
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

        # init Z (make G small but not zero)
        with torch.no_grad():
            if cfg.use_gate:
                g0 = float(cfg.g_init)
                g0 = min(max(g0, 1e-6), 1.0 - 1e-6)
                z0 = float(cfg.tau_g) * math.log(g0 / (1.0 - g0))
                self.Z.fill_(z0)
            else:
                self.Z.zero_()
        self._enforce_Z_diag_(cfg)

        mu = float(cfg.mu_init)
        mu_order = float(cfg.mu_order)
        mu_cycle = float(cfg.mu_cycle)

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if (t == int(cfg.T) - 1) else int(cfg.warm_iter)
            s_t = float(s_list[t])
            lr_t = float(cfg.lr)

            self.vprint(
                f"\n[outer {t+1}/{cfg.T}] start mu={mu:g} mu_order={mu_order:g} mu_cycle={mu_cycle:g} "
                f"s={s_t:g} steps={inner_iters} lr={lr_t:.2e} barrier_on={cfg.barrier_on} g_init={cfg.g_init:g} gate_eps={cfg.gate_eps:g}"
            )

            success = False
            for r in range(int(cfg.max_retry)):
                ok, lr_out = self.minimize(
                    X, cfg,
                    mu=mu,
                    mu_order=mu_order,
                    mu_cycle=mu_cycle,
                    s=s_t,
                    max_iter=inner_iters,
                    lr=lr_t,
                )
                if ok:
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
            A, W_mag, G = self._build_A_Wmag_G(cfg)
            A_out = A.clone()
            A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0
            self.A_est = A_out
            self.G_est = G.clone()
            self.W_mag_est = W_mag.clone()

        return self.A_est