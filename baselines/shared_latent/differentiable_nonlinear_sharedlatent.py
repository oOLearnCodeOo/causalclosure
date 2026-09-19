
# differentiable_nonlinear_sharedlatent.py
from __future__ import annotations

import math
from typing import List, Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from differentiable_nonlinear_classical import DagmaNonlinearWGConfig, NEG_INF


# ============================================================
# Shared-latent decoder (W1 is GENERATED from a shared latent H)
# ============================================================
class SharedLatentWeightGatedPerNodeMLP(nn.Module):
    """
    Same per-node MLP form as the classical decoder, but the first-layer weights W1 are provided
    externally (generated from shared latent).

    Parameters (trainable):
      - b1: [d,h]
      - W2: [d,h]
      - b2: [d]

    Forward expects:
      - X: [n,d]
      - W1: [d,h,d]  (destination-first: W1[j,h,i])
      - G_prob: [d,d]
    """

    def __init__(
        self,
        d: int,
        hidden: int,
        *,
        init_zero: bool,
        init_scale: float,
        act: str = "leaky_relu",
        leaky_slope: float = 0.01,
    ):
        super().__init__()
        self.d = int(d)
        self.hidden = int(hidden)
        self.act = str(act)
        self.leaky_slope = float(leaky_slope)

        self.b1 = nn.Parameter(torch.zeros(self.d, self.hidden))
        self.W2 = nn.Parameter(torch.empty(self.d, self.hidden))
        self.b2 = nn.Parameter(torch.zeros(self.d))

        self.reset_parameters(init_zero=init_zero, init_scale=init_scale)

    @torch.no_grad()
    def reset_parameters(self, *, init_zero: bool, init_scale: float) -> None:
        # W1 is external; only init W2/biases here.
        if init_zero:
            self.b1.zero_()
            nn.init.normal_(self.W2, mean=0.0, std=float(max(init_scale, 1e-4)))
            self.b2.zero_()
        else:
            s = float(max(init_scale, 1e-8))
            self.b1.zero_()
            nn.init.normal_(self.W2, mean=0.0, std=s)
            self.b2.zero_()

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.act == "silu":
            return F.silu(x)
        if self.act == "elu":
            return F.elu(x)
        return F.leaky_relu(x, negative_slope=self.leaky_slope)

    def forward(
        self,
        X: torch.Tensor,
        W1: torch.Tensor,
        G_prob: torch.Tensor,
        *,
        gate_eps: float = 0.0,
    ) -> torch.Tensor:
        """
        X: [n,d]
        W1: [d,h,d] (W1[j,h,i])
        G_prob: [d,d] (i->j)
        """
        n, d = X.shape
        if d != self.d:
            raise ValueError(f"X has d={d}, but decoder was built with d={self.d}")
        if W1.shape != (self.d, self.hidden, self.d):
            raise ValueError(f"W1 has shape {tuple(W1.shape)}, expected {(self.d, self.hidden, self.d)}")
        if G_prob.shape != (self.d, self.d):
            raise ValueError(f"G_prob has shape {tuple(G_prob.shape)}, expected {(self.d, self.d)}")

        eps = float(max(gate_eps, 0.0))
        if eps > 0.0:
            m_eff = eps + (1.0 - eps) * G_prob
        else:
            m_eff = G_prob

        # gate columns of W1: W1[j,:,i] *= m[i,j]
        W1_gated = W1 * m_eff.T.unsqueeze(1)  # [d,h,d]

        # Batched linear: for each j, H_j = X @ W1_gated[j].T + b1[j]
        Xb = X.unsqueeze(0).expand(self.d, -1, -1)          # [d,n,d]
        Wb = W1_gated.permute(0, 2, 1).contiguous()         # [d,d,h]
        H = torch.bmm(Xb, Wb).permute(1, 0, 2)              # [n,d,h]
        H = H + self.b1.unsqueeze(0)                        # [n,d,h]
        A = self._activate(H)                               # [n,d,h]

        Y = (A * self.W2.unsqueeze(0)).sum(dim=2) + self.b2.unsqueeze(0)  # [n,d]
        return Y


# ============================================================
# Shared-latent nonlinear WG-DAGMA (ORDER + CYCLE)
# ============================================================
class DagmaTorchNonlinearWGOrderCycleSharedLatent:
    """
    Shared-latent nonlinear WG-DAGMA:

      A edge (i->j) has a latent vector H[i,j,:] (k-dim).
      From the SAME latent:
        - Z[i,j] = <H[i,j,:], z_head> + b_z        (gate logit)
        - W1[j,:,i] = <H[i,j,:], w_head> + b_w     (fc1 column vector, size hidden)

      So ORDER/CYCLE supervision on Z can also influence W1 through the shared H.

    We keep:
      - sparsity penalty only on A:  mu * lambda_A_l1 * |A|_1
      - (lambda_G_l1, lambda_dec_l1 are not used and not present)
    """

    def __init__(
        self,
        d: int,
        device: torch.device,
        dtype: torch.dtype = torch.float64,
        verbose: bool = True,
    ):
        self.d = int(d)
        self.device = device
        self.dtype = dtype
        self.vprint = print if verbose else (lambda *a, **k: None)

        self.I = torch.eye(self.d, device=device, dtype=dtype)
        self.eye_bool = torch.eye(self.d, device=device, dtype=torch.bool)
        self.mask_offdiag = (torch.ones((self.d, self.d), device=device, dtype=dtype) - self.I)
        self.mask_offdiag_f32 = self.mask_offdiag.to(torch.float32)

        # shared-latent params (created in fit)
        self.H: Optional[torch.Tensor] = None              # [d,d,k]
        self.w_head: Optional[torch.Tensor] = None         # [k,hidden]
        self.b_w: Optional[torch.Tensor] = None            # [hidden]
        self.z_head: Optional[torch.Tensor] = None         # [k]
        self.b_z: Optional[torch.Tensor] = None            # scalar

        self.learn_heads: bool = True
        self.head_lr_mult: float = 0.1
        self.latent_dim: int = 1
        self.hidden: int = 16

        # decoder (created in fit)
        self.decoder: Optional[SharedLatentWeightGatedPerNodeMLP] = None

        # order supervision cache (same as classical)
        self.order_O: Optional[torch.Tensor] = None
        self.order_M: Optional[torch.Tensor] = None
        self._ord_s: Optional[torch.Tensor] = None
        self._ord_n: Optional[torch.Tensor] = None
        self._ord_denom: Optional[torch.Tensor] = None
        self._ord_pos_weight: Optional[torch.Tensor] = None

        # outputs
        self.A_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None
        self.W_mag_est: Optional[torch.Tensor] = None
        self.Z_est: Optional[torch.Tensor] = None  # optional: final Z (for debugging)

    # -------------------------
    # init shared latent params
    # -------------------------
    def _init_params(
        self,
        cfg: DagmaNonlinearWGConfig,
        *,
        latent_dim: int,
        learn_heads: bool,
        head_lr_mult: float,
        head_init_std: float,
        latent_init_std: Optional[float],
        init_w_bias: float,
        init_z_bias: Optional[float],
    ) -> None:
        self.latent_dim = int(latent_dim)
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        self.hidden = int(cfg.hidden)
        self.learn_heads = bool(learn_heads)
        self.head_lr_mult = float(head_lr_mult)

        # Choose latent_init_std to roughly match classical W1 init scale
        if latent_init_std is None:
            if bool(cfg.init_decoder_zero):
                latent_init_std = 0.0
            else:
                hstd = float(max(head_init_std, 1e-6))
                latent_init_std = float(cfg.init_decoder_scale) / hstd

        # Latent tensor
        H = torch.zeros((self.d, self.d, self.latent_dim), device=self.device, dtype=self.dtype, requires_grad=True)
        if float(latent_init_std) > 0.0:
            with torch.no_grad():
                H.normal_(mean=0.0, std=float(latent_init_std))
        # enforce diag = 0
        with torch.no_grad():
            H.mul_(self.mask_offdiag.unsqueeze(-1))
        self.H = H

        # Heads
        w_head = torch.empty((self.latent_dim, self.hidden), device=self.device, dtype=self.dtype, requires_grad=self.learn_heads)
        z_head = torch.empty((self.latent_dim,), device=self.device, dtype=self.dtype, requires_grad=self.learn_heads)
        with torch.no_grad():
            w_head.normal_(mean=0.0, std=float(max(head_init_std, 1e-8)))
            z_head.normal_(mean=0.0, std=float(max(head_init_std, 1e-8)))
        self.w_head = w_head
        self.z_head = z_head

        b_w = torch.full((self.hidden,), float(init_w_bias), device=self.device, dtype=self.dtype, requires_grad=self.learn_heads)
        self.b_w = b_w

        # bias for Z: set baseline gate prob near g_init unless user forces init_z_bias
        if init_z_bias is None:
            g0 = float(cfg.g_init)
            g0 = min(max(g0, 1e-6), 1.0 - 1e-6)
            init_z_bias = float(cfg.tau_g) * math.log(g0 / (1.0 - g0))
        b_z = torch.tensor(float(init_z_bias), device=self.device, dtype=self.dtype, requires_grad=self.learn_heads)
        self.b_z = b_z

        # Decoder (W2/biases)
        self.decoder = SharedLatentWeightGatedPerNodeMLP(
            self.d,
            hidden=self.hidden,
            init_zero=bool(cfg.init_decoder_zero),
            init_scale=float(cfg.init_decoder_scale),
            act=str(cfg.act),
            leaky_slope=float(cfg.leaky_slope),
        ).to(device=self.device, dtype=self.dtype)

    # -------------------------
    # helpers
    # -------------------------
    def _get_order_dtype(self, cfg: DagmaNonlinearWGConfig) -> torch.dtype:
        return torch.float32 if cfg.order_dtype == "float32" else self.dtype

    @torch.no_grad()
    def _enforce_latent_diag_(self) -> None:
        if self.H is None:
            return
        self.H.mul_(self.mask_offdiag.unsqueeze(-1))

    def _latent_to_W1(self) -> torch.Tensor:
        """
        Build W1 from shared latent:
          W1[j,h,i] = sum_k H[i,j,k] * w_head[k,h] + b_w[h]
        Returns: W1 [d,h,d]
        """
        if self.H is None or self.w_head is None or self.b_w is None:
            raise RuntimeError("Shared-latent parameters not initialized. Call fit() first.")
        # [i,j,h]
        W_ijh = torch.einsum("ijk,kh->ijh", self.H, self.w_head) + self.b_w.view(1, 1, self.hidden)
        # -> [j,h,i]
        W1 = W_ijh.permute(1, 2, 0).contiguous()
        return W1

    def _latent_to_Z(self, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        """
        Z[i,j] = sum_k H[i,j,k] * z_head[k] + b_z
        Then enforce diagonal:
          - if use_gate: diag := cfg.z_diag
          - else: diag := 0
        """
        if self.H is None or self.z_head is None or self.b_z is None:
            raise RuntimeError("Shared-latent parameters not initialized. Call fit() first.")
        Z_raw = torch.einsum("ijk,k->ij", self.H, self.z_head) + self.b_z
        if cfg.use_gate:
            Z = Z_raw * self.mask_offdiag + float(cfg.z_diag) * self.I
        else:
            Z = Z_raw * self.mask_offdiag
        return Z

    def _build_G_prob(self, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        if not cfg.use_gate:
            return self.mask_offdiag
        tg = float(max(cfg.tau_g, 1e-12))
        Z = self._latent_to_Z(cfg)
        G = torch.sigmoid(Z / tg).to(dtype=self.dtype)
        return G * self.mask_offdiag

    def _build_W1_Wmag_G_A(self, cfg: DagmaNonlinearWGConfig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (W1, W_mag, G_prob, A, Z).
        Z returned for ORDER/CYCLE (edge_source="G").
        """
        W1 = self._latent_to_W1()  # [d,h,d]
        # magnitude matrix
        col_l2 = torch.sqrt((W1 * W1).sum(dim=1) + 1e-12)  # [d,d] (j,i)
        W_mag = col_l2.T.contiguous()  # [i,j]
        G_prob = self._build_G_prob(cfg)  # [i,j]
        A = (W_mag * G_prob) * self.mask_offdiag
        Z = self._latent_to_Z(cfg)
        return W1, W_mag, G_prob, A, Z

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

        _, _, G, A, _ = self._build_W1_Wmag_G_A(cfg)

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
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.decoder is None or self.H is None:
            raise RuntimeError("Model not initialized. Call fit() first.")

        W1, W_mag, G, A, Z = self._build_W1_Wmag_G_A(cfg)
        X_hat = self.decoder(X, W1, G, gate_eps=float(cfg.gate_eps))

        L_data = self._data_loss(X_hat, X, cfg)
        L1_A = A.abs().sum()

        hA = torch.zeros((), device=self.device, dtype=self.dtype)
        hG = torch.zeros((), device=self.device, dtype=self.dtype)
        if cfg.barrier_on in ("A", "both"):
            hA = self._h_value(A, s=float(s)) * float(cfg.barrier_w_A)
        if cfg.barrier_on in ("G", "both"):
            hG = self._h_value(G, s=float(s)) * float(cfg.barrier_w_G)

        ord_loss = torch.zeros((), device=self.device, dtype=self.dtype)
        cyc_loss = torch.zeros((), device=self.device, dtype=self.dtype)

        do_order = (
            cfg.use_gate
            and (mu_order != 0.0)
            and self._has_order_supervision()
            and int(cfg.order_every) > 0
            and (it % int(cfg.order_every) == 0)
        )
        do_cycle = (
            cfg.use_gate
            and (mu_cycle != 0.0)
            and int(cfg.cycle_every) > 0
            and (it % int(cfg.cycle_every) == 0)
        )

        if do_order or do_cycle:
            odtype = self._get_order_dtype(cfg)
            mask = self.mask_offdiag_f32 if odtype == torch.float32 else self.mask_offdiag

            if cfg.order_edge_source == "G":
                tg = float(max(cfg.tau_g, 1e-12))
                edge_logit = (Z.to(dtype=odtype) / tg) * mask
            else:
                edge_logit = A.detach().to(dtype=odtype).abs() * mask

            keep_diag = bool(do_cycle)
            logT = self._edge_logit_to_logT(edge_logit, cfg, keep_diag=keep_diag)

            if do_order:
                ord_loss = self._order_loss_from_Tlogp(logT, cfg=cfg).to(dtype=self.dtype)
            if do_cycle:
                cyc_loss = self._cycle_loss_from_Tlogp(logT, cfg=cfg).to(dtype=self.dtype)

        obj = (
            float(mu) * (L_data + float(cfg.lambda_A_l1) * L1_A)
            + hA
            + hG
            + float(mu_order) * ord_loss
            + float(mu_cycle) * cyc_loss
        )

        info = dict(
            L_data=L_data.detach(),
            L1_A=L1_A.detach(),
            hA=hA.detach(),
            hG=hG.detach(),
            ord=ord_loss.detach(),
            cyc=cyc_loss.detach(),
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
        if self.decoder is None or self.H is None or self.w_head is None or self.b_w is None or self.z_head is None or self.b_z is None:
            raise RuntimeError("Parameters not initialized. Call fit() first.")

        # params list (manual Adam)
        params: List[torch.Tensor] = []
        lr_mults: List[float] = []

        # latent (base lr)
        params.append(self.H)
        lr_mults.append(1.0)

        # heads (scaled lr)
        params.extend([self.w_head, self.b_w, self.z_head, self.b_z])
        lr_mults.extend([float(self.head_lr_mult)] * 4)

        # decoder params (base lr)
        dec_params = [p for p in self.decoder.parameters() if p.requires_grad]
        params.extend(dec_params)
        lr_mults.extend([1.0] * len(dec_params))

        m = [torch.zeros_like(p) for p in params]
        v = [torch.zeros_like(p) for p in params]

        beta1_pow = 1.0
        beta2_pow = 1.0

        obj_prev = torch.tensor(1e16, device=self.device, dtype=self.dtype)

        self._enforce_latent_diag_()
        if not self._in_domain(cfg, s=float(s)):
            return False, float(lr)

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

            lr_try = lr_base
            ok_domain = False
            lr_used = None

            for _bt in range(int(cfg.backtrack_max)):
                with torch.no_grad():
                    for p, st, lm in zip(params, steps, lr_mults):
                        p.add_(st, alpha=-float(lr_try) * float(lm))
                    self._enforce_latent_diag_()

                if self._in_domain(cfg, s=float(s)):
                    ok_domain = True
                    lr_used = float(lr_try)
                    break

                # rollback
                with torch.no_grad():
                    for p, st, lm in zip(params, steps, lr_mults):
                        p.add_(st, alpha=+float(lr_try) * float(lm))
                    self._enforce_latent_diag_()

                lr_try *= 0.5
                if lr_try <= float(cfg.lr_min):
                    break

            if not ok_domain:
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
        # shared-latent knobs (mirrors linear sharedlatent style)
        latent_dim: int = 1,
        learn_heads: bool = True,
        head_lr_mult: float = 0.1,
        head_init_std: float = 0.1,
        latent_init_std: Optional[float] = None,
        init_w_bias: float = 0.0,
        init_z_bias: Optional[float] = None,
    ) -> torch.Tensor:
        X = X.to(self.device, dtype=self.dtype)

        # init params for this fit call
        self._init_params(
            cfg,
            latent_dim=int(latent_dim),
            learn_heads=bool(learn_heads),
            head_lr_mult=float(head_lr_mult),
            head_init_std=float(head_init_std),
            latent_init_std=latent_init_std,
            init_w_bias=float(init_w_bias),
            init_z_bias=init_z_bias,
        )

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

        # enforce latent diag before training
        self._enforce_latent_diag_()

        mu = float(cfg.mu_init)
        mu_order = float(cfg.mu_order)
        mu_cycle = float(cfg.mu_cycle)

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if (t == int(cfg.T) - 1) else int(cfg.warm_iter)
            s_t = float(s_list[t])
            lr_t = float(cfg.lr)

            self.vprint(
                f"\n[outer {t+1}/{cfg.T}] start mu={mu:g} mu_order={mu_order:g} mu_cycle={mu_cycle:g} "
                f"s={s_t:g} steps={inner_iters} lr={lr_t:.2e} barrier_on={cfg.barrier_on} "
                f"g_init={cfg.g_init:g} gate_eps={cfg.gate_eps:g} latent_dim={self.latent_dim} learn_heads={self.learn_heads}"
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
            W1, W_mag, G, A, Z = self._build_W1_Wmag_G_A(cfg)
            A_out = A.clone()
            A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0
            self.A_est = A_out
            self.G_est = G.clone()
            self.W_mag_est = W_mag.clone()
            self.Z_est = Z.clone()

        return self.A_est
