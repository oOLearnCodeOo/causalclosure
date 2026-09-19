"""differentiable_nonlinear_classical_hardorder.py

DAGMA-compatible nonlinear solver with:
1) differentiable soft ORDER/CYCLE on p(A) induced from fc1 weights
2) optional hard direct-edge masking from zero-target order entries

Order semantics follow the linear version:
- if order_M[u, v] = 1 and order_O[u, v] = 0,
  then the direct edge u -> v can be hard-forbidden when
  hard_forbid_direct_from_order=True.

For the nonlinear fc1 parameterization, adjacency is induced by
    A[source, target] = ||fc1[target, :, source]||_2.
So forbidding the direct edge j -> i means zeroing the whole slice
    fc1.weight.view(d, hidden, d)[i, :, j].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG_INF = -1e30


# ============================================================
# 0) Config
# ============================================================


@dataclass
class DagmaNonlinearWGConfig:
    # ----- outer loop (DAGMA) -----
    T: int = 5
    mu_init: float = 0.1
    mu_factor: float = 0.1
    s: Union[List[float], float] = 1.0

    # ----- inner loop -----
    warm_iter: int = 10000
    max_iter: int = 10000
    lr: float = 2e-4
    checkpoint: int = 1000
    tol: float = 1e-6

    # ----- Adam (match DAGMA) -----
    beta_1: float = 0.99
    beta_2: float = 0.999

    # ----- decoder (DAGMA MLP) -----
    decoder_style: Literal["dagma"] = "dagma"
    decoder_depth: int = 1
    hidden: int = 10
    bias: bool = True
    init_decoder_zero: bool = True

    # If allow_self_loops=True: do NOT mask diagonal inside h_func.
    # If False: zero diagonal entries of the induced A^2 matrix in h_func.
    allow_self_loops: bool = True

    # ----- data loss -----
    data_loss: Literal["log_mse", "mse"] = "log_mse"

    # ----- regularization -----
    lambda_A_l1: float = 1e-4
    lambda_dec_l2: float = 0.005
    lambda_G_l1: float = 0.0

    # ----- barrier -----
    barrier_on: Literal["A", "none"] = "A"
    barrier_w_A: float = 1.0

    # ----- output threshold -----
    w_threshold: float = 0.2

    # ----- hard direct-edge pruning from zero-target order -----
    hard_forbid_direct_from_order: bool = True

    # ----- optional ORDER -----
    mu_order: float = 0.0
    mu_order_factor: float = 1.0
    order_every: int = 1
    order_or_tau: float = 0.1
    order_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    order_eps_bce: float = 1e-4
    order_balance: bool = True
    order_dtype: Literal["float32", "float64"] = "float32"
    order_edge_detach: bool = False

    # ----- optional CYCLE -----
    mu_cycle: float = 0.0
    mu_cycle_factor: float = 1.0
    cycle_every: int = 1
    cycle_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    cycle_eps_bce: float = 1e-4

    # ----- closure backend -----
    clip_logt: bool = True
    tc_backend: Literal["floyd", "squaring", "auto"] = "auto"
    tc_auto_threshold: int = 64

    # ----- A -> p(A) mapping -----
    # ratio: p = A / (A + c)
    # exp:   p = 1 - exp(-A / c)
    # sigmoid: p = sigmoid(A / c)
    a_to_p_mode: Literal["ratio", "exp", "sigmoid"] = "ratio"
    a_to_p_c: float = 0.1
    a_to_p_eps: float = 1e-8

    verbose: bool = True


# ============================================================
# 1) DAGMA decoder building blocks
# ============================================================


class LocallyConnected(nn.Module):
    """Local linear layer (DAGMA's LocallyConnected)."""

    def __init__(self, num_linear: int, input_features: int, output_features: int, bias: bool = True):
        super().__init__()
        self.num_linear = int(num_linear)
        self.input_features = int(input_features)
        self.output_features = int(output_features)

        self.weight = nn.Parameter(torch.empty(self.num_linear, self.input_features, self.output_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.num_linear, self.output_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        k = 1.0 / float(self.input_features)
        bound = math.sqrt(k)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(input.unsqueeze(dim=2), self.weight.unsqueeze(dim=0)).squeeze(dim=2)
        if self.bias is not None:
            out = out + self.bias
        return out


class DagmaMLP(nn.Module):
    """DAGMA nonlinear MLP with optional hard mask on fc1 edges."""

    def __init__(self, dims: List[int], *, bias: bool = True, dtype: torch.dtype = torch.float64):
        super().__init__()
        if len(dims) < 2:
            raise ValueError("dims must have at least 2 entries, e.g. [d, hidden, 1]")
        if dims[-1] != 1:
            raise ValueError("dims[-1] must be 1 (one output per node)")

        self.dims = list(map(int, dims))
        self.d = int(dims[0])

        self.register_buffer("I", torch.eye(self.d, dtype=dtype))
        self.register_buffer("fc1_pair_mask", torch.ones((self.d, self.d), dtype=dtype))

        self.fc1 = nn.Linear(self.d, self.d * self.dims[1], bias=bias, dtype=dtype)
        nn.init.zeros_(self.fc1.weight)
        if self.fc1.bias is not None:
            nn.init.zeros_(self.fc1.bias)

        layers: List[nn.Module] = []
        for l in range(len(self.dims) - 2):
            layers.append(LocallyConnected(self.d, self.dims[l + 1], self.dims[l + 2], bias=bias))
        self.fc2 = nn.ModuleList(layers)

        self.to(dtype=dtype)

    def _fc1_weight_view(self) -> torch.Tensor:
        # fc1.weight: [d*m1, d] -> [target, hidden, source]
        return self.fc1.weight.view(self.d, -1, self.d)

    def _fc1_weight_mask_view(self) -> torch.Tensor:
        # pair mask is [source, target]; weight view is [target, hidden, source]
        return self.fc1_pair_mask.t().unsqueeze(1).expand(self.d, self.dims[1], self.d)

    def _masked_fc1_weight_view(self) -> torch.Tensor:
        return self._fc1_weight_view() * self._fc1_weight_mask_view()

    def _masked_fc1_weight_flat(self) -> torch.Tensor:
        return self._masked_fc1_weight_view().reshape_as(self.fc1.weight)

    @torch.no_grad()
    def set_fc1_pair_mask(self, pair_mask: Optional[torch.Tensor]) -> None:
        if pair_mask is None:
            self.fc1_pair_mask.fill_(1.0)
        else:
            if tuple(pair_mask.shape) != (self.d, self.d):
                raise ValueError(f"pair_mask must have shape {(self.d, self.d)}, got {tuple(pair_mask.shape)}")
            self.fc1_pair_mask.copy_(pair_mask.to(device=self.fc1_pair_mask.device, dtype=self.fc1_pair_mask.dtype))
        self.project_fc1_hard_mask_()

    @torch.no_grad()
    def project_fc1_hard_mask_(self) -> None:
        self.fc1.weight.mul_(self._fc1_weight_mask_view().reshape_as(self.fc1.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.linear(x, self._masked_fc1_weight_flat(), self.fc1.bias)
        x = x.view(-1, self.dims[0], self.dims[1])
        for fc in self.fc2:
            x = torch.sigmoid(x)
            x = fc(x)
        x = x.squeeze(dim=2)
        return x

    def h_func(self, s: float = 1.0, *, allow_self_loops: bool = True) -> torch.Tensor:
        s_t = torch.tensor(float(s), device=self.I.device, dtype=self.I.dtype)
        W1 = self._masked_fc1_weight_view()
        A_sq = torch.sum(W1 * W1, dim=1).t()  # [source, target]
        if not bool(allow_self_loops):
            A_sq = A_sq.clone()
            A_sq.fill_diagonal_(0.0)
        M = s_t * self.I - A_sq
        sign, logabsdet = torch.linalg.slogdet(M)
        self._last_h_sign = sign.detach()
        return -logabsdet + float(self.d) * torch.log(s_t)

    def fc1_l1_reg(self) -> torch.Tensor:
        return torch.sum(torch.abs(self._masked_fc1_weight_flat()))

    def fc1_to_adj_tensor(self, *, allow_self_loops: bool = True) -> torch.Tensor:
        """Return induced adjacency magnitude A >= 0 from masked fc1 weights.

        This remains differentiable for soft ORDER/CYCLE/L1_G.
        Hard-forbidden direct edges are returned as exact zeros.
        """
        W1 = self._masked_fc1_weight_view()
        A_sq = torch.sum(W1 * W1, dim=1).t()  # [source, target]
        if not bool(allow_self_loops):
            A_sq = A_sq.clone()
            A_sq.fill_diagonal_(0.0)
        W = torch.sqrt(A_sq + 1e-12)
        W = W * self.fc1_pair_mask
        if not bool(allow_self_loops):
            W = W.clone()
            W.fill_diagonal_(0.0)
        return W


# ============================================================
# 2) DAGMA-compatible solver + soft ORDER/CYCLE + hard direct mask
# ============================================================


class DagmaTorchNonlinearWGOrderCycle:
    def __init__(self, d: int, device: torch.device, dtype: torch.dtype = torch.float64, verbose: bool = True):
        self.d = int(d)
        self.device = device
        self.dtype = dtype
        self.vprint = print if verbose else (lambda *a, **k: None)

        self.eye_bool = torch.eye(self.d, device=device, dtype=torch.bool)
        self.mask_offdiag = (
            torch.ones((self.d, self.d), device=device, dtype=dtype)
            - torch.eye(self.d, device=device, dtype=dtype)
        )

        self.decoder: Optional[DagmaMLP] = None

        self._ord_s: Optional[torch.Tensor] = None
        self._ord_n: Optional[torch.Tensor] = None
        self._ord_denom: Optional[torch.Tensor] = None
        self._ord_pos_weight: Optional[torch.Tensor] = None

        self.order_forbid_mask: Optional[torch.Tensor] = None
        self.edge_allowed_mask = torch.ones((self.d, self.d), device=device, dtype=dtype)

        self.A_est: Optional[torch.Tensor] = None
        self.W_mag_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None

    # -------------------------
    # init / masks
    # -------------------------
    def _init_decoder(self, cfg: DagmaNonlinearWGConfig) -> None:
        if cfg.decoder_style != "dagma":
            raise ValueError("This file supports decoder_style='dagma' only")

        depth = int(max(cfg.decoder_depth, 1))
        hidden = int(cfg.hidden)
        dims = [self.d] + [hidden] * depth + [1]
        self.decoder = DagmaMLP(dims=dims, bias=bool(cfg.bias), dtype=self.dtype).to(self.device)

        if bool(cfg.init_decoder_zero):
            with torch.no_grad():
                nn.init.zeros_(self.decoder.fc1.weight)
                if self.decoder.fc1.bias is not None:
                    nn.init.zeros_(self.decoder.fc1.bias)

        self._refresh_edge_allowed_mask()

    @torch.no_grad()
    def _refresh_edge_allowed_mask(self) -> None:
        if self.order_forbid_mask is None:
            self.edge_allowed_mask = torch.ones((self.d, self.d), device=self.device, dtype=self.dtype)
        else:
            allowed_bool = ~self.order_forbid_mask.bool()
            allowed_bool = allowed_bool.masked_fill(self.eye_bool, True)
            self.edge_allowed_mask = allowed_bool.to(device=self.device, dtype=self.dtype)

        if self.decoder is not None:
            self.decoder.set_fc1_pair_mask(self.edge_allowed_mask)

    @torch.no_grad()
    def _update_hard_forbid_from_order(self, O: torch.Tensor, M: torch.Tensor, cfg: DagmaNonlinearWGConfig) -> None:
        if not bool(cfg.hard_forbid_direct_from_order):
            self.order_forbid_mask = None
            self._refresh_edge_allowed_mask()
            return

        zero_tgt = torch.isclose(O, torch.zeros_like(O))
        forbid = (M > 0) & zero_tgt
        forbid = forbid.masked_fill(self.eye_bool, False)

        self.order_forbid_mask = forbid
        self._refresh_edge_allowed_mask()

    # -------------------------
    # order supervision
    # -------------------------
    def clear_order_supervision(self) -> None:
        self._ord_s = None
        self._ord_n = None
        self._ord_denom = None
        self._ord_pos_weight = None
        self.order_forbid_mask = None
        self._refresh_edge_allowed_mask()

    def _has_order_supervision(self) -> bool:
        return self._ord_denom is not None and float(self._ord_denom.item()) >= 1.0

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

    def set_order_supervision(
        self,
        order_O: Optional[torch.Tensor],
        order_M: Optional[torch.Tensor],
        cfg: DagmaNonlinearWGConfig,
    ) -> None:
        if order_O is None or order_M is None:
            self.clear_order_supervision()
            return

        O = order_O.to(device=self.device, dtype=self.dtype)
        M = order_M.to(device=self.device, dtype=self.dtype)

        self._update_hard_forbid_from_order(O, M, cfg)
        self.prepare_order_stats(O, M)

    # -------------------------
    # data loss
    # -------------------------
    @staticmethod
    def _log_mse_loss(X_hat: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        n, d = X.shape
        mse_sum = torch.sum((X_hat - X) ** 2)
        return 0.5 * float(d) * torch.log(mse_sum / float(n))

    def _data_loss(self, X_hat: torch.Tensor, X: torch.Tensor, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        if cfg.data_loss == "mse":
            return F.mse_loss(X_hat, X)
        return self._log_mse_loss(X_hat, X)

    # -------------------------
    # A -> p(A)
    # -------------------------
    def _A_to_p(self, A: torch.Tensor, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        """Map A >= 0 to p(A) and preserve exact zeros on hard-forbidden edges."""
        A = A.abs()
        c = float(max(cfg.a_to_p_c, 1e-12))
        if cfg.a_to_p_mode == "exp":
            p = 1.0 - torch.exp(-A / c)
        elif cfg.a_to_p_mode == "sigmoid":
            p = torch.sigmoid(A / c)
        else:
            p = A / (A + c)

        p = p * self.mask_offdiag * self.edge_allowed_mask

        eps = float(max(cfg.a_to_p_eps, 0.0))
        if eps > 0.0:
            p = p.clamp(max=1.0 - eps)
            p = p * self.mask_offdiag * self.edge_allowed_mask
        return p

    # -------------------------
    # closure (log-space semiring)
    # -------------------------
    @staticmethod
    def _log1mexp(logx: torch.Tensor) -> torch.Tensor:
        log_half = -0.6931471805599453
        out = torch.empty_like(logx)
        m = logx < log_half
        out[m] = torch.log1p(-torch.exp(logx[m]))
        out[~m] = torch.log(-torch.expm1(logx[~m]))
        return out

    @staticmethod
    def _log_or(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
        tau = float(max(tau, 1e-12))
        if tau == 1.0:
            return torch.logaddexp(a, b)
        return tau * torch.logaddexp(a / tau, b / tau)

    def _tc_log_floyd(self, log_p: torch.Tensor, tau: float, *, keep_diag: bool) -> torch.Tensor:
        logT = log_p
        d = self.d
        tau_ = float(max(tau, 1e-12))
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

    def _p_to_logT(self, p: torch.Tensor, cfg: DagmaNonlinearWGConfig, *, keep_diag: bool) -> torch.Tensor:
        eps = float(max(cfg.a_to_p_eps, 1e-12))
        p = p.clamp(min=0.0, max=1.0 - eps)

        zero_mask = p <= 0.0
        safe_p = torch.where(zero_mask, torch.ones_like(p), p.clamp(min=eps, max=1.0 - eps))
        log_p = torch.log(safe_p)
        log_p = torch.where(zero_mask, torch.full_like(log_p, NEG_INF), log_p)
        log_p = log_p.masked_fill(self.eye_bool, NEG_INF)

        logT = self._tc_log(log_p, cfg, keep_diag=keep_diag)
        if bool(cfg.clip_logt):
            logT = -F.softplus(-logT)
        return logT

    # -------------------------
    # ORDER/CYCLE losses
    # -------------------------
    def _order_loss_from_Tlogp(self, T_logp: torch.Tensor, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        if not self._has_order_supervision():
            return torch.zeros((), device=T_logp.device, dtype=T_logp.dtype)

        s_ij = self._ord_s.to(device=T_logp.device, dtype=T_logp.dtype)
        n_ij = self._ord_n.to(device=T_logp.device, dtype=T_logp.dtype)
        denom = self._ord_denom.to(device=T_logp.device, dtype=T_logp.dtype)

        pos_w = float(self._ord_pos_weight.item()) if (cfg.order_balance and self._ord_pos_weight is not None) else 1.0

        eps_prob = min(float(cfg.order_eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(T_logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        valid = n_ij > 0
        logp = torch.where(valid, logp, torch.zeros_like(logp))
        log1mp = torch.where(valid, log1mp, torch.zeros_like(log1mp))

        if cfg.order_loss_mode == "bce_logits":
            z = logp - log1mp
            loss_ij = (pos_w * s_ij) * F.softplus(-z) + (n_ij - s_ij) * F.softplus(z)
            return loss_ij.sum() / denom

        if cfg.order_loss_mode == "softplus_logp":
            log_eps = math.log(float(cfg.order_eps_bce))
            loss_ij = (pos_w * s_ij) * F.softplus(log1mp - log_eps) + (n_ij - s_ij) * F.softplus(logp - log_eps)
            return loss_ij.sum() / denom

        loss_ij = (pos_w * s_ij) * (-logp) + (n_ij - s_ij) * (-log1mp)
        return loss_ij.sum() / denom

    def _cycle_loss_from_Tlogp(self, T_logp: torch.Tensor, cfg: DagmaNonlinearWGConfig) -> torch.Tensor:
        logp = torch.diagonal(T_logp, 0)
        eps_prob = min(float(cfg.cycle_eps_bce), 1e-6)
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
    # objective
    # -------------------------
    def _objective_and_info(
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
        if self.decoder is None:
            raise RuntimeError("decoder is not initialized")

        X_hat = self.decoder(X)
        score = self._data_loss(X_hat, X, cfg)
        l1_fc1 = self.decoder.fc1_l1_reg()

        hA = torch.zeros((), device=self.device, dtype=self.dtype)
        if cfg.barrier_on == "A":
            hA = self.decoder.h_func(float(s), allow_self_loops=bool(cfg.allow_self_loops)) * float(cfg.barrier_w_A)

        do_p = (float(mu_order) != 0.0) or (float(mu_cycle) != 0.0) or (float(cfg.lambda_G_l1) != 0.0)

        l1_G = torch.zeros((), device=self.device, dtype=self.dtype)
        ord_loss = torch.zeros((), device=self.device, dtype=self.dtype)
        cyc_loss = torch.zeros((), device=self.device, dtype=self.dtype)

        if do_p:
            W = self.decoder.fc1_to_adj_tensor(allow_self_loops=bool(cfg.allow_self_loops))
            p = self._A_to_p(W, cfg)

            p_used = p.detach() if bool(cfg.order_edge_detach) else p
            l1_G = p.sum()

            do_order = (
                float(mu_order) != 0.0
                and self._has_order_supervision()
                and int(cfg.order_every) > 0
                and (it % int(cfg.order_every) == 0)
            )
            do_cycle = (
                float(mu_cycle) != 0.0
                and int(cfg.cycle_every) > 0
                and (it % int(cfg.cycle_every) == 0)
            )

            if do_order or do_cycle:
                odtype = torch.float32 if cfg.order_dtype == "float32" else self.dtype
                logT = self._p_to_logT(p_used.to(dtype=odtype), cfg, keep_diag=bool(do_cycle))
                if do_order:
                    ord_loss = self._order_loss_from_Tlogp(logT.to(dtype=self.dtype), cfg)
                if do_cycle:
                    cyc_loss = self._cycle_loss_from_Tlogp(logT.to(dtype=self.dtype), cfg)

        obj = (
            float(mu) * (score + float(cfg.lambda_A_l1) * l1_fc1 + float(cfg.lambda_G_l1) * l1_G)
            + hA
            + float(mu_order) * ord_loss
            + float(mu_cycle) * cyc_loss
        )

        info = {
            "score": score.detach(),
            "l1_fc1": l1_fc1.detach(),
            "hA": hA.detach(),
            "l1_G": l1_G.detach(),
            "ord": ord_loss.detach(),
            "cyc": cyc_loss.detach(),
        }
        return obj, info

    # -------------------------
    # minimize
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
        lr_decay: bool,
    ) -> bool:
        if self.decoder is None:
            raise RuntimeError("decoder is not initialized")

        optimizer = torch.optim.Adam(
            self.decoder.parameters(),
            lr=float(lr),
            betas=(float(cfg.beta_1), float(cfg.beta_2)),
            weight_decay=float(mu) * float(cfg.lambda_dec_l2),
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8) if lr_decay else None

        obj_prev = 1e16
        for it in range(int(max_iter)):
            optimizer.zero_grad(set_to_none=True)

            if cfg.barrier_on == "A":
                h_val = self.decoder.h_func(float(s), allow_self_loops=bool(cfg.allow_self_loops))
                if not torch.isfinite(h_val).item():
                    self.vprint(f"Found h non-finite {h_val.item()} at iter {it}")
                    return False
                if h_val.item() < 0:
                    self.vprint(f"Found h negative {h_val.item()} at iter {it}")
                    return False

            obj, info = self._objective_and_info(
                X,
                cfg,
                mu=float(mu),
                mu_order=float(mu_order),
                mu_cycle=float(mu_cycle),
                s=float(s),
                it=int(it + 1),
            )
            obj.backward()
            optimizer.step()
            self.decoder.project_fc1_hard_mask_()

            if scheduler is not None and ((it + 1) % 1000 == 0):
                scheduler.step()

            if (it % int(cfg.checkpoint) == 0) or (it == int(max_iter) - 1):
                obj_new = float(obj.item())
                if cfg.verbose:
                    lr_now = optimizer.param_groups[0]["lr"]
                    self.vprint(
                        f"[inner {it}] mu={mu:g} s={s:g} lr={lr_now:.2e}  "
                        f"data={float(info['score']):.4g}  "
                        f"l1fc1={float(info['l1_fc1']):.4g}  "
                        f"l1G={float(info['l1_G']):.4g}  "
                        f"hA={float(info['hA']):.4g}  "
                        f"ord={float(info['ord']):.4g} cyc={float(info['cyc']):.4g}  "
                        f"obj={obj_new:.4g}"
                    )

                rel = abs((obj_prev - obj_new) / obj_prev)
                if rel <= float(cfg.tol):
                    break
                obj_prev = obj_new

        return True

    # -------------------------
    # fit
    # -------------------------
    def fit(
        self,
        X: torch.Tensor,
        cfg: DagmaNonlinearWGConfig,
        *,
        order_O: Optional[torch.Tensor] = None,
        order_M: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        X = X.to(device=self.device, dtype=self.dtype)

        self._init_decoder(cfg)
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

        mu = float(cfg.mu_init)
        mu_order = float(cfg.mu_order)
        mu_cycle = float(cfg.mu_cycle)
        lr = float(cfg.lr)

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if (t == int(cfg.T) - 1) else int(cfg.warm_iter)
            s_cur = float(s_list[t])

            self.vprint(
                f"\n[outer {t+1}/{cfg.T}] start mu={mu:g} mu_order={mu_order:g} mu_cycle={mu_cycle:g} "
                f"s={s_cur:g} steps={inner_iters} lr={lr:.2e} barrier_on={cfg.barrier_on} "
                f"a_to_p={cfg.a_to_p_mode} hard_forbid={cfg.hard_forbid_direct_from_order}"
            )

            if self.decoder is None:
                raise RuntimeError("decoder missing")
            model_copy = {k: v.detach().clone() for k, v in self.decoder.state_dict().items()}

            lr_decay = False
            success = False
            while not success:
                success = self.minimize(
                    X,
                    cfg,
                    mu=mu,
                    mu_order=mu_order,
                    mu_cycle=mu_cycle,
                    s=s_cur,
                    max_iter=inner_iters,
                    lr=lr,
                    lr_decay=lr_decay,
                )
                if success:
                    break

                self.decoder.load_state_dict(model_copy, strict=True)
                lr *= 0.5
                lr_decay = True
                if lr < 1e-10:
                    break

                s_cur = 1.0
                self.vprint(f"  -> retry: minimize failed, shrink lr to {lr:.2e}, set s={s_cur:g}, lr_decay=1")

            mu *= float(cfg.mu_factor)
            mu_order *= float(cfg.mu_order_factor)
            mu_cycle *= float(cfg.mu_cycle_factor)

        if self.decoder is None:
            raise RuntimeError("decoder missing")

        with torch.no_grad():
            self.decoder.project_fc1_hard_mask_()
            W = self.decoder.fc1_to_adj_tensor(allow_self_loops=bool(cfg.allow_self_loops))

            W_out = W.clone()
            W_out.fill_diagonal_(0.0)

            W_thr = W_out.clone()
            W_thr[W_thr.abs() < float(cfg.w_threshold)] = 0.0

            self.W_mag_est = W_out
            self.A_est = W_thr
            self.G_est = self._A_to_p(W_out, cfg)

        return self.A_est


__all__ = [
    "DagmaNonlinearWGConfig",
    "DagmaTorchNonlinearWGOrderCycle",
    "LocallyConnected",
    "DagmaMLP",
]
