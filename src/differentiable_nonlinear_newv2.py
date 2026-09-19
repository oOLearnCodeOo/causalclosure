from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e30


@dataclass
class DagmaNonlinearNewV2Config:
    # ----- outer loop (DAGMA) -----
    T: int = 5
    mu_init: float = 0.1
    mu_factor: float = 0.1
    s: Union[List[float], Tuple[float, ...], float] = 1.0

    # ----- inner loop -----
    warm_iter: int = 10000
    max_iter: int = 10000
    lr: float = 2e-4
    checkpoint: int = 1000
    tol: float = 1e-6

    # ----- Adam -----
    beta_1: float = 0.99
    beta_2: float = 0.999

    # ----- decoder -----
    decoder_style: Literal["dagma"] = "dagma"
    decoder_depth: int = 1
    hidden: int = 10
    bias: bool = True
    init_decoder_zero: bool = True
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
    hard_forbid_direct_from_order: bool = False

    # ----- optional ORDER -----
    mu_order: float = 0.0
    mu_order_factor: float = 1.0
    order_every: int = 1
    order_balance: bool = True
    order_dtype: Literal["float32", "float64"] = "float32"
    order_edge_detach: bool = False
    order_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    order_eps_bce: float = 1e-4
    order_scales: Optional[Union[str, Tuple[int, ...]]] = "all"

    # ----- optional CYCLE -----
    mu_cycle: float = 0.0
    mu_cycle_factor: float = 1.0
    cycle_every: int = 1
    cycle_loss_mode: Literal["bce_logits", "softplus_logp", "bce_prob"] = "bce_logits"
    cycle_eps_bce: float = 1e-4
    cycle_scales: Optional[Union[str, Tuple[int, ...]]] = "all"

    # ----- A -> p(A) mapping -----
    a_to_p_mode: Literal["ratio", "exp", "sigmoid"] = "ratio"
    a_to_p_c: float = 0.1
    a_to_p_eps: float = 1e-8

    # ----- SMNC head -----
    smnc_tau: float = 0.1
    smnc_scale_tau: float = 0.1
    smnc_gamma: float = 1.0
    smnc_rounds: int = 0  # 0 => auto = ceil(log2 d)
    smnc_logit_clip: float = 50.0
    head_dtype: Literal["float32", "float64"] = "float32"

    verbose: bool = True


class LocallyConnected(nn.Module):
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
    def __init__(self, dims: List[int], *, bias: bool = True, dtype: torch.dtype = torch.float64):
        super().__init__()
        if len(dims) < 2:
            raise ValueError("dims must have at least 2 entries")
        if dims[-1] != 1:
            raise ValueError("dims[-1] must be 1")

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
        return self.fc1.weight.view(self.d, -1, self.d)

    def _fc1_weight_mask_view(self) -> torch.Tensor:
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
        return x.squeeze(dim=2)

    def h_func(self, s: float = 1.0, *, allow_self_loops: bool = True) -> torch.Tensor:
        s_t = torch.tensor(float(s), device=self.I.device, dtype=self.I.dtype)
        W1 = self._masked_fc1_weight_view()
        A_sq = torch.sum(W1 * W1, dim=1).t()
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
        W1 = self._masked_fc1_weight_view()
        A_sq = torch.sum(W1 * W1, dim=1).t()
        if not bool(allow_self_loops):
            A_sq = A_sq.clone()
            A_sq.fill_diagonal_(0.0)
        W = torch.sqrt(A_sq + 1e-12)
        W = W * self.fc1_pair_mask
        if not bool(allow_self_loops):
            W = W.clone()
            W.fill_diagonal_(0.0)
        return W


class DagmaTorchNonlinearWGNewV2:
    def __init__(self, d: int, device: torch.device, dtype: torch.dtype = torch.float64, verbose: bool = True):
        self.d = int(d)
        self.device = device
        self.dtype = dtype
        self.vprint = print if verbose else (lambda *a, **k: None)

        self.eye_bool = torch.eye(self.d, device=device, dtype=torch.bool)
        self.mask_offdiag = torch.ones((self.d, self.d), device=device, dtype=dtype) - torch.eye(self.d, device=device, dtype=dtype)
        self.mask_offdiag_f32 = self.mask_offdiag.to(torch.float32)

        self.decoder: Optional[DagmaMLP] = None

        self._ord_s: Optional[torch.Tensor] = None
        self._ord_n: Optional[torch.Tensor] = None
        self._ord_denom: Optional[torch.Tensor] = None
        self._ord_pos_weight: Optional[torch.Tensor] = None

        self.order_forbid_mask: Optional[torch.Tensor] = None
        self.edge_allowed_mask = torch.ones((self.d, self.d), device=device, dtype=dtype)
        self.edge_allowed_mask_f32 = self.edge_allowed_mask.to(torch.float32)

        self.A_est: Optional[torch.Tensor] = None
        self.W_mag_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None
        self.scale_scores_est: Optional[torch.Tensor] = None
        self.S_all_est: Optional[torch.Tensor] = None
        self.R_all_est: Optional[torch.Tensor] = None

    # -------------------------
    # init / masks
    # -------------------------
    def _init_decoder(self, cfg: DagmaNonlinearNewV2Config) -> None:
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
        self.edge_allowed_mask_f32 = self.edge_allowed_mask.to(torch.float32)
        if self.decoder is not None:
            self.decoder.set_fc1_pair_mask(self.edge_allowed_mask)

    @torch.no_grad()
    def _update_hard_forbid_from_order(self, O: torch.Tensor, M: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> None:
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
    def prepare_order_stats(self, order_O: torch.Tensor, order_M: torch.Tensor) -> None:
        y = order_O.to(device=self.device, dtype=self.dtype)
        m = (order_M.to(device=self.device) > 0).to(dtype=self.dtype)
        if y.dim() == 2:
            y = y.unsqueeze(0)
        if m.dim() == 2:
            m = m.unsqueeze(0)
        y = y.masked_fill(self.eye_bool.unsqueeze(0), 0.0)
        m = m.masked_fill(self.eye_bool.unsqueeze(0), 0.0)
        y = y.clamp(min=0.0, max=1.0)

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
        cfg: DagmaNonlinearNewV2Config,
    ) -> None:
        if order_O is None or order_M is None:
            self.clear_order_supervision()
            return
        O = order_O.to(device=self.device, dtype=self.dtype)
        M = order_M.to(device=self.device, dtype=self.dtype)
        self._update_hard_forbid_from_order(O, M, cfg)
        self.prepare_order_stats(O, M)

    # -------------------------
    # utilities
    # -------------------------
    def _get_head_dtype(self, cfg: DagmaNonlinearNewV2Config) -> torch.dtype:
        return torch.float32 if cfg.head_dtype == "float32" else self.dtype

    @staticmethod
    def _log_mse_loss(X_hat: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        n, d = X.shape
        mse_sum = torch.sum((X_hat - X) ** 2)
        return 0.5 * float(d) * torch.log(mse_sum / float(n))

    def _data_loss(self, X_hat: torch.Tensor, X: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> torch.Tensor:
        if cfg.data_loss == "mse":
            return F.mse_loss(X_hat, X)
        return self._log_mse_loss(X_hat, X)

    def _A_to_p(self, A: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> torch.Tensor:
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
    # SMNC head
    # -------------------------
    def _num_smnc_rounds(self, cfg: DagmaNonlinearNewV2Config) -> int:
        if int(cfg.smnc_rounds) > 0:
            return int(cfg.smnc_rounds)
        if self.d <= 1:
            return 0
        return int(math.ceil(math.log2(self.d)))

    def _resolve_scale_indices(self, scales: Optional[Union[str, Sequence[int]]], n_scales: int) -> List[int]:
        if scales is None:
            return list(range(n_scales))
        if isinstance(scales, str):
            key = scales.strip().lower()
            if key in {"all", "global", "any"}:
                return list(range(n_scales))
            if key in {"direct", "1hop", "onehop"}:
                return [0]
            if key in {"within2", "near2", "twostep", "2hop"}:
                return [t for t in (0, 1) if t < n_scales]
            if key in {"within4", "near4", "mid4", "4hop"}:
                return [t for t in (0, 1, 2) if t < n_scales]
            if key in {"nondirect", "upstream_not_direct", "non_direct"}:
                return list(range(1, n_scales)) if n_scales > 1 else [0]
            if key in {"far", "coarse", "far_ancestor"}:
                start = min(3, max(n_scales - 1, 0))
                idx = list(range(start, n_scales))
                return idx if idx else [n_scales - 1]
            if "," in key:
                out = []
                for tok in key.split(","):
                    tok = tok.strip()
                    if tok:
                        out.append(int(tok))
                return [i for i in out if 0 <= i < n_scales]
            raise ValueError(f"Unknown scale spec: {scales}")
        out = sorted({int(i) for i in scales if 0 <= int(i) < n_scales})
        return out if out else [0]

    def _soft_union(self, a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
        tau_ = float(max(tau, 1e-6))
        return tau_ * torch.logaddexp(a / tau_, b / tau_)

    def _soft_maxplus_matmul(self, X: torch.Tensor, Y: torch.Tensor, tau: float) -> torch.Tensor:
        tau_ = float(max(tau, 1e-6))
        Xs = torch.exp(torch.clamp(X / tau_, min=-60.0, max=60.0))
        Ys = torch.exp(torch.clamp(Y / tau_, min=-60.0, max=60.0))
        prod = Xs @ Ys
        return tau_ * torch.log(prod.clamp_min(1e-30))

    def _logG_from_p(self, p: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> torch.Tensor:
        eps = float(max(cfg.a_to_p_eps, 1e-12))
        p = p.to(dtype=self._get_head_dtype(cfg))
        zero_mask = p <= 0.0
        safe_p = torch.where(zero_mask, torch.ones_like(p), p.clamp(min=eps, max=1.0 - eps))
        logG = torch.log(safe_p)
        logG = torch.where(zero_mask, torch.full_like(logG, NEG_INF), logG)
        logG = logG.masked_fill(self.eye_bool.to(device=logG.device), NEG_INF)
        mask = self.edge_allowed_mask_f32 if logG.dtype == torch.float32 else self.edge_allowed_mask.to(device=logG.device, dtype=logG.dtype)
        logG = torch.where(mask > 0, logG, torch.full_like(logG, NEG_INF))
        return logG

    def _smnc_scale_scores_from_logG(self, logG: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> torch.Tensor:
        rounds = self._num_smnc_rounds(cfg)
        tau = float(cfg.smnc_tau)
        gamma = float(cfg.smnc_gamma)
        U = logG
        scores: List[torch.Tensor] = [U]
        for _ in range(rounds):
            UU = self._soft_maxplus_matmul(U, U, tau=tau)
            U = self._soft_union(U, UU, tau=tau)
            scores.append(U)
        normed: List[torch.Tensor] = []
        for t, U_t in enumerate(scores):
            denom = float(2.0 ** (gamma * t))
            normed.append(U_t / denom)
        return torch.stack(normed, dim=0)

    def _clip_relation_logit(self, logit: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> torch.Tensor:
        clip = float(cfg.smnc_logit_clip)
        if clip > 0:
            return logit.clamp(min=-clip, max=clip)
        return logit

    @staticmethod
    def _log1mexp(logx: torch.Tensor) -> torch.Tensor:
        log_half = -0.6931471805599453
        out = torch.empty_like(logx)
        m = logx < log_half
        out[m] = torch.log1p(-torch.exp(logx[m]))
        out[~m] = torch.log(-torch.expm1(logx[~m]))
        return out

    def _logit_to_logp_pair(self, logit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logp = -F.softplus(-logit)
        log1mp = -F.softplus(logit)
        return logp, log1mp

    def _readout_from_scale_scores(
        self,
        scale_scores: torch.Tensor,
        scales: Optional[Union[str, Sequence[int]]],
        cfg: DagmaNonlinearNewV2Config,
    ) -> torch.Tensor:
        idx = self._resolve_scale_indices(scales, int(scale_scores.shape[0]))
        selected = scale_scores[idx]
        if selected.shape[0] == 1:
            out = selected[0]
        else:
            tau = float(max(cfg.smnc_scale_tau, 1e-6))
            out = tau * torch.logsumexp(selected / tau, dim=0)
        return self._clip_relation_logit(out, cfg)

    def _order_loss_from_logit(self, logit: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> torch.Tensor:
        if not self._has_order_supervision():
            return torch.zeros((), device=logit.device, dtype=logit.dtype)
        s_ij = self._ord_s.to(device=logit.device, dtype=logit.dtype)
        n_ij = self._ord_n.to(device=logit.device, dtype=logit.dtype)
        denom = self._ord_denom.to(device=logit.device, dtype=logit.dtype)
        pos_w = float(self._ord_pos_weight.item()) if (cfg.order_balance and self._ord_pos_weight is not None) else 1.0

        logp, log1mp = self._logit_to_logp_pair(logit)
        eps_prob = min(float(cfg.order_eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        valid = n_ij > 0
        logp = torch.where(valid, logp, torch.zeros_like(logp))
        log1mp = torch.where(valid, log1mp, torch.zeros_like(log1mp))

        if cfg.order_loss_mode == "bce_logits":
            loss_ij = (pos_w * s_ij) * F.softplus(-logit) + (n_ij - s_ij) * F.softplus(logit)
            return loss_ij.sum() / denom
        if cfg.order_loss_mode == "softplus_logp":
            log_eps = math.log(float(cfg.order_eps_bce))
            loss_ij = (pos_w * s_ij) * F.softplus(log1mp - log_eps) + (n_ij - s_ij) * F.softplus(logp - log_eps)
            return loss_ij.sum() / denom
        loss_ij = (pos_w * s_ij) * (-logp) + (n_ij - s_ij) * (-log1mp)
        return loss_ij.sum() / denom

    def _cycle_loss_from_logit(self, logit: torch.Tensor, cfg: DagmaNonlinearNewV2Config) -> torch.Tensor:
        diag_logit = torch.diagonal(logit, 0)
        logp, _ = self._logit_to_logp_pair(diag_logit)
        eps_prob = min(float(cfg.cycle_eps_bce), 1e-6)
        logp_max = math.log1p(-eps_prob)
        logp = torch.clamp(logp, max=logp_max)
        log1mp = self._log1mexp(logp)

        if cfg.cycle_loss_mode == "bce_logits":
            return F.softplus(diag_logit).mean()
        if cfg.cycle_loss_mode == "softplus_logp":
            log_eps = math.log(float(cfg.cycle_eps_bce))
            return F.softplus(logp - log_eps).mean()
        return (-log1mp).mean()

    def _compute_head_terms_from_p(
        self,
        p: torch.Tensor,
        cfg: DagmaNonlinearNewV2Config,
        *,
        need_order: bool,
        need_cycle: bool,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        logG = self._logG_from_p(p, cfg)
        scale_scores = self._smnc_scale_scores_from_logG(logG, cfg)
        S_all = self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg)
        ord_loss = torch.zeros((), device=p.device, dtype=p.dtype)
        cyc_loss = torch.zeros((), device=p.device, dtype=p.dtype)
        if need_order:
            S_order = self._readout_from_scale_scores(scale_scores, scales=cfg.order_scales, cfg=cfg)
            ord_loss = self._order_loss_from_logit(S_order.to(dtype=p.dtype), cfg)
        if need_cycle:
            S_cycle = self._readout_from_scale_scores(scale_scores, scales=cfg.cycle_scales, cfg=cfg)
            cyc_loss = self._cycle_loss_from_logit(S_cycle.to(dtype=p.dtype), cfg)
        return scale_scores, S_all, ord_loss, cyc_loss

    # -------------------------
    # objective
    # -------------------------
    def _objective_and_info(
        self,
        X: torch.Tensor,
        cfg: DagmaNonlinearNewV2Config,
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

        need_p = (
            float(mu_order) != 0.0
            or float(mu_cycle) != 0.0
            or float(cfg.lambda_G_l1) != 0.0
        )

        l1_G = torch.zeros((), device=self.device, dtype=self.dtype)
        ord_loss = torch.zeros((), device=self.device, dtype=self.dtype)
        cyc_loss = torch.zeros((), device=self.device, dtype=self.dtype)

        if need_p:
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
                _, _, ord_loss, cyc_loss = self._compute_head_terms_from_p(p_used, cfg, need_order=do_order, need_cycle=do_cycle)
                ord_loss = ord_loss.to(dtype=self.dtype)
                cyc_loss = cyc_loss.to(dtype=self.dtype)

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
    # optimize
    # -------------------------
    def minimize(
        self,
        X: torch.Tensor,
        cfg: DagmaNonlinearNewV2Config,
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
                if (not torch.isfinite(h_val).item()) or (h_val.item() < 0):
                    self.vprint(f"Found invalid h={float(h_val.item())} at iter {it}")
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
                rel = abs((obj_prev - obj_new) / max(obj_prev, 1e-12))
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
        cfg: DagmaNonlinearNewV2Config,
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
                f"a_to_p={cfg.a_to_p_mode} hard_forbid={cfg.hard_forbid_direct_from_order} "
                f"gamma={cfg.smnc_gamma:g} tau={cfg.smnc_tau:g}/{cfg.smnc_scale_tau:g}"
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

            odtype = self._get_head_dtype(cfg)
            logG = self._logG_from_p(self.G_est.to(dtype=odtype), cfg)
            scale_scores = self._smnc_scale_scores_from_logG(logG, cfg)
            S_all = self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg)
            self.scale_scores_est = scale_scores.to(dtype=self.dtype)
            self.S_all_est = S_all.to(dtype=self.dtype)
            self.R_all_est = torch.sigmoid(S_all).to(dtype=self.dtype)

        return self.A_est

    @torch.no_grad()
    def compute_head_scores(
        self,
        cfg: DagmaNonlinearNewV2Config,
        *,
        return_device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.G_est is None:
            raise RuntimeError("Call fit() before compute_head_scores().")
        if return_device is None:
            return_device = self.G_est.device
        odtype = self._get_head_dtype(cfg)
        logG = self._logG_from_p(self.G_est.to(device=self.device, dtype=odtype), cfg)
        scale_scores = self._smnc_scale_scores_from_logG(logG, cfg)
        S_all = self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg)
        R_all = torch.sigmoid(S_all)
        return (
            logG.to(return_device),
            scale_scores.to(return_device),
            S_all.to(return_device),
            R_all.to(return_device),
        )

    @torch.no_grad()
    def compute_named_readouts(
        self,
        cfg: DagmaNonlinearNewV2Config,
        *,
        return_device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.G_est is None:
            raise RuntimeError("Call fit() before compute_named_readouts().")
        if return_device is None:
            return_device = self.G_est.device
        odtype = self._get_head_dtype(cfg)
        logG = self._logG_from_p(self.G_est.to(device=self.device, dtype=odtype), cfg)
        scale_scores = self._smnc_scale_scores_from_logG(logG, cfg)
        out = {
            "direct": self._readout_from_scale_scores(scale_scores, scales="direct", cfg=cfg),
            "within2": self._readout_from_scale_scores(scale_scores, scales="within2", cfg=cfg),
            "within4": self._readout_from_scale_scores(scale_scores, scales="within4", cfg=cfg),
            "all": self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg),
        }
        return {k: v.to(return_device) for k, v in out.items()}


DagmaTorchNonlinearWGOrderCycle = DagmaTorchNonlinearWGNewV2

__all__ = [
    "DagmaNonlinearNewV2Config",
    "DagmaTorchNonlinearWGNewV2",
    "DagmaTorchNonlinearWGOrderCycle",
    "LocallyConnected",
    "DagmaMLP",
]
