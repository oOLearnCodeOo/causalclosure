from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

NEG_INF = -1e30


@dataclass
class DagmaWGNewV2Config:
    """
    New v2 = Section 3.1 + 3.2 + 3.3.

    3.1  Bounded structural-separation backbone
         A = (W_f(M) * G(Z)) * (1 - I),   W_f(M) = B * tanh(M)

    3.2  Scan-efficient multi-scale normalized closure head (SMNC)
         E = log G
         U^(0) = E
         U^(t+1) = U^(t) ∨ (U^(t) ⊗ U^(t))
         S_ij = smax_t U^(t)_ij / 2^(gamma t)

    3.3  Unified supervision
         - diagonal cycle suppression on the same relation head
         - optional off-diagonal relation supervision via masked BCE
           (legacy ancestor / backward-exclusion / incomparability labels
            are all supported through the same interface)
    """

    # ===== DAGMA outer loop =====
    T: int = 5
    mu_init: float = 10.0
    mu_factor: float = 0.1
    s: Union[List[float], Tuple[float, ...], float] = (1.0, 0.9, 0.8, 0.7, 0.6)

    # ===== where to apply DAGMA barrier =====
    barrier_on: Literal["A", "G"] = "A"

    # ===== optional covariance scaling =====
    cov_scale: bool = False
    cov_scale_mode: Literal["mean_diag", "trace"] = "mean_diag"
    cov_scale_eps: float = 1e-12

    # ===== inner loop =====
    warm_iter: int = 10000
    max_iter: int = 10000
    lr: float = 5e-3
    checkpoint: int = 1000
    tol: float = 1e-6

    # ===== data-side penalties =====
    lambda1: float = 1e-2
    w_threshold: float = 0.1
    lambda_g: float = 0.0
    lambda_w2: float = 0.0

    # ===== Adam =====
    beta_1: float = 0.99
    beta_2: float = 0.999
    adam_eps: float = 1e-8

    # ===== retry / domain backtracking =====
    s_increase: float = 0.1
    lr_shrink: float = 0.5
    max_retry: int = 30
    inv_neg_tol: float = 0.0
    lr_min: float = 1e-16

    # ===== Section 3.1: bounded WG backbone =====
    tau_g: float = 1.0
    z_diag: float = -20.0
    z_init_offdiag: float = -4.0
    w_bound: float = 5.0
    m_init_scale: float = 0.0

    # ===== optional hard pruning from zero-target order cues =====
    hard_forbid_direct_from_order: bool = False

    # ===== Section 3.2: SMNC head =====
    smnc_tau: float = 0.1
    smnc_scale_tau: float = 0.1
    smnc_gamma: float = 1.0
    smnc_rounds: int = 0           # 0 => auto = ceil(log2 d)
    smnc_logit_clip: float = 50.0
    head_dtype: Literal["float32", "float64"] = "float32"

    # ===== Section 3.3: relation supervision =====
    mu_rel: float = 0.1
    mu_rel_factor: float = 0.1
    rel_every: int = 2
    rel_balance: bool = False
    rel_loss_mode: Literal["bce_logits"] = "bce_logits"

    # ===== cycle supervision on the same head =====
    mu_cycle: float = 1.0
    mu_cycle_factor: float = 0.5
    cycle_every: int = 2
    cycle_loss_mode: Literal["bce_logits"] = "bce_logits"

    # ===== misc =====
    log_rel_in_checkpoint: bool = True
    verbose: bool = True


class DagmaTorchLinearWGNewV2:
    """
    Linear Gaussian SEM solver with
      - bounded WG factorization (3.1),
      - SMNC relation head (3.2), and
      - unified cycle / relation supervision (3.3).

    Main objective:
        mu * [ score(A) + lambda1 * |A|_1 ] + h_s(struct)
      + mu_cycle * L_cycle(SMNC(G))
      + mu_rel   * L_rel(SMNC(G), masked targets)

    The data term and DAGMA barrier stay on A or G depending on barrier_on.
    The higher-order supervision always acts on G through Z.
    """

    def __init__(
        self,
        d: int,
        work_device: torch.device,
        dtype: torch.dtype = torch.float64,
        verbose: bool = True,
    ) -> None:
        self.d = int(d)
        self.work_device = work_device
        self.dtype = dtype
        self.vprint = print if verbose else (lambda *a, **k: None)

        self.I = torch.eye(self.d, device=self.work_device, dtype=self.dtype)
        self.mask_offdiag = torch.ones((self.d, self.d), device=self.work_device, dtype=self.dtype) - self.I
        self.eye_bool = torch.eye(self.d, device=self.work_device, dtype=torch.bool)

        self.mask_offdiag_f32 = self.mask_offdiag.to(torch.float32)

        self.cov: Optional[torch.Tensor] = None
        self._cov_scale_factor: float = 1.0

        # relation supervision cache
        self.rel_specs: List[Dict[str, Any]] = []
        self.order_forbid_mask: Optional[torch.Tensor] = None
        self.edge_allowed_mask = self.mask_offdiag.clone()
        self.edge_allowed_mask_f32 = self.edge_allowed_mask.to(torch.float32)
        self.edge_allowed_bool = self.edge_allowed_mask.bool()

        # fitted tensors
        self.A_est: Optional[torch.Tensor] = None
        self.A_raw_est: Optional[torch.Tensor] = None
        self.Wf_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None
        self.M_est: Optional[torch.Tensor] = None
        self.Z_est: Optional[torch.Tensor] = None

        # cached head outputs at the final solution
        self.scale_scores_est: Optional[torch.Tensor] = None
        self.S_all_est: Optional[torch.Tensor] = None
        self.R_all_est: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # supervision cache
    # ------------------------------------------------------------------
    def _get_head_dtype(self, cfg: DagmaWGNewV2Config) -> torch.dtype:
        return torch.float32 if cfg.head_dtype == "float32" else self.dtype

    def _has_relation_supervision(self) -> bool:
        return any(float(spec["denom"].item()) >= 1.0 for spec in self.rel_specs)

    @torch.no_grad()
    def _refresh_edge_allowed_mask(self) -> None:
        if self.order_forbid_mask is None:
            self.edge_allowed_mask = self.mask_offdiag.clone()
        else:
            allowed_bool = self.mask_offdiag.bool() & (~self.order_forbid_mask.bool())
            self.edge_allowed_mask = allowed_bool.to(device=self.work_device, dtype=self.dtype)

        self.edge_allowed_mask_f32 = self.edge_allowed_mask.to(torch.float32)
        self.edge_allowed_bool = self.edge_allowed_mask.bool()

    def clear_relation_supervision(self) -> None:
        self.rel_specs = []
        self.order_forbid_mask = None
        self._refresh_edge_allowed_mask()

    @torch.no_grad()
    def _prepare_relation_spec(
        self,
        O: torch.Tensor,
        M: torch.Tensor,
        *,
        scales: Optional[Union[str, Sequence[int]]] = None,
        name: str = "relation",
        loss_weight: float = 1.0,
    ) -> Dict[str, Any]:
        y = O.to(device=self.work_device, dtype=self.dtype)
        m = (M.to(device=self.work_device) > 0).to(dtype=self.dtype)

        if y.dim() == 2:
            y = y.unsqueeze(0)
        if m.dim() == 2:
            m = m.unsqueeze(0)
        if y.shape != m.shape:
            raise ValueError(f"O and M must have the same shape, got {tuple(y.shape)} vs {tuple(m.shape)}")
        if y.dim() != 3:
            raise ValueError("Relation supervision tensors must be 2D or 3D")

        # remove diagonal from off-diagonal supervision
        y = y.masked_fill(self.eye_bool.unsqueeze(0), 0.0)
        m = m.masked_fill(self.eye_bool.unsqueeze(0), 0.0)
        y = y.clamp(min=0.0, max=1.0)

        n_ij = m.sum(dim=0)
        s_ij = (m * y).sum(dim=0)
        neg_ij = (n_ij - s_ij).clamp(min=0.0)
        denom = n_ij.sum()

        pos = s_ij.sum()
        neg = neg_ij.sum()
        pos_weight = (neg / (pos + 1e-12)).clamp(1e-3, 1e3)

        return {
            "name": str(name),
            "pos_counts": s_ij,
            "neg_counts": neg_ij,
            "denom": denom,
            "pos_weight": pos_weight,
            "scales": scales,
            "loss_weight": float(loss_weight),
        }

    @torch.no_grad()
    def set_relation_supervision(
        self,
        cfg: DagmaWGNewV2Config,
        *,
        order_O: Optional[torch.Tensor] = None,
        order_M: Optional[torch.Tensor] = None,
        extra_relations: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.clear_relation_supervision()

        base_spec: Optional[Dict[str, Any]] = None
        if order_O is not None and order_M is not None:
            base_spec = self._prepare_relation_spec(order_O, order_M, scales="all", name="all_scales_order", loss_weight=1.0)
            self.rel_specs.append(base_spec)

        if extra_relations is not None:
            for idx, rel in enumerate(extra_relations):
                if "O" not in rel or "M" not in rel:
                    raise KeyError("Each extra relation dict must contain keys 'O' and 'M'")
                spec = self._prepare_relation_spec(
                    rel["O"],
                    rel["M"],
                    scales=rel.get("scales", "all"),
                    name=str(rel.get("name", f"extra_relation_{idx}")),
                    loss_weight=float(rel.get("loss_weight", rel.get("weight", 1.0))),
                )
                self.rel_specs.append(spec)

        if bool(cfg.hard_forbid_direct_from_order) and (base_spec is not None):
            zero_only = (base_spec["pos_counts"] <= 1e-12) & (base_spec["neg_counts"] > 0)
            zero_only = zero_only.masked_fill(self.eye_bool, False)
            self.order_forbid_mask = zero_only
            self._refresh_edge_allowed_mask()

    # ------------------------------------------------------------------
    # backbone: bounded WG
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _enforce_diag_(self, M: torch.Tensor, Z: torch.Tensor, cfg: DagmaWGNewV2Config) -> None:
        M.mul_(self.edge_allowed_mask)
        Z.mul_(self.edge_allowed_mask)
        Z.fill_diagonal_(float(cfg.z_diag))

    @torch.no_grad()
    def _build_WGA(
        self,
        M: torch.Tensor,
        Z: torch.Tensor,
        cfg: DagmaWGNewV2Config,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = float(cfg.w_bound)
        tanh_M = torch.tanh(M)
        Wf_raw = B * tanh_M
        dWf_dM_raw = B * (1.0 - tanh_M * tanh_M)

        tg = float(max(cfg.tau_g, 1e-12))
        G_raw = torch.sigmoid(Z / tg)
        dG_dZ_raw = (G_raw * (1.0 - G_raw)) / tg

        Wf = Wf_raw * self.edge_allowed_mask
        dWf_dM = dWf_dM_raw * self.edge_allowed_mask
        G = G_raw * self.edge_allowed_mask
        dG_dZ = dG_dZ_raw * self.edge_allowed_mask

        A = Wf * G
        return A, Wf, G, dWf_dM, dG_dZ

    # ------------------------------------------------------------------
    # DAGMA backbone pieces
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _barrier_struct(self, A: torch.Tensor, G: torch.Tensor, cfg: DagmaWGNewV2Config) -> torch.Tensor:
        if cfg.barrier_on == "A":
            return A
        if cfg.barrier_on == "G":
            return G
        raise ValueError(f"Unknown barrier_on={cfg.barrier_on}")

    @torch.no_grad()
    def _rhs(self, A: torch.Tensor) -> torch.Tensor:
        if self.cov is None:
            raise RuntimeError("Covariance has not been initialized. Call fit() first.")
        return self.cov @ (self.I - A)

    @torch.no_grad()
    def _score_value(self, A: torch.Tensor) -> torch.Tensor:
        rhs = self._rhs(A)
        dif = self.I - A
        return 0.5 * torch.trace(dif.T @ rhs)

    @torch.no_grad()
    def _h_value(self, S: torch.Tensor, s: float) -> torch.Tensor:
        Mmat = float(s) * self.I - (S * S)
        sign, logabsdet = torch.linalg.slogdet(Mmat)
        if torch.any(sign <= 0):
            return torch.tensor(float("inf"), device=S.device, dtype=S.dtype)
        return -logabsdet + float(self.d) * math.log(float(s))

    @torch.no_grad()
    def _inv_and_grad_h(
        self,
        S: torch.Tensor,
        s: float,
        add_eps: float = 1e-16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Mmat = float(s) * self.I - (S * S)
        invM, info = torch.linalg.inv_ex(Mmat)
        invM = invM + float(add_eps)
        grad_h = 2.0 * S * invM.T
        return invM, grad_h, info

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

    # ------------------------------------------------------------------
    # SMNC head
    # ------------------------------------------------------------------
    def _num_smnc_rounds(self, cfg: DagmaWGNewV2Config) -> int:
        if int(cfg.smnc_rounds) > 0:
            return int(cfg.smnc_rounds)
        if self.d <= 1:
            return 0
        return int(math.ceil(math.log2(self.d)))

    def _resolve_scale_indices(
        self,
        scales: Optional[Union[str, Sequence[int]]],
        n_scales: int,
    ) -> List[int]:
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
        if not out:
            return [0]
        return out

    def _soft_union(self, a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
        tau_ = float(max(tau, 1e-6))
        return tau_ * torch.logaddexp(a / tau_, b / tau_)

    def _soft_maxplus_matmul(self, X: torch.Tensor, Y: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Soft max-plus product:
            (X ⊗_tau Y)_ij = tau * log sum_k exp((X_ik + Y_kj)/tau)

        GEMM-friendly implementation:
            X ⊗_tau Y = tau * log(exp(X/tau) @ exp(Y/tau))
        """
        tau_ = float(max(tau, 1e-6))
        Xs = torch.exp(torch.clamp(X / tau_, min=-60.0, max=60.0))
        Ys = torch.exp(torch.clamp(Y / tau_, min=-60.0, max=60.0))
        prod = Xs @ Ys
        return tau_ * torch.log(prod.clamp_min(1e-30))

    def _logG_from_Z(self, Z: torch.Tensor, cfg: DagmaWGNewV2Config) -> torch.Tensor:
        tg = float(max(cfg.tau_g, 1e-12))
        logG = F.logsigmoid(Z / tg)
        logG = logG.masked_fill(self.eye_bool.to(device=logG.device), NEG_INF)
        mask = self.edge_allowed_mask_f32 if logG.dtype == torch.float32 else self.edge_allowed_mask.to(device=logG.device, dtype=logG.dtype)
        logG = torch.where(mask > 0, logG, torch.full_like(logG, NEG_INF))
        return logG

    def _smnc_scale_scores_from_logG(
        self,
        logG: torch.Tensor,
        cfg: DagmaWGNewV2Config,
    ) -> torch.Tensor:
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

    def _clip_relation_logit(self, logit: torch.Tensor, cfg: DagmaWGNewV2Config) -> torch.Tensor:
        clip = float(cfg.smnc_logit_clip)
        if clip > 0:
            return logit.clamp(min=-clip, max=clip)
        return logit

    def _readout_from_scale_scores(
        self,
        scale_scores: torch.Tensor,
        scales: Optional[Union[str, Sequence[int]]],
        cfg: DagmaWGNewV2Config,
    ) -> torch.Tensor:
        idx = self._resolve_scale_indices(scales, int(scale_scores.shape[0]))
        selected = scale_scores[idx]
        if selected.shape[0] == 1:
            out = selected[0]
        else:
            tau = float(max(cfg.smnc_scale_tau, 1e-6))
            out = tau * torch.logsumexp(selected / tau, dim=0)
        return self._clip_relation_logit(out, cfg)

    def _relation_loss_from_counts(
        self,
        logit: torch.Tensor,
        spec: Dict[str, Any],
        cfg: DagmaWGNewV2Config,
    ) -> torch.Tensor:
        if cfg.rel_loss_mode != "bce_logits":
            raise ValueError(f"Unsupported rel_loss_mode={cfg.rel_loss_mode}")

        pos_counts = spec["pos_counts"].to(device=logit.device, dtype=logit.dtype)
        neg_counts = spec["neg_counts"].to(device=logit.device, dtype=logit.dtype)
        denom = spec["denom"].to(device=logit.device, dtype=logit.dtype)
        if float(denom.item()) < 1.0:
            return torch.zeros((), device=logit.device, dtype=logit.dtype)

        pos_weight = float(spec["pos_weight"].item()) if bool(cfg.rel_balance) else 1.0
        loss_ij = (pos_weight * pos_counts) * F.softplus(-logit) + neg_counts * F.softplus(logit)
        base_loss = loss_ij.sum() / denom
        return float(spec.get("loss_weight", 1.0)) * base_loss

    def _cycle_loss_from_logit(self, logit_all: torch.Tensor, cfg: DagmaWGNewV2Config) -> torch.Tensor:
        if cfg.cycle_loss_mode != "bce_logits":
            raise ValueError(f"Unsupported cycle_loss_mode={cfg.cycle_loss_mode}")
        diag_logit = torch.diagonal(logit_all, 0)
        return F.softplus(diag_logit).mean()

    def _compute_head_and_losses_from_Z(
        self,
        Z: torch.Tensor,
        cfg: DagmaWGNewV2Config,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            scale_scores, rel_loss_total, cyc_loss
        where relation loss sums all cached off-diagonal relation specs and
        cycle loss uses the same all-scale readout on the diagonal.
        """
        logG = self._logG_from_Z(Z, cfg)
        scale_scores = self._smnc_scale_scores_from_logG(logG, cfg)
        S_all = self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg)

        rel_loss = torch.zeros((), device=Z.device, dtype=Z.dtype)
        for spec in self.rel_specs:
            S_rel = self._readout_from_scale_scores(scale_scores, scales=spec["scales"], cfg=cfg)
            rel_loss = rel_loss + self._relation_loss_from_counts(S_rel, spec, cfg)

        cyc_loss = self._cycle_loss_from_logit(S_all, cfg)
        return scale_scores, rel_loss, cyc_loss

    def _relation_cycle_gradZ(
        self,
        Z: torch.Tensor,
        cfg: DagmaWGNewV2Config,
        *,
        mu_rel_eff: float,
        mu_cycle_eff: float,
    ) -> torch.Tensor:
        if (mu_rel_eff == 0.0) and (mu_cycle_eff == 0.0):
            return torch.zeros_like(Z)
        if (mu_rel_eff != 0.0) and (not self._has_relation_supervision()):
            mu_rel_eff = 0.0
        if (mu_rel_eff == 0.0) and (mu_cycle_eff == 0.0):
            return torch.zeros_like(Z)

        odtype = self._get_head_dtype(cfg)
        with torch.enable_grad():
            Z_var = Z.detach().to(dtype=odtype).clone().requires_grad_(True)
            _, rel_loss, cyc_loss = self._compute_head_and_losses_from_Z(Z_var, cfg)

            loss = torch.zeros((), device=Z_var.device, dtype=Z_var.dtype)
            if mu_rel_eff != 0.0:
                loss = loss + float(mu_rel_eff) * rel_loss
            if mu_cycle_eff != 0.0:
                loss = loss + float(mu_cycle_eff) * cyc_loss

            loss.backward()
            if Z_var.grad is None:
                return torch.zeros_like(Z)

            grad = Z_var.grad.detach()
            if grad.dtype != Z.dtype:
                grad = grad.to(dtype=Z.dtype)
            return grad * self.edge_allowed_mask

    # ------------------------------------------------------------------
    # checkpoint values
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _objective_value(
        self,
        A: torch.Tensor,
        G: torch.Tensor,
        mu: float,
        s: float,
        cfg: DagmaWGNewV2Config,
    ) -> Tuple[float, float, float, float]:
        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        score = self._score_value(A)
        l1 = A.abs().sum()
        h = self._h_value(self._barrier_struct(A, G, cfg), s=float(s))
        obj = float(mu) * (float(score.item()) + lambda1_eff * float(l1.item())) + float(h.item())
        return float(score.item()), float(l1.item()), float(h.item()), obj

    @torch.no_grad()
    def _relation_cycle_values(
        self,
        Z: torch.Tensor,
        cfg: DagmaWGNewV2Config,
        *,
        mu_rel: float,
        mu_cycle: float,
    ) -> Tuple[float, float, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if (mu_rel == 0.0) and (mu_cycle == 0.0):
            return 0.0, 0.0, None, None, None
        if (mu_rel != 0.0) and (not self._has_relation_supervision()):
            mu_rel = 0.0
        if (mu_rel == 0.0) and (mu_cycle == 0.0):
            return 0.0, 0.0, None, None, None

        odtype = self._get_head_dtype(cfg)
        Z_eval = Z.detach().to(dtype=odtype)
        scale_scores, rel_loss, cyc_loss = self._compute_head_and_losses_from_Z(Z_eval, cfg)
        S_all = self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg)
        R_all = torch.sigmoid(S_all)
        return float(rel_loss.item()), float(cyc_loss.item()), scale_scores, S_all, R_all

    # ------------------------------------------------------------------
    # optimize one outer stage
    # ------------------------------------------------------------------
    @torch.no_grad()
    def minimize(
        self,
        M_init: torch.Tensor,
        Z_init: torch.Tensor,
        *,
        mu: float,
        mu_rel: float,
        mu_cycle: float,
        s: float,
        max_iter: int,
        lr: float,
        cfg: DagmaWGNewV2Config,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, float]:
        M = M_init.clone()
        Z = Z_init.clone()
        self._enforce_diag_(M, Z, cfg)

        mM = torch.zeros_like(M)
        vM = torch.zeros_like(M)
        mZ = torch.zeros_like(Z)
        vZ = torch.zeros_like(Z)

        obj_prev = torch.tensor(1e16, device=M.device, dtype=M.dtype)
        step_prev_M: Optional[torch.Tensor] = None
        step_prev_Z: Optional[torch.Tensor] = None

        beta1_pow = 1.0
        beta2_pow = 1.0

        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        lambda_g_eff = float(cfg.lambda_g) / scale
        lambda_w2_eff = float(cfg.lambda_w2) / scale

        for it in range(1, int(max_iter) + 1):
            A, Wf, G, dWf_dM, dG_dZ = self._build_WGA(M, Z, cfg)

            S = self._barrier_struct(A, G, cfg)
            invMmat, grad_hS, info = self._inv_and_grad_h(S, s=float(s), add_eps=1e-16)

            out_domain = (int(info.item()) != 0)
            if not out_domain:
                if torch.any(invMmat < float(cfg.inv_neg_tol)):
                    out_domain = True
                if not torch.isfinite(invMmat).all():
                    out_domain = True

            while out_domain:
                if it == 1 or float(s) <= 0.9 or step_prev_M is None or step_prev_Z is None:
                    return M, Z, False, lr

                M.add_(step_prev_M, alpha=float(lr))
                Z.add_(step_prev_Z, alpha=float(lr))

                lr *= 0.5
                if lr <= float(cfg.lr_min):
                    return M, Z, True, lr

                M.add_(step_prev_M, alpha=-float(lr))
                Z.add_(step_prev_Z, alpha=-float(lr))
                self._enforce_diag_(M, Z, cfg)

                A, Wf, G, dWf_dM, dG_dZ = self._build_WGA(M, Z, cfg)
                S = self._barrier_struct(A, G, cfg)
                invMmat, grad_hS, info = self._inv_and_grad_h(S, s=float(s), add_eps=1e-16)

                out_domain = (int(info.item()) != 0)
                if not out_domain:
                    if torch.any(invMmat < float(cfg.inv_neg_tol)):
                        out_domain = True
                    if not torch.isfinite(invMmat).all():
                        out_domain = True

            rhs = self._rhs(A)
            grad_score_A = -float(mu) * rhs
            grad_l1_A = float(mu) * float(lambda1_eff) * torch.sign(A)

            if cfg.barrier_on == "A":
                grad_total_A = grad_score_A + grad_l1_A + grad_hS
                gM = grad_total_A * G * dWf_dM
                gZ = grad_total_A * Wf * dG_dZ
            else:
                grad_total_A = grad_score_A + grad_l1_A
                gM = grad_total_A * G * dWf_dM
                gZ = grad_total_A * Wf * dG_dZ + grad_hS * dG_dZ

            if float(lambda_g_eff) != 0.0:
                gZ = gZ + float(mu) * float(lambda_g_eff) * dG_dZ
            if float(lambda_w2_eff) != 0.0:
                gM = gM + float(mu) * float(lambda_w2_eff) * (2.0 * Wf) * dWf_dM

            do_rel = (
                (float(mu_rel) != 0.0)
                and self._has_relation_supervision()
                and int(cfg.rel_every) > 0
                and (it % int(cfg.rel_every) == 0)
            )
            do_cycle = (
                (float(mu_cycle) != 0.0)
                and int(cfg.cycle_every) > 0
                and (it % int(cfg.cycle_every) == 0)
            )

            if do_rel or do_cycle:
                gZ = gZ + self._relation_cycle_gradZ(
                    Z,
                    cfg,
                    mu_rel_eff=float(mu_rel) if do_rel else 0.0,
                    mu_cycle_eff=float(mu_cycle) if do_cycle else 0.0,
                )

            gM = gM * self.edge_allowed_mask
            gZ = gZ * self.edge_allowed_mask

            beta1_pow *= float(cfg.beta_1)
            beta2_pow *= float(cfg.beta_2)

            stepM, mM, vM = self._adam_step(
                gM,
                mM,
                vM,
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

            step_prev_M = stepM.clone()
            step_prev_Z = stepZ.clone()

            M.add_(stepM, alpha=-float(lr))
            Z.add_(stepZ, alpha=-float(lr))
            self._enforce_diag_(M, Z, cfg)

            if (cfg.checkpoint is not None) and (it % int(cfg.checkpoint) == 0 or it == max_iter):
                A_ck, Wf_ck, G_ck, _, _ = self._build_WGA(M, Z, cfg)
                score, l1, h, obj_new = self._objective_value(A_ck, G_ck, mu=float(mu), s=float(s), cfg=cfg)

                rel_loss = 0.0
                cyc_loss = 0.0
                if bool(cfg.log_rel_in_checkpoint) and ((float(mu_rel) != 0.0 and self._has_relation_supervision()) or (float(mu_cycle) != 0.0)):
                    rel_loss, cyc_loss, _, _, _ = self._relation_cycle_values(
                        Z,
                        cfg,
                        mu_rel=float(mu_rel),
                        mu_cycle=float(mu_cycle),
                    )
                    obj_new = obj_new + float(mu_rel) * float(rel_loss) + float(mu_cycle) * float(cyc_loss)

                self.vprint(
                    f"[inner {it}] mu={mu:g} s={s:g} lr={lr:.2e} "
                    f"score={score:.6g} l1={l1:.6g} h={h:.6g} "
                    f"rel={rel_loss:.6g} cyc={cyc_loss:.6g} obj={obj_new:.6g} barrier_on={cfg.barrier_on}"
                )

                rel_change = torch.abs((obj_prev - obj_new) / obj_prev)
                if float(rel_change.item()) <= float(cfg.tol):
                    break
                obj_prev = torch.tensor(float(obj_new), device=M.device, dtype=M.dtype)

        return M, Z, True, lr

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        cfg: DagmaWGNewV2Config,
        return_device: Optional[torch.device] = None,
        *,
        order_O: Optional[torch.Tensor] = None,
        order_M: Optional[torch.Tensor] = None,
        extra_relations: Optional[Sequence[Dict[str, Any]]] = None,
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
        self.set_relation_supervision(cfg, order_O=order_O, order_M=order_M, extra_relations=extra_relations)

        if isinstance(cfg.s, (float, int)):
            s_list = [float(cfg.s)] * int(cfg.T)
        else:
            s_list = list(map(float, cfg.s))
            if len(s_list) < int(cfg.T):
                s_list = s_list + [s_list[-1]] * (int(cfg.T) - len(s_list))

        M = torch.zeros((self.d, self.d), device=self.work_device, dtype=self.dtype)
        if float(cfg.m_init_scale) > 0.0:
            M.add_(float(cfg.m_init_scale) * torch.randn_like(M))
        Z = torch.full((self.d, self.d), float(cfg.z_init_offdiag), device=self.work_device, dtype=self.dtype)
        self._enforce_diag_(M, Z, cfg)

        mu = float(cfg.mu_init) * float(self._cov_scale_factor)
        mu_rel = float(cfg.mu_rel)
        mu_cycle = float(cfg.mu_cycle)

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if (t == int(cfg.T) - 1) else int(cfg.warm_iter)
            s_t = float(s_list[t])
            lr_t = float(cfg.lr)

            self.vprint(
                f"\n[outer {t + 1}/{cfg.T}] start mu={mu:g} mu_rel={mu_rel:g} mu_cycle={mu_cycle:g} "
                f"s={s_t:g} steps={inner_iters} lr={lr_t:.2e} "
                f"lambda1={cfg.lambda1:g} (eff={cfg.lambda1 / float(self._cov_scale_factor):g}) "
                f"barrier_on={cfg.barrier_on} w_bound={cfg.w_bound:g} z_init={cfg.z_init_offdiag:g}"
            )

            success = False
            for r in range(int(cfg.max_retry)):
                M_new, Z_new, ok, _ = self.minimize(
                    M,
                    Z,
                    mu=mu,
                    mu_rel=mu_rel,
                    mu_cycle=mu_cycle,
                    s=s_t,
                    max_iter=inner_iters,
                    lr=lr_t,
                    cfg=cfg,
                )
                if ok:
                    M, Z = M_new, Z_new
                    success = True
                    break

                lr_t *= float(cfg.lr_shrink)
                s_t += float(cfg.s_increase)
                self.vprint(f"  -> retry {r + 1}: failed, increase s to {s_t:g}, shrink lr to {lr_t:.2e}")
                if lr_t <= float(cfg.lr_min):
                    break

            if not success:
                self.vprint(f"!!! outer {t + 1} failed after retries. Stop early.")
                break

            mu *= float(cfg.mu_factor)
            mu_rel *= float(cfg.mu_rel_factor)
            mu_cycle *= float(cfg.mu_cycle_factor)

        A, Wf, G, _, _ = self._build_WGA(M, Z, cfg)
        self.A_raw_est = A.detach().clone()
        A_out = A.detach().clone()
        A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0

        self.A_est = A_out
        self.Wf_est = Wf.detach().clone()
        self.G_est = G.detach().clone()
        self.M_est = M.detach().clone()
        self.Z_est = Z.detach().clone()

        _, scale_scores, S_all, R_all = self.compute_head_scores(cfg, return_device=self.work_device)
        self.scale_scores_est = scale_scores
        self.S_all_est = S_all
        self.R_all_est = R_all
        return A_out.to(return_device)

    @torch.no_grad()
    def compute_named_readouts(
        self,
        cfg: DagmaWGNewV2Config,
        *,
        return_device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.Z_est is None:
            raise RuntimeError("Call fit() before compute_named_readouts().")
        if return_device is None:
            return_device = self.Z_est.device

        odtype = self._get_head_dtype(cfg)
        Z = self.Z_est.to(device=self.work_device, dtype=odtype)
        logG = self._logG_from_Z(Z, cfg)
        scale_scores = self._smnc_scale_scores_from_logG(logG, cfg)
        out = {
            "direct": self._readout_from_scale_scores(scale_scores, scales="direct", cfg=cfg),
            "within2": self._readout_from_scale_scores(scale_scores, scales="within2", cfg=cfg),
            "within4": self._readout_from_scale_scores(scale_scores, scales="within4", cfg=cfg),
            "all": self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg),
        }
        return {k: v.to(return_device) for k, v in out.items()}

    @torch.no_grad()
    def compute_head_scores(
        self,
        cfg: DagmaWGNewV2Config,
        *,
        return_device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.Z_est is None:
            raise RuntimeError("Call fit() before compute_head_scores().")
        if return_device is None:
            return_device = self.Z_est.device

        odtype = self._get_head_dtype(cfg)
        Z = self.Z_est.to(device=self.work_device, dtype=odtype)
        logG = self._logG_from_Z(Z, cfg)
        scale_scores = self._smnc_scale_scores_from_logG(logG, cfg)
        S_all = self._readout_from_scale_scores(scale_scores, scales="all", cfg=cfg)
        R_all = torch.sigmoid(S_all)
        return (
            logG.to(return_device),
            scale_scores.to(return_device),
            S_all.to(return_device),
            R_all.to(return_device),
        )


__all__ = ["DagmaWGNewV2Config", "DagmaTorchLinearWGNewV2"]
