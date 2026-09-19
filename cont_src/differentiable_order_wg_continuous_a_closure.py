"""Continuous-A normalized-closure solver for linear weighted DAG learning.

This module is intentionally isolated from ``src/``.  It reuses the bounded-WG
backbone and the tested SMNC closure primitives from
``src/differentiable_order_wg_newv2_debug.py``, but it does *not* use DAGMA's
log-determinant barrier or its inverse-domain continuation.

The optimization objective is

    mu_t * [score(A) + lambda1 * ||A||_1 + optional data-side penalties]
      + lambda_dag * h_scale_sum(q(A))
      + mu_rel,t * L_rel(G),

where ``A = W_f(M) * G(Z)`` and, by default,

    q(A) = (A * A) / w_bound**2.

For ``U^(k)`` produced by the dyadic log-domain closure, the standalone DAG
penalty is

    h_scale_sum = sum_{k=1}^K mean_i softplus(U^(k)[i, i] / 2**k).

The per-scale *loss sum* is deliberate.  A cycle of length L first becomes
visible at k_L = ceil(log2 L), and sum_{k=k_L}^K 2**(-k) is Theta(1/L).
This differs from first combining scales into one logit and then applying one
BCE/softplus loss.

Available A-to-edge-strength maps:

``square``
    q_ij = A_ij**2 / w_bound**2.  This is the closest controlled replacement
    for DAGMA, whose log-det barrier also consumes A o A.
``absolute``
    q_ij = |A_ij| / w_bound.  This avoids the extra weak-edge attenuation from
    squaring.
``snr``
    q_ij = |A_ij| / (|A_ij| + kappa * SE_ij).
``wald``
    q_ij = A_ij**2 / (A_ij**2 + (kappa * SE_ij)**2).

For ``snr`` and ``wald``, coefficient standard errors are estimated once at
the beginning of each active outer stage and detached for the whole inner
stage.  This prevents the optimizer from changing the uncertainty estimate to
evade the DAG penalty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:  # Repository-root imports.
    from src.differentiable_order_wg_newv2_debug import (
        NEG_INF,
        DagmaTorchLinearWGNewV2,
        DagmaWGNewV2Config,
    )
except ModuleNotFoundError:  # Compatibility with runners that put src/ on PYTHONPATH.
    from differentiable_order_wg_newv2_debug import (  # type: ignore[no-redef]
        NEG_INF,
        DagmaTorchLinearWGNewV2,
        DagmaWGNewV2Config,
    )


AEdgeMap = Literal["square", "absolute", "snr", "wald"]
SEMode = Literal["diag", "ridge_full"]


@dataclass
class ContinuousAClosureConfig(DagmaWGNewV2Config):
    """Configuration for the standalone continuous-A DAG constraint.

    DAGMA-specific inherited fields (``s``, ``barrier_on``, ``s_increase`` and
    ``inv_neg_tol``) are intentionally ignored.  They remain present only so
    this isolated solver can reuse the original backbone/configuration without
    changing any existing source file.
    """

    # The closure is the only DAG constraint.  Its weight is not multiplied by
    # mu_t and is not decayed across outer stages.
    lambda_dag: float = 1.0
    dag_every: int = 1
    dag_warmup_stages: int = 1

    # Default = the closest A o A replacement for DAGMA.
    a_edge_map: AEdgeMap = "square"

    # Edge-evidence mapping parameters, used only by snr/wald.
    evidence_kappa: float = 2.0
    se_mode: SEMode = "diag"
    se_ridge: float = 1e-6
    se_eps: float = 1e-12

    # Float64 avoids premature underflow when square mapping weak A entries.
    head_dtype: Literal["float32", "float64"] = "float64"

    # The inherited G-side cycle penalty must stay disabled: otherwise this
    # would no longer be a standalone A-side DAG constraint.
    mu_cycle: float = 0.0
    mu_cycle_factor: float = 1.0


class DifferentiableOrderWGContinuousAClosure(DagmaTorchLinearWGNewV2):
    """Bounded-WG linear solver whose only DAG term is closure on continuous A."""

    def __init__(
        self,
        d: int,
        work_device: torch.device,
        dtype: torch.dtype = torch.float64,
        verbose: bool = True,
    ) -> None:
        super().__init__(d=d, work_device=work_device, dtype=dtype, verbose=verbose)

        self._n_samples: Optional[int] = None
        self._stage_edge_se: Optional[torch.Tensor] = None

        # Final A-side diagnostics.  Names are deliberately distinct from the
        # inherited G-side relation-head caches.
        self.edge_se_est: Optional[torch.Tensor] = None
        self.a_edge_strength_est: Optional[torch.Tensor] = None
        self.a_raw_scale_scores_est: Optional[torch.Tensor] = None
        self.a_norm_scale_scores_est: Optional[torch.Tensor] = None
        self.a_dag_per_scale_est: Optional[torch.Tensor] = None
        self.a_dag_loss_est: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Hard guards: this solver must never silently fall back to DAGMA.
    # ------------------------------------------------------------------
    def _barrier_struct(self, *args, **kwargs):  # type: ignore[no-untyped-def, override]
        raise RuntimeError("Continuous-A closure solver does not use a DAGMA barrier.")

    def _h_value(self, *args, **kwargs):  # type: ignore[no-untyped-def, override]
        raise RuntimeError("Continuous-A closure solver does not use log-det h_s.")

    def _inv_and_grad_h(self, *args, **kwargs):  # type: ignore[no-untyped-def, override]
        raise RuntimeError("Continuous-A closure solver does not invert sI - A o A.")

    # ------------------------------------------------------------------
    # Validation and A -> nonnegative edge-strength mapping
    # ------------------------------------------------------------------
    def _validate_continuous_cfg(self, cfg: ContinuousAClosureConfig) -> None:
        if float(cfg.mu_cycle) != 0.0:
            raise ValueError(
                "mu_cycle must be 0: the continuous-A closure must be the only DAG constraint."
            )
        if float(cfg.lambda_dag) < 0.0:
            raise ValueError("lambda_dag must be nonnegative.")
        if int(cfg.dag_every) <= 0:
            raise ValueError("dag_every must be a positive integer.")
        if int(cfg.dag_warmup_stages) < 0:
            raise ValueError("dag_warmup_stages must be nonnegative.")
        if float(cfg.w_bound) <= 0.0:
            raise ValueError("w_bound must be positive.")
        if str(cfg.a_edge_map) not in {"square", "absolute", "snr", "wald"}:
            raise ValueError(f"Unknown a_edge_map={cfg.a_edge_map!r}.")
        if str(cfg.se_mode) not in {"diag", "ridge_full"}:
            raise ValueError(f"Unknown se_mode={cfg.se_mode!r}.")
        if float(cfg.evidence_kappa) <= 0.0:
            raise ValueError("evidence_kappa must be positive.")
        if float(cfg.se_ridge) < 0.0 or float(cfg.se_eps) <= 0.0:
            raise ValueError("se_ridge must be nonnegative and se_eps must be positive.")
        if not math.isclose(float(cfg.smnc_gamma), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                "This solver is the 1/L variant and therefore requires smnc_gamma=1.0."
            )

    def _edge_strength_from_A(
        self,
        A: torch.Tensor,
        cfg: ContinuousAClosureConfig,
        edge_se: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Map signed weighted A to q(A) in [0, 1], preserving exact zeros."""
        allowed = self.edge_allowed_mask.to(device=A.device, dtype=A.dtype)
        abs_A = A.abs() * allowed
        mode = str(cfg.a_edge_map)

        if mode == "square":
            B = float(cfg.w_bound)
            q = (abs_A / B).square()
        elif mode == "absolute":
            q = abs_A / float(cfg.w_bound)
        else:
            if edge_se is None:
                raise RuntimeError(f"a_edge_map={mode!r} requires a detached edge SE matrix.")
            se = edge_se.detach().to(device=A.device, dtype=A.dtype)
            se = se.clamp_min(float(cfg.se_eps))
            evidence_scale = float(cfg.evidence_kappa) * se
            if mode == "snr":
                q = abs_A / (abs_A + evidence_scale)
            else:  # wald
                a2 = abs_A.square()
                q = a2 / (a2 + evidence_scale.square())

        # The bounded-WG square/absolute maps are analytically <= 1.  A clamp
        # protects only against floating-point overshoot at the boundary.
        return q.clamp(min=0.0, max=1.0) * allowed

    def _log_edge_strength_from_A(
        self,
        A: torch.Tensor,
        cfg: ContinuousAClosureConfig,
        edge_se: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self._edge_strength_from_A(A, cfg, edge_se)
        positive = q > 0
        tiny = torch.finfo(q.dtype).tiny
        log_q_safe = torch.log(q.clamp_min(tiny))
        log_q = torch.where(positive, log_q_safe, torch.full_like(log_q_safe, NEG_INF))
        log_q = log_q.masked_fill(self.eye_bool.to(device=A.device), NEG_INF)
        return q, log_q

    # ------------------------------------------------------------------
    # Standalone per-scale continuous-A DAG loss
    # ------------------------------------------------------------------
    def _a_closure_terms(
        self,
        A: torch.Tensor,
        cfg: ContinuousAClosureConfig,
        edge_se: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return q(A), raw/norm closure scores, per-scale loss, and total loss."""
        q, log_q = self._log_edge_strength_from_A(A, cfg, edge_se)

        # Despite the legacy private name, this kernel accepts any log edge
        # strength matrix; it does not rely on Z or sigmoid(G).
        raw_scores = self._smnc_scale_scores_from_logG(log_q, cfg, normalize=False)
        norm_scores = self._normalize_raw_scale_scores(raw_scores, cfg)

        # U^(0) contains direct edges.  With self-loops masked, directed cycles
        # first appear at k >= 1.  Do not combine scales before softplus.
        if int(norm_scores.shape[0]) <= 1:
            per_scale = torch.zeros((0,), device=A.device, dtype=A.dtype)
            dag_loss = A.sum() * 0.0
        else:
            diag_logits = torch.diagonal(norm_scores[1:], dim1=-2, dim2=-1)
            per_scale = F.softplus(diag_logits).mean(dim=-1)
            dag_loss = per_scale.sum()

        return q, raw_scores, norm_scores, per_scale, dag_loss

    def _a_closure_loss_and_gradA(
        self,
        A: torch.Tensor,
        cfg: ContinuousAClosureConfig,
        edge_se: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiate h_DAG w.r.t. A, then let the solver chain to M and Z."""
        head_dtype = self._get_head_dtype(cfg)
        with torch.enable_grad():
            A_var = A.detach().to(dtype=head_dtype).clone().requires_grad_(True)
            se_var = None if edge_se is None else edge_se.detach().to(dtype=head_dtype)
            _, _, _, _, dag_loss = self._a_closure_terms(A_var, cfg, se_var)
            (grad_A,) = torch.autograd.grad(dag_loss, A_var)

        return dag_loss.detach().to(dtype=A.dtype), grad_A.detach().to(dtype=A.dtype)

    @torch.no_grad()
    def _a_closure_value(
        self,
        A: torch.Tensor,
        cfg: ContinuousAClosureConfig,
        edge_se: Optional[torch.Tensor],
    ) -> torch.Tensor:
        head_dtype = self._get_head_dtype(cfg)
        A_eval = A.detach().to(dtype=head_dtype)
        se_eval = None if edge_se is None else edge_se.detach().to(dtype=head_dtype)
        _, _, _, _, dag_loss = self._a_closure_terms(A_eval, cfg, se_eval)
        return dag_loss.to(dtype=A.dtype)

    # ------------------------------------------------------------------
    # Detached uncertainty estimates for SNR/Wald edge evidence
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _estimate_edge_se(
        self,
        A: torch.Tensor,
        cfg: ContinuousAClosureConfig,
    ) -> torch.Tensor:
        """Estimate coefficient SE_ij for predictor i -> target j.

        This is a stage-wise plug-in estimate, not a claim of exact post-selection
        inference.  ``diag`` is the cheap pilot approximation; ``ridge_full``
        accounts for predictor covariance through a per-target ridge inverse.
        """
        if self.cov is None or self._n_samples is None:
            raise RuntimeError("Covariance/sample count unavailable; call fit() first.")

        cov = self.cov
        n = float(self._n_samples)
        eps = float(cfg.se_eps)
        ridge = float(cfg.se_ridge)

        residual_transform = self.I - A
        residual_cov = residual_transform.T @ cov @ residual_transform
        sigma2 = torch.diagonal(residual_cov).clamp_min(eps)

        se = torch.zeros_like(A)
        mode = str(cfg.se_mode)
        if mode == "diag":
            predictor_var = torch.diagonal(cov).clamp_min(eps) + ridge
            se2 = sigma2[None, :] / (n * predictor_var[:, None])
            se = torch.sqrt(se2.clamp_min(eps * eps))
        else:
            all_idx = torch.arange(self.d, device=A.device)
            for j in range(self.d):
                idx = all_idx[all_idx != j]
                gram = cov.index_select(0, idx).index_select(1, idx)
                gram = gram + ridge * torch.eye(
                    int(idx.numel()), device=A.device, dtype=A.dtype
                )

                chol, info = torch.linalg.cholesky_ex(gram)
                if int(info.item()) == 0:
                    inv_gram = torch.cholesky_inverse(chol)
                else:
                    inv_gram = torch.linalg.pinv(gram, hermitian=True)

                inv_diag = torch.diagonal(inv_gram).clamp_min(eps)
                se[idx, j] = torch.sqrt(
                    (sigma2[j] * inv_diag / n).clamp_min(eps * eps)
                )

        se = se * self.edge_allowed_mask
        return se.detach()

    # ------------------------------------------------------------------
    # Objective diagnostics (no DAGMA terms)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _continuous_objective_values(
        self,
        A: torch.Tensor,
        Wf: torch.Tensor,
        G: torch.Tensor,
        *,
        mu: float,
        lambda_dag_eff: float,
        cfg: ContinuousAClosureConfig,
        edge_se: Optional[torch.Tensor],
    ) -> Dict[str, float]:
        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        lambda_g_eff = float(cfg.lambda_g) / scale
        lambda_w2_eff = float(cfg.lambda_w2) / scale

        score = self._score_value(A)
        l1 = A.abs().sum()
        g_l1 = G.sum()
        w2 = Wf.square().sum()
        dag = self._a_closure_value(A, cfg, edge_se)

        data_part = float(mu) * (
            float(score.item())
            + lambda1_eff * float(l1.item())
            + lambda_g_eff * float(g_l1.item())
            + lambda_w2_eff * float(w2.item())
        )
        total = data_part + float(lambda_dag_eff) * float(dag.item())
        return {
            "score": float(score.item()),
            "l1": float(l1.item()),
            "g_l1": float(g_l1.item()),
            "w2": float(w2.item()),
            "dag": float(dag.item()),
            "objective": float(total),
        }

    # ------------------------------------------------------------------
    # Optimize one outer stage -- deliberately contains no s/inverse logic
    # ------------------------------------------------------------------
    @torch.no_grad()
    def minimize(
        self,
        M_init: torch.Tensor,
        Z_init: torch.Tensor,
        *,
        mu: float,
        mu_rel: float,
        lambda_dag_eff: float,
        edge_se: Optional[torch.Tensor],
        max_iter: int,
        lr: float,
        cfg: ContinuousAClosureConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, float]:
        M = M_init.clone()
        Z = Z_init.clone()
        self._enforce_diag_(M, Z, cfg)

        mM = torch.zeros_like(M)
        vM = torch.zeros_like(M)
        mZ = torch.zeros_like(Z)
        vZ = torch.zeros_like(Z)

        obj_prev = 1e16
        beta1_pow = 1.0
        beta2_pow = 1.0

        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        lambda_g_eff = float(cfg.lambda_g) / scale
        lambda_w2_eff = float(cfg.lambda_w2) / scale

        for it in range(1, int(max_iter) + 1):
            A, Wf, G, dWf_dM, dG_dZ = self._build_WGA(M, Z, cfg)

            rhs = self._rhs(A)
            grad_A = -float(mu) * rhs
            grad_A = grad_A + float(mu) * lambda1_eff * torch.sign(A)

            dag_value_for_debug = 0.0
            do_dag = (
                float(lambda_dag_eff) != 0.0
                and it % int(cfg.dag_every) == 0
            )
            if do_dag:
                dag_loss, grad_dag_A = self._a_closure_loss_and_gradA(
                    A, cfg, edge_se
                )
                grad_A = grad_A + float(lambda_dag_eff) * grad_dag_A
                dag_value_for_debug = float(dag_loss.item())

            # Since h_DAG depends on A = Wf(M) o G(Z), its gradient must reach
            # both parameter matrices through the same A-side chain rule.
            gM = grad_A * G * dWf_dM
            gZ = grad_A * Wf * dG_dZ

            if lambda_g_eff != 0.0:
                gZ = gZ + float(mu) * lambda_g_eff * dG_dZ
            if lambda_w2_eff != 0.0:
                gM = gM + float(mu) * lambda_w2_eff * (2.0 * Wf) * dWf_dM

            do_rel = (
                float(mu_rel) != 0.0
                and self._has_relation_supervision()
                and int(cfg.rel_every) > 0
                and it % int(cfg.rel_every) == 0
            )
            if do_rel:
                # This is optional off-diagonal relation supervision on G,
                # not a G-side cycle/DAG penalty.
                gZ = gZ + self._relation_cycle_gradZ(
                    Z,
                    cfg,
                    mu_rel_eff=float(mu_rel),
                    mu_cycle_eff=0.0,
                )

            gM = gM * self.edge_allowed_mask
            gZ = gZ * self.edge_allowed_mask
            if not torch.isfinite(gM).all() or not torch.isfinite(gZ).all():
                self.vprint(
                    f"[continuous-A] non-finite gradient at inner iteration {it}; retry with smaller lr."
                )
                return M, Z, False, lr

            beta1_pow *= float(cfg.beta_1)
            beta2_pow *= float(cfg.beta_2)
            stepM, mM, vM = self._adam_step(
                gM,
                mM,
                vM,
                beta1=float(cfg.beta_1),
                beta2=float(cfg.beta_2),
                beta1_pow=beta1_pow,
                beta2_pow=beta2_pow,
                eps=float(cfg.adam_eps),
            )
            stepZ, mZ, vZ = self._adam_step(
                gZ,
                mZ,
                vZ,
                beta1=float(cfg.beta_1),
                beta2=float(cfg.beta_2),
                beta1_pow=beta1_pow,
                beta2_pow=beta2_pow,
                eps=float(cfg.adam_eps),
            )

            if not torch.isfinite(stepM).all() or not torch.isfinite(stepZ).all():
                self.vprint(
                    f"[continuous-A] non-finite Adam step at inner iteration {it}; retry with smaller lr."
                )
                return M, Z, False, lr

            M.add_(stepM, alpha=-float(lr))
            Z.add_(stepZ, alpha=-float(lr))
            self._enforce_diag_(M, Z, cfg)

            checkpoint = int(cfg.checkpoint)
            if checkpoint > 0 and (it % checkpoint == 0 or it == int(max_iter)):
                A_ck, Wf_ck, G_ck, _, _ = self._build_WGA(M, Z, cfg)
                vals = self._continuous_objective_values(
                    A_ck,
                    Wf_ck,
                    G_ck,
                    mu=float(mu),
                    lambda_dag_eff=float(lambda_dag_eff),
                    cfg=cfg,
                    edge_se=edge_se,
                )

                rel_loss = 0.0
                if float(mu_rel) != 0.0 and self._has_relation_supervision():
                    rel_loss, _, _, _, _ = self._relation_cycle_values(
                        Z, cfg, mu_rel=float(mu_rel), mu_cycle=0.0
                    )
                    vals["objective"] += float(mu_rel) * float(rel_loss)

                self.vprint(
                    f"[inner {it}] mu={mu:g} lambda_dag={lambda_dag_eff:g} "
                    f"lr={lr:.2e} score={vals['score']:.6g} l1={vals['l1']:.6g} "
                    f"dag={vals['dag']:.6g} rel={rel_loss:.6g} "
                    f"obj={vals['objective']:.6g} map={cfg.a_edge_map} "
                    f"dag_last_grad_eval={dag_value_for_debug:.6g}"
                )

                rel_change = abs((obj_prev - vals["objective"]) / obj_prev)
                if rel_change <= float(cfg.tol):
                    break
                obj_prev = float(vals["objective"])

        return M, Z, True, lr

    # ------------------------------------------------------------------
    # Full fit with mu continuation and fixed lambda_dag
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        cfg: ContinuousAClosureConfig,
        return_device: Optional[torch.device] = None,
        *,
        order_O: Optional[torch.Tensor] = None,
        order_M: Optional[torch.Tensor] = None,
        extra_relations: Optional[Sequence[Dict[str, object]]] = None,
    ) -> torch.Tensor:
        self._validate_continuous_cfg(cfg)
        if return_device is None:
            return_device = X.device

        X = X.to(self.work_device, dtype=self.dtype)
        Xc = X - X.mean(0, keepdim=True)
        self._n_samples = int(Xc.shape[0])
        cov = (Xc.T @ Xc) / float(self._n_samples)

        self._cov_scale_factor = 1.0
        if bool(cfg.cov_scale):
            eps = float(cfg.cov_scale_eps)
            if cfg.cov_scale_mode == "mean_diag":
                cov_scale = float(cov.diag().mean().clamp(min=eps).item())
            else:
                cov_scale = float((cov.trace() / float(self.d)).clamp(min=eps).item())
            cov = cov / cov_scale
            self._cov_scale_factor = cov_scale

        self.cov = cov
        self.set_relation_supervision(
            cfg,
            order_O=order_O,
            order_M=order_M,
            extra_relations=extra_relations,
        )

        M = torch.zeros((self.d, self.d), device=self.work_device, dtype=self.dtype)
        if float(cfg.m_init_scale) > 0.0:
            M.add_(float(cfg.m_init_scale) * torch.randn_like(M))
        Z = torch.full(
            (self.d, self.d),
            float(cfg.z_init_offdiag),
            device=self.work_device,
            dtype=self.dtype,
        )
        self._enforce_diag_(M, Z, cfg)

        mu = float(cfg.mu_init) * float(self._cov_scale_factor)
        mu_rel = float(cfg.mu_rel)
        last_edge_se: Optional[torch.Tensor] = None

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if t == int(cfg.T) - 1 else int(cfg.warm_iter)
            lambda_dag_eff = (
                0.0 if t < int(cfg.dag_warmup_stages) else float(cfg.lambda_dag)
            )

            A_stage, _, _, _, _ = self._build_WGA(M, Z, cfg)
            if str(cfg.a_edge_map) in {"snr", "wald"} and lambda_dag_eff != 0.0:
                last_edge_se = self._estimate_edge_se(A_stage, cfg).detach()
            elif str(cfg.a_edge_map) not in {"snr", "wald"}:
                last_edge_se = None

            self._stage_edge_se = last_edge_se
            lr_t = float(cfg.lr)
            self.vprint(
                f"\n[outer {t + 1}/{cfg.T}] continuous-A closure "
                f"mu={mu:g} mu_rel={mu_rel:g} lambda_dag={lambda_dag_eff:g} "
                f"steps={inner_iters} lr={lr_t:.2e} map={cfg.a_edge_map} "
                f"warmup={int(t < int(cfg.dag_warmup_stages))} "
                f"w_bound={cfg.w_bound:g}"
            )

            success = False
            for retry in range(int(cfg.max_retry)):
                M_new, Z_new, ok, _ = self.minimize(
                    M,
                    Z,
                    mu=mu,
                    mu_rel=mu_rel,
                    lambda_dag_eff=lambda_dag_eff,
                    edge_se=last_edge_se,
                    max_iter=inner_iters,
                    lr=lr_t,
                    cfg=cfg,
                )
                if ok:
                    M, Z = M_new, Z_new
                    success = True
                    break

                lr_t *= float(cfg.lr_shrink)
                self.vprint(
                    f"  -> retry {retry + 1}: shrink lr to {lr_t:.2e} "
                    "(no DAGMA s adjustment)"
                )
                if lr_t <= float(cfg.lr_min):
                    break

            if not success:
                self.vprint(f"!!! outer {t + 1} failed after retries; stop early.")
                break

            mu *= float(cfg.mu_factor)
            mu_rel *= float(cfg.mu_rel_factor)
            # lambda_dag intentionally remains fixed.

        A, Wf, G, _, _ = self._build_WGA(M, Z, cfg)
        self.A_raw_est = A.detach().clone()
        A_out = A.detach().clone()
        A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0

        self.A_est = A_out
        self.Wf_est = Wf.detach().clone()
        self.G_est = G.detach().clone()
        self.M_est = M.detach().clone()
        self.Z_est = Z.detach().clone()

        # Preserve the inherited G-side readout only as relation diagnostics.
        _, scale_scores, S_all, R_all = self.compute_head_scores(
            cfg, return_device=self.work_device
        )
        self.scale_scores_est = scale_scores
        self.S_all_est = S_all
        self.R_all_est = R_all

        if str(cfg.a_edge_map) in {"snr", "wald"} and last_edge_se is None:
            last_edge_se = self._estimate_edge_se(A, cfg).detach()
        self.edge_se_est = None if last_edge_se is None else last_edge_se.detach().clone()

        diagnostics = self.compute_a_closure_scores(
            cfg,
            A=A,
            edge_se=last_edge_se,
            return_device=self.work_device,
        )
        self.a_edge_strength_est = diagnostics["edge_strength"]
        self.a_raw_scale_scores_est = diagnostics["raw_scale_scores"]
        self.a_norm_scale_scores_est = diagnostics["norm_scale_scores"]
        self.a_dag_per_scale_est = diagnostics["dag_per_scale"]
        self.a_dag_loss_est = diagnostics["dag_loss"]

        return A_out.to(return_device)

    @torch.no_grad()
    def compute_a_closure_scores(
        self,
        cfg: ContinuousAClosureConfig,
        *,
        A: Optional[torch.Tensor] = None,
        edge_se: Optional[torch.Tensor] = None,
        return_device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute continuous-A closure diagnostics for a supplied or fitted A."""
        if A is None:
            if self.A_raw_est is None:
                raise RuntimeError("Supply A or call fit() before diagnostics.")
            A = self.A_raw_est
        if return_device is None:
            return_device = A.device

        if edge_se is None and str(cfg.a_edge_map) in {"snr", "wald"}:
            edge_se = self.edge_se_est
        if str(cfg.a_edge_map) in {"snr", "wald"} and edge_se is None:
            raise RuntimeError("SNR/Wald diagnostics require an edge SE matrix.")

        head_dtype = self._get_head_dtype(cfg)
        A_eval = A.to(device=self.work_device, dtype=head_dtype)
        se_eval = (
            None
            if edge_se is None
            else edge_se.to(device=self.work_device, dtype=head_dtype)
        )
        q, raw, norm, per_scale, dag_loss = self._a_closure_terms(
            A_eval, cfg, se_eval
        )
        return {
            "edge_strength": q.detach().to(return_device),
            "raw_scale_scores": raw.detach().to(return_device),
            "norm_scale_scores": norm.detach().to(return_device),
            "dag_per_scale": per_scale.detach().to(return_device),
            "dag_loss": dag_loss.detach().to(return_device),
        }


# Short alias for interactive use.
ContinuousAClosureLinearWG = DifferentiableOrderWGContinuousAClosure


__all__ = [
    "ContinuousAClosureConfig",
    "DifferentiableOrderWGContinuousAClosure",
    "ContinuousAClosureLinearWG",
]
