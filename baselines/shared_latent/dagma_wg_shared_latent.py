"""dagma_wg_shared_latent.py

Shared-latent variant for the linear WG-DAGMA solver.

Idea:
  Each directed edge (i,j) has a latent vector h_ij \in R^k.
  Two different "heads" map h_ij -> (U_ij, Z_ij):
      U_ij = <h_ij, w_head> + b_w   (weight pre-activation)
      Z_ij = <h_ij, z_head> + b_z   (gate logit pre-activation)
  Then:
      W = U (or bounded via tanh)
      G = sigmoid(Z / tau_g)
      A = W \circ G

This lets W and G share information via h, but still be generated differently.
Set latent_dim=1 for "scheme-2" (scalar latent per edge); latent_dim>1 is "scheme-3".

This file depends on the original implementation in dagma_wg_barrier_on_g_full.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from dagma_wg_linear import DagmaWGConfig as _BaseCfg
from dagma_wg_linear import DagmaTorchLinearWGFaithfulFast


@dataclass
class DagmaWGSharedLatentConfig(_BaseCfg):
    """Config that adds shared-latent controls on top of the base config."""

    # ===== shared latent options =====
    shared_latent: bool = True
    latent_dim: int = 1

    # if False, heads are fixed after init and only latent H is updated
    learn_heads: bool = True

    # LR multiplier for head params (relative to cfg.lr)
    head_lr_mult: float = 0.1

    # initialization
    head_init_std: float = 0.1
    latent_init_std: float = 0.0

    # head biases init (bz defaults to z_init_offdiag if None)
    init_w_bias: float = 0.0
    init_z_bias: Optional[float] = None


class DagmaTorchLinearWGFaithfulFastSharedLatent(DagmaTorchLinearWGFaithfulFast):
    """Shared-latent version of DagmaTorchLinearWGFaithfulFast.

    The optimization variables in the inner loop become:
      - H: (d,d,k) latent tensor
      - (optional) w_head, z_head, b_w, b_z
    """

    # -------------------------
    # latent -> (U,Z)
    # -------------------------
    @torch.no_grad()
    def _enforce_diag_latent_(self, H: torch.Tensor) -> None:
        """Zero out diagonal latents for all k."""
        # H: (d,d,k)
        H.mul_(self.mask_offdiag.unsqueeze(-1))

    @torch.no_grad()
    def _latent_to_UZ(
        self,
        H: torch.Tensor,
        w_head: torch.Tensor,
        b_w: torch.Tensor,
        z_head: torch.Tensor,
        b_z: torch.Tensor,
        cfg: DagmaWGSharedLatentConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (U,Z) matrices from shared latent + heads."""
        # U_ij = <H_ij, w_head> + b_w
        # Z_ij = <H_ij, z_head> + b_z
        U = (H * w_head.view(1, 1, -1)).sum(dim=-1) + b_w
        Z = (H * z_head.view(1, 1, -1)).sum(dim=-1) + b_z

        # enforce diag constraints
        U = U * self.mask_offdiag
        Z = Z * self.mask_offdiag
        if cfg.use_gate:
            Z.fill_diagonal_(float(cfg.z_diag))
        else:
            Z.fill_diagonal_(0.0)
        return U, Z

    # -------------------------
    # minimize: one outer stage
    # -------------------------
    @torch.no_grad()
    def minimize(
        self,
        H_init: torch.Tensor,
        w_head_init: torch.Tensor,
        b_w_init: torch.Tensor,
        z_head_init: torch.Tensor,
        b_z_init: torch.Tensor,
        *,
        mu: float,
        mu_order: float,
        mu_cycle: float,
        s: float,
        max_iter: int,
        lr: float,
        cfg: DagmaWGSharedLatentConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, float]:
        """Inner optimization for one outer stage (shared-latent variables)."""

        H = H_init.clone()
        w_head = w_head_init.clone()
        b_w = b_w_init.clone()
        z_head = z_head_init.clone()
        b_z = b_z_init.clone()

        self._enforce_diag_latent_(H)

        # Adam buffers
        mH = torch.zeros_like(H)
        vH = torch.zeros_like(H)

        mw = torch.zeros_like(w_head)
        vw = torch.zeros_like(w_head)
        mbw = torch.zeros_like(b_w)
        vbw = torch.zeros_like(b_w)

        mz = torch.zeros_like(z_head)
        vz = torch.zeros_like(z_head)
        mbz = torch.zeros_like(b_z)
        vbz = torch.zeros_like(b_z)

        obj_prev = torch.tensor(1e16, device=H.device, dtype=H.dtype)

        step_prev_H: Optional[torch.Tensor] = None
        step_prev_w: Optional[torch.Tensor] = None
        step_prev_bw: Optional[torch.Tensor] = None
        step_prev_z: Optional[torch.Tensor] = None
        step_prev_bz: Optional[torch.Tensor] = None

        beta1_pow = 1.0
        beta2_pow = 1.0

        # cov_scale compensation
        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        lambda_g_eff = float(cfg.lambda_g) / scale
        lambda_w2_eff = float(cfg.lambda_w2) / scale

        head_lr_mult = float(getattr(cfg, "head_lr_mult", 1.0))
        learn_heads = bool(getattr(cfg, "learn_heads", True))

        for it in range(1, int(max_iter) + 1):
            # forward build U,Z then W,G,A
            U, Z = self._latent_to_UZ(H, w_head, b_w, z_head, b_z, cfg)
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
                if it == 1 or float(s) <= 0.9 or step_prev_H is None:
                    return H, w_head, b_w, z_head, b_z, False, lr

                # revert previous step with current lr
                H.add_(step_prev_H, alpha=float(lr))
                if learn_heads and step_prev_w is not None:
                    w_head.add_(step_prev_w, alpha=float(lr) * head_lr_mult)
                    b_w.add_(step_prev_bw, alpha=float(lr) * head_lr_mult)
                    z_head.add_(step_prev_z, alpha=float(lr) * head_lr_mult)
                    b_z.add_(step_prev_bz, alpha=float(lr) * head_lr_mult)

                lr *= 0.5
                if lr <= float(cfg.lr_min):
                    return H, w_head, b_w, z_head, b_z, True, lr

                # apply the same step again with smaller lr
                H.add_(step_prev_H, alpha=-float(lr))
                if learn_heads and step_prev_w is not None:
                    w_head.add_(step_prev_w, alpha=-float(lr) * head_lr_mult)
                    b_w.add_(step_prev_bw, alpha=-float(lr) * head_lr_mult)
                    z_head.add_(step_prev_z, alpha=-float(lr) * head_lr_mult)
                    b_z.add_(step_prev_bz, alpha=-float(lr) * head_lr_mult)

                self._enforce_diag_latent_(H)

                U, Z = self._latent_to_UZ(H, w_head, b_w, z_head, b_z, cfg)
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
                # original: barrier gradient is wrt A
                Gobj_A = G_score_A + G_l1_A + grad_hS
                gU = Gobj_A * G * dW_dU
                if cfg.use_gate:
                    gZ = Gobj_A * W * dG_dZ
                else:
                    gZ = torch.zeros_like(Z)
            else:
                # Scheme-A: barrier gradient is wrt G
                Gobj_A = G_score_A + G_l1_A
                gU = Gobj_A * G * dW_dU
                if cfg.use_gate:
                    gZ = Gobj_A * W * dG_dZ
                    gZ = gZ + (grad_hS * dG_dZ)
                else:
                    gZ = torch.zeros_like(Z)

            # optional L1 on gate (inside mu)
            if cfg.use_gate and float(lambda_g_eff) != 0.0:
                gZ = gZ + float(mu) * float(lambda_g_eff) * dG_dZ

            # optional L2 on W (inside mu)
            if float(lambda_w2_eff) != 0.0:
                gU = gU + float(mu) * float(lambda_w2_eff) * (2.0 * W) * dW_dU

            # ORDER + CYCLE grads (extra on Z)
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

            if do_order or do_cycle:
                gradZ_extra = self._order_cycle_gradZ(
                    U,
                    Z,
                    cfg,
                    mu_order_eff=float(mu_order) if do_order else 0.0,
                    mu_cycle_eff=float(mu_cycle) if do_cycle else 0.0,
                )
                if (
                    bool(cfg.diag_grad_conflict)
                    and int(cfg.diag_grad_conflict_every) > 0
                    and (it % int(cfg.diag_grad_conflict_every) == 0)
                ):
                    a = (gZ * self.mask_offdiag).flatten()
                    b = (gradZ_extra * self.mask_offdiag).flatten()
                    dot = float((a * b).sum().item())
                    na = float(torch.sqrt((a * a).sum() + 1e-12).item())
                    nb = float(torch.sqrt((b * b).sum() + 1e-12).item())
                    cos = dot / (na * nb + 1e-12)
                    self.vprint(f"[diag grad conflict] it={it}  cos(gZ_main, gZ_extra)={cos:.4g}")
                gZ = gZ + gradZ_extra

            # mask diag
            gU = gU * self.mask_offdiag
            gZ = gZ * self.mask_offdiag

            # ----- chain rule: (gU,gZ) -> (gH, g_head) -----
            # gH_ijk = gU_ij * w_head_k + gZ_ij * z_head_k
            gH = gU.unsqueeze(-1) * w_head.view(1, 1, -1) + gZ.unsqueeze(-1) * z_head.view(1, 1, -1)
            gH = gH * self.mask_offdiag.unsqueeze(-1)

            if learn_heads:
                # U = sum_k H_k * w_k + b_w
                gw = (gU.unsqueeze(-1) * H).sum(dim=(0, 1))
                gbw = gU.sum()
                gz = (gZ.unsqueeze(-1) * H).sum(dim=(0, 1))
                gbz = gZ.sum()
            else:
                gw = torch.zeros_like(w_head)
                gbw = torch.zeros_like(b_w)
                gz = torch.zeros_like(z_head)
                gbz = torch.zeros_like(b_z)

            # Adam update
            beta1_pow *= float(cfg.beta_1)
            beta2_pow *= float(cfg.beta_2)

            stepH, mH, vH = self._adam_step(
                gH,
                mH,
                vH,
                beta1=float(cfg.beta_1),
                beta2=float(cfg.beta_2),
                beta1_pow=float(beta1_pow),
                beta2_pow=float(beta2_pow),
                eps=float(cfg.adam_eps),
            )
            step_prev_H = stepH.clone()

            if learn_heads:
                stepw, mw, vw = self._adam_step(
                    gw,
                    mw,
                    vw,
                    beta1=float(cfg.beta_1),
                    beta2=float(cfg.beta_2),
                    beta1_pow=float(beta1_pow),
                    beta2_pow=float(beta2_pow),
                    eps=float(cfg.adam_eps),
                )
                stepbw, mbw, vbw = self._adam_step(
                    gbw,
                    mbw,
                    vbw,
                    beta1=float(cfg.beta_1),
                    beta2=float(cfg.beta_2),
                    beta1_pow=float(beta1_pow),
                    beta2_pow=float(beta2_pow),
                    eps=float(cfg.adam_eps),
                )
                stepz, mz, vz = self._adam_step(
                    gz,
                    mz,
                    vz,
                    beta1=float(cfg.beta_1),
                    beta2=float(cfg.beta_2),
                    beta1_pow=float(beta1_pow),
                    beta2_pow=float(beta2_pow),
                    eps=float(cfg.adam_eps),
                )
                stepbz, mbz, vbz = self._adam_step(
                    gbz,
                    mbz,
                    vbz,
                    beta1=float(cfg.beta_1),
                    beta2=float(cfg.beta_2),
                    beta1_pow=float(beta1_pow),
                    beta2_pow=float(beta2_pow),
                    eps=float(cfg.adam_eps),
                )

                step_prev_w = stepw.clone()
                step_prev_bw = stepbw.clone()
                step_prev_z = stepz.clone()
                step_prev_bz = stepbz.clone()
            else:
                stepw = stepbw = stepz = stepbz = None
                step_prev_w = step_prev_bw = step_prev_z = step_prev_bz = None

            # apply update
            H.add_(stepH, alpha=-float(lr))
            if learn_heads:
                w_head.add_(stepw, alpha=-float(lr) * head_lr_mult)
                b_w.add_(stepbw, alpha=-float(lr) * head_lr_mult)
                z_head.add_(stepz, alpha=-float(lr) * head_lr_mult)
                b_z.add_(stepbz, alpha=-float(lr) * head_lr_mult)

            self._enforce_diag_latent_(H)

            # checkpoint
            if (cfg.checkpoint is not None) and (it % int(cfg.checkpoint) == 0 or it == max_iter):
                U_ck, Z_ck = self._latent_to_UZ(H, w_head, b_w, z_head, b_z, cfg)
                A_ck, W_ck, G_ck, _, _ = self._build_WGA(U_ck, Z_ck, cfg)
                rhs_ck = self._rhs(A_ck)
                dif = self.I - A_ck
                score = 0.5 * torch.trace(dif.T @ rhs_ck)

                S_ck = self._barrier_struct(A_ck, G_ck, cfg)
                h = self._h_value(S_ck, s=float(s))

                L1 = A_ck.abs().sum()
                obj_new = float(mu) * (float(score.item()) + float(lambda1_eff) * float(L1.item())) + float(h.item())

                ord_loss = torch.zeros((), device=H.device, dtype=H.dtype)
                cyc_loss = torch.zeros((), device=H.device, dtype=H.dtype)

                if cfg.use_gate and bool(cfg.log_order_in_checkpoint) and (
                    (self._has_order_supervision() and float(mu_order) != 0.0)
                    or (float(mu_cycle) != 0.0)
                    or bool(cfg.diag_reach_stats)
                ):
                    if cfg.order_edge_source == "G":
                        tg = float(max(cfg.tau_g, 1e-12))
                        edge_logit_dbg = (Z_ck / tg) * self.mask_offdiag
                    else:
                        edge_logit_dbg = A_ck.abs()

                    keep_diag_dbg = bool(float(mu_cycle) != 0.0)
                    logT_dbg = self._edge_logit_to_logT(edge_logit_dbg, cfg, keep_diag=keep_diag_dbg)

                    if bool(cfg.diag_reach_stats):
                        p = torch.exp(logT_dbg).masked_fill(self.eye_bool, 0.0)
                        off = p[self.mask_offdiag.bool()]
                        q50 = float(off.quantile(0.5).item()) if off.numel() > 0 else 0.0
                        q90 = float(off.quantile(0.9).item()) if off.numel() > 0 else 0.0
                        q99 = float(off.quantile(0.99).item()) if off.numel() > 0 else 0.0
                        frac = float((off > float(cfg.diag_reach_thresh)).float().mean().item()) if off.numel() > 0 else 0.0
                        self.vprint(
                            f"[diag reach] it={it}  q50={q50:.3g} q90={q90:.3g} q99={q99:.3g} frac>{cfg.diag_reach_thresh}={frac:.3g}"
                        )

                    if self._has_order_supervision() and float(mu_order) != 0.0:
                        ord_loss = self._order_loss_from_Tlogp(
                            logT_dbg,
                            mode=str(cfg.order_loss_mode),
                            eps_bce=float(cfg.order_eps_bce),
                            ord_balance=bool(cfg.order_balance),
                        )
                        obj_new = obj_new + float(mu_order) * float(ord_loss.item())

                    if float(mu_cycle) != 0.0:
                        cyc_loss = self._cycle_loss_from_Tlogp(
                            logT_dbg,
                            mode=str(cfg.cycle_loss_mode),
                            eps_bce=float(cfg.cycle_eps_bce),
                        )
                        obj_new = obj_new + float(mu_cycle) * float(cyc_loss.item())

                self.vprint(
                    f"[inner {it}] mu={mu:g} s={s:g} lr={lr:.2e}  "
                    f"score={float(score.item()):.4g}  h={float(h.item()):.4g}  "
                    f"ord={float(ord_loss.item()):.4g}  cyc={float(cyc_loss.item()):.4g}  obj={float(obj_new):.4g}  "
                    f"barrier_on={cfg.barrier_on}  shared_latent(k={int(cfg.latent_dim)})"
                )

                rel = torch.abs((obj_prev - obj_new) / obj_prev)
                if float(rel.item()) <= float(cfg.tol):
                    break
                obj_prev = torch.tensor(float(obj_new), device=H.device, dtype=H.dtype)

        return H, w_head, b_w, z_head, b_z, True, lr

    # -------------------------
    # fit (outer loop)
    # -------------------------
    def fit(
        self,
        X: torch.Tensor,
        cfg: DagmaWGSharedLatentConfig,
        return_device: Optional[torch.device] = None,
        *,
        order_O: Optional[torch.Tensor] = None,
        order_M: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if return_device is None:
            return_device = X.device

        if not bool(getattr(cfg, "shared_latent", True)):
            # fall back to base behavior
            return super().fit(X, cfg, return_device=return_device, order_O=order_O, order_M=order_M)

        # ---------- cov ----------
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

        # ---------- order supervision ----------
        if order_O is not None and order_M is not None and float(cfg.mu_order) != 0.0:
            self.set_order_supervision(order_O, order_M, cfg)
        else:
            self.clear_order_supervision()

        # ---------- s schedule ----------
        if isinstance(cfg.s, (float, int)):
            s_list = [float(cfg.s)] * int(cfg.T)
        else:
            s_list = list(map(float, cfg.s))
            if len(s_list) < int(cfg.T):
                s_list = s_list + [s_list[-1]] * (int(cfg.T) - len(s_list))

        # ---------- init (H + heads) ----------
        k = int(max(1, int(cfg.latent_dim)))
        H = torch.zeros((self.d, self.d, k), device=self.work_device, dtype=self.dtype)
        if float(cfg.latent_init_std) > 0:
            H.normal_(mean=0.0, std=float(cfg.latent_init_std))
        self._enforce_diag_latent_(H)

        w_head = torch.randn((k,), device=self.work_device, dtype=self.dtype) * float(cfg.head_init_std)
        z_head = torch.randn((k,), device=self.work_device, dtype=self.dtype) * float(cfg.head_init_std)

        b_w = torch.tensor(float(cfg.init_w_bias), device=self.work_device, dtype=self.dtype)
        bz0 = float(cfg.z_init_offdiag) if (cfg.init_z_bias is None) else float(cfg.init_z_bias)
        b_z = torch.tensor(bz0, device=self.work_device, dtype=self.dtype)

        # ---------- outer loop ----------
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
                f"barrier_on={cfg.barrier_on}  shared_latent(k={k})  learn_heads={bool(cfg.learn_heads)}  head_lr_mult={float(cfg.head_lr_mult):g}"
            )

            success = False
            for r in range(int(cfg.max_retry)):
                H_new, w_new, bw_new, z_new, bz_new, ok, lr_out = self.minimize(
                    H,
                    w_head,
                    b_w,
                    z_head,
                    b_z,
                    mu=mu,
                    mu_order=mu_order,
                    mu_cycle=mu_cycle,
                    s=s_t,
                    max_iter=inner_iters,
                    lr=lr_t,
                    cfg=cfg,
                )
                if ok:
                    H, w_head, b_w, z_head, b_z = H_new, w_new, bw_new, z_new, bz_new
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

        # ---------- final A ----------
        with torch.no_grad():
            U, Z = self._latent_to_UZ(H, w_head, b_w, z_head, b_z, cfg)
            A, W, G, _, _ = self._build_WGA(U, Z, cfg)
            A_out = A.clone()
            A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0

        self.A_est = A_out
        self.W_est = W
        self.G_est = G

        # store heads for debugging (optional)
        self.latent_H = H.detach()
        self.latent_w_head = w_head.detach()
        self.latent_z_head = z_head.detach()
        self.latent_b_w = b_w.detach()
        self.latent_b_z = b_z.detach()

        return A_out.to(return_device)
