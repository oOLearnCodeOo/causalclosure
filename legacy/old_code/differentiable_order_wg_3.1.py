from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, Union

import torch


@dataclass
class DagmaWG31Config:
    """
    Section 3.1 only: bounded-magnitude WG backbone for linear Gaussian SEMs.

    Effective adjacency:
        A = (W_f(M) * G(Z)) * (1 - I)
        W_f(M) = B * tanh(M)
        G(Z)    = sigmoid(Z / tau_g)

    This file intentionally does NOT include the closure / order head yet.
    It keeps the continuous DAG backbone so that 3.2 can be added later.
    """

    # ===== outer loop =====
    T: int = 5
    mu_init: float = 10.0
    mu_factor: float = 0.1
    s: Union[List[float], Tuple[float, ...], float] = (1.0, 0.9, 0.8, 0.7, 0.6)

    # ===== where to apply the DAGMA barrier =====
    barrier_on: Literal["A", "G"] = "A"

    # ===== optional covariance scaling =====
    cov_scale: bool = False
    cov_scale_mode: Literal["mean_diag", "trace"] = "mean_diag"
    cov_scale_eps: float = 1e-12

    # ===== inner loop =====
    warm_iter: int = 10000
    max_iter: int = 10000
    lr: float = 1e-2
    checkpoint: int = 1000
    tol: float = 1e-6

    # ===== objective =====
    lambda1: float = 1e-2
    w_threshold: float = 0.1

    # ===== optimizer =====
    beta_1: float = 0.99
    beta_2: float = 0.999
    adam_eps: float = 1e-8

    # ===== retry / backtracking =====
    s_increase: float = 0.1
    lr_shrink: float = 0.5
    max_retry: int = 30
    inv_neg_tol: float = 0.0
    lr_min: float = 1e-16

    # ===== bounded WG backbone =====
    tau_g: float = 1.0
    z_diag: float = -20.0
    z_init_offdiag: float = -5.0
    w_bound: float = 5.0
    m_init_scale: float = 0.0

    # ===== misc =====
    verbose: bool = True


class DagmaLinearWG31:
    """
    Linear Gaussian SEM solver with the bounded Section-3.1 backbone:
        A = W_f(M) ∘ G(Z),   W_f(M) = B tanh(M)

    Data fitting is done on A. The DAGMA log-det barrier can be applied either
    to A (original behavior) or to G (structure-only variant), mirroring the
    earlier code path while removing order / closure machinery for now.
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

        self.cov: Optional[torch.Tensor] = None
        self._cov_scale_factor: float = 1.0

        # fitted tensors
        self.A_est: Optional[torch.Tensor] = None
        self.A_raw_est: Optional[torch.Tensor] = None
        self.Wf_est: Optional[torch.Tensor] = None
        self.G_est: Optional[torch.Tensor] = None
        self.M_est: Optional[torch.Tensor] = None
        self.Z_est: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _enforce_diag_(self, M: torch.Tensor, Z: torch.Tensor, cfg: DagmaWG31Config) -> None:
        M.mul_(self.mask_offdiag)
        Z.mul_(self.mask_offdiag)
        Z.fill_diagonal_(float(cfg.z_diag))

    @torch.no_grad()
    def _build_WGA(
        self,
        M: torch.Tensor,
        Z: torch.Tensor,
        cfg: DagmaWG31Config,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            A, Wf, G, dWf_dM, dG_dZ
        """
        B = float(cfg.w_bound)
        tanh_M = torch.tanh(M)
        Wf = B * tanh_M
        dWf_dM = B * (1.0 - tanh_M * tanh_M)

        tg = float(max(cfg.tau_g, 1e-12))
        G = torch.sigmoid(Z / tg)
        dG_dZ = (G * (1.0 - G)) / tg

        Wf = Wf * self.mask_offdiag
        dWf_dM = dWf_dM * self.mask_offdiag
        G = G * self.mask_offdiag
        dG_dZ = dG_dZ * self.mask_offdiag

        A = Wf * G
        return A, Wf, G, dWf_dM, dG_dZ

    @torch.no_grad()
    def _barrier_struct(self, A: torch.Tensor, G: torch.Tensor, cfg: DagmaWG31Config) -> torch.Tensor:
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

    @torch.no_grad()
    def _objective_value(self, A: torch.Tensor, G: torch.Tensor, mu: float, s: float, cfg: DagmaWG31Config) -> Tuple[float, float, float, float]:
        scale = float(self._cov_scale_factor)
        lambda1_eff = float(cfg.lambda1) / scale
        score = self._score_value(A)
        l1 = A.abs().sum()
        h = self._h_value(self._barrier_struct(A, G, cfg), s=float(s))
        obj = float(mu) * (float(score.item()) + lambda1_eff * float(l1.item())) + float(h.item())
        return float(score.item()), float(l1.item()), float(h.item()), obj

    @torch.no_grad()
    def minimize(
        self,
        M_init: torch.Tensor,
        Z_init: torch.Tensor,
        *,
        mu: float,
        s: float,
        max_iter: int,
        lr: float,
        cfg: DagmaWG31Config,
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

            gM = gM * self.mask_offdiag
            gZ = gZ * self.mask_offdiag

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
                self.vprint(
                    f"[inner {it}] mu={mu:g} s={s:g} lr={lr:.2e} "
                    f"score={score:.6g} l1={l1:.6g} h={h:.6g} obj={obj_new:.6g} barrier_on={cfg.barrier_on}"
                )

                rel = torch.abs((obj_prev - obj_new) / obj_prev)
                if float(rel.item()) <= float(cfg.tol):
                    break
                obj_prev = torch.tensor(float(obj_new), device=M.device, dtype=M.dtype)

        return M, Z, True, lr

    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        cfg: DagmaWG31Config,
        return_device: Optional[torch.device] = None,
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

        for t in range(int(cfg.T)):
            inner_iters = int(cfg.max_iter) if (t == int(cfg.T) - 1) else int(cfg.warm_iter)
            s_t = float(s_list[t])
            lr_t = float(cfg.lr)

            self.vprint(
                f"\n[outer {t + 1}/{cfg.T}] start mu={mu:g} s={s_t:g} steps={inner_iters} lr={lr_t:.2e} "
                f"lambda1={cfg.lambda1:g} (eff={cfg.lambda1 / float(self._cov_scale_factor):g}) "
                f"barrier_on={cfg.barrier_on} w_bound={cfg.w_bound:g}"
            )

            success = False
            for r in range(int(cfg.max_retry)):
                M_new, Z_new, ok, _ = self.minimize(
                    M,
                    Z,
                    mu=mu,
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

        A, Wf, G, _, _ = self._build_WGA(M, Z, cfg)
        self.A_raw_est = A.detach().clone()
        A_out = A.detach().clone()
        A_out[A_out.abs() < float(cfg.w_threshold)] = 0.0

        self.A_est = A_out
        self.Wf_est = Wf.detach().clone()
        self.G_est = G.detach().clone()
        self.M_est = M.detach().clone()
        self.Z_est = Z.detach().clone()
        return A_out.to(return_device)


__all__ = ["DagmaWG31Config", "DagmaLinearWG31"]
