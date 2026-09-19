"""Cue-free linear component ablations; existing experiment modules are untouched.

Backbone: the repository's DAGMA-style analytical gradients and stagewise Adam.
Closure: the user's uploaded differentiable_order_wg_newv2_debug(6).py,
with the same dyadic recurrence and final/all-scale readouts. This module adds
explicit parameterization switches, finite-value checks and failure reporting.
No order targets, hard order masks, covariance policies or DAG projection.
"""
from __future__ import annotations

import math
import inspect
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

NEG_INF = -1e30
VARIANTS = ("dagma", "wg", "bounded_wg", "closure_raw", "smnc")
LABELS = {
    "dagma": "DAGMA (matched Torch backbone)",
    "wg": "WG only (free weights)",
    "bounded_wg": "Bounded WG only",
    "closure_raw": "Bounded WG + closure (gamma=0)",
    "smnc": "Bounded WG + closure (gamma=1)",
    "dagma_official": "DAGMA (official NumPy implementation, CPU)",
}


@dataclass(frozen=True)
class AblationConfig:
    T: int = 5
    s: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6)
    mu_init: float = 10.0
    mu_factor: float = 0.1
    warm_iter: int = 20000
    max_iter: int = 10000
    lr: float = 5e-3
    checkpoint: int = 1000
    tol: float = -1.0  # negative => fixed nominal budget, no early stopping
    lambda1: float = 0.01
    beta_1: float = 0.99
    beta_2: float = 0.999
    adam_eps: float = 1e-8
    max_retry: int = 30
    s_increase: float = 0.1
    lr_shrink: float = 0.5
    lr_min: float = 1e-16
    use_gate: bool = True
    weight_bounded: bool = True
    w_bound: float = 5.0
    tau_g: float = 1.0
    z_init_offdiag: float = -4.0
    mu_cycle: float = 1.0
    mu_cycle_factor: float = 1.0
    cycle_every: int = 1
    smnc_gamma: float = 1.0
    smnc_tau: float = 0.1
    smnc_scale_tau: float = 0.1
    cycle_head: str = "smnc_final"
    smnc_matmul_backend: str = "stable_gemm"
    head_dtype: str = "float32"
    smnc_logit_clip: float = 0.0  # no artificial clipping-induced zero gradients

    def validate(self) -> None:
        values = asdict(self)
        for name, value in values.items():
            if isinstance(value, (int, float)) and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        for name in ("T", "warm_iter", "max_iter", "checkpoint", "max_retry", "cycle_every"):
            if isinstance(values[name], bool) or not isinstance(values[name], int) or values[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        if len(self.s) != self.T or any(not math.isfinite(x) or x <= 0 for x in self.s):
            raise ValueError("Supply exactly T positive values in s")
        for name in ("mu_init", "mu_factor", "lr", "adam_eps", "lr_min", "w_bound", "tau_g", "smnc_tau", "smnc_scale_tau"):
            if values[name] <= 0:
                raise ValueError(f"{name} must be positive")
        if self.lr < self.lr_min or self.s_increase < 0 or not 0 < self.lr_shrink < 1:
            raise ValueError("Invalid retry parameters")
        if not 0 <= self.beta_1 < 1 or not 0 <= self.beta_2 < 1:
            raise ValueError("Adam betas must be in [0,1)")
        if min(self.lambda1, self.mu_cycle, self.mu_cycle_factor, self.smnc_logit_clip) < 0:
            raise ValueError("Penalty weights and clipping threshold must be nonnegative")
        if self.mu_cycle and not self.use_gate:
            raise ValueError("Closure requires a learned gate")
        if self.cycle_head not in ("smnc_final", "smnc_all"):
            raise ValueError("Use the SAME final/all readout for gamma=0 and gamma=1")
        if self.smnc_matmul_backend not in ("stable_gemm", "exact"):
            raise ValueError("Unsupported closure backend; no auto backend switching")
        if self.head_dtype not in ("float32", "float64"):
            raise ValueError("head_dtype must be float32 or float64")


def variant_config(base: AblationConfig, variant: str) -> AblationConfig:
    if variant not in (*VARIANTS, "dagma_official"):
        raise ValueError(f"Unknown variant: {variant}")
    cfg = replace(base, use_gate=variant not in ("dagma", "dagma_official"),
                  weight_bounded=variant in ("bounded_wg", "closure_raw", "smnc"),
                  mu_cycle=base.mu_cycle if variant in ("closure_raw", "smnc") else 0.0,
                  smnc_gamma=1.0 if variant == "smnc" else 0.0)
    cfg.validate()
    return cfg


def soft_maxplus(x: torch.Tensor, y: torch.Tensor, tau: float, backend: str) -> torch.Tensor:
    """Soft max-plus product. Absent paths contribute exactly zero exp-mass.

    GEMM matches the uploaded newv2 implementation; it can still underflow for
    highly disparate scores. Use float64/exact to diagnose numerical sensitivity.
    Exact mode avoids all-minus-infinity logsumexp backward NaNs.
    """
    vx, vy = x > NEG_INF / 2, y > NEG_INF / 2
    if backend == "exact":
        valid = vx[:, :, None] & vy[None, :, :]
        any_path = valid.any(dim=1)
        terms = (x[:, :, None] + y[None, :, :]) / tau
        terms = terms.masked_fill(~valid, -torch.inf)
        terms = torch.where(any_path[:, None, :], terms, torch.zeros_like(terms))
        out = tau * torch.logsumexp(terms, dim=1)
        return torch.where(any_path, out, torch.full_like(out, NEG_INF))
    if backend != "stable_gemm":
        raise ValueError(backend)
    r = x.masked_fill(~vx, -torch.inf).max(dim=1).values
    c = y.masked_fill(~vy, -torch.inf).max(dim=0).values
    rok, cok = torch.isfinite(r), torch.isfinite(c)
    r = torch.where(rok, r, torch.zeros_like(r))
    c = torch.where(cok, c, torch.zeros_like(c))
    xs = torch.where(vx & rok[:, None], torch.exp((x - r[:, None]) / tau), torch.zeros_like(x))
    ys = torch.where(vy & cok[None, :], torch.exp((y - c[None, :]) / tau), torch.zeros_like(y))
    prod = xs @ ys
    out = r[:, None] + c[None, :] + tau * torch.log(prod.clamp_min(torch.finfo(prod.dtype).tiny))
    return torch.where((prod > 0) & rok[:, None] & cok[None, :], out, torch.full_like(out, NEG_INF))


def closure_scores(log_g: torch.Tensor, cfg: AblationConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """The raw recurrence is independent of gamma. Normalize ONLY the readout."""
    rounds = math.ceil(math.log2(log_g.shape[0])) if log_g.shape[0] > 1 else 0
    u, scores = log_g, [log_g]
    for _ in range(rounds):
        uu = soft_maxplus(u, u, cfg.smnc_tau, cfg.smnc_matmul_backend)
        u = cfg.smnc_tau * torch.logaddexp(u / cfg.smnc_tau, uu / cfg.smnc_tau)
        scores.append(u)
    raw = torch.stack(scores)
    norm = torch.stack([u_t / 2.0 ** (cfg.smnc_gamma * k) for k, u_t in enumerate(scores)])
    return raw, norm


def cycle_loss(z: torch.Tensor, cfg: AblationConfig) -> torch.Tensor:
    diag = torch.eye(z.shape[0], device=z.device, dtype=torch.bool)
    log_g = F.logsigmoid(z / cfg.tau_g).masked_fill(diag, NEG_INF)
    _, norm = closure_scores(log_g, cfg)
    logits = norm[-1] if cfg.cycle_head == "smnc_final" else cfg.smnc_scale_tau * torch.logsumexp(norm / cfg.smnc_scale_tau, dim=0)
    if cfg.smnc_logit_clip > 0:
        logits = logits.clamp(-cfg.smnc_logit_clip, cfg.smnc_logit_clip)
    return F.softplus(logits.diagonal()).mean()


class LinearAblationSolver:
    """One shared optimizer for all five variants; barrier always h_s(A)."""
    def __init__(self, cfg: AblationConfig, device: str | torch.device = "cpu", verbose: bool = False):
        cfg.validate()
        self.cfg, self.device, self.verbose = cfg, torch.device(device), verbose
        self.history: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []
        self.total_updates = self.closure_grad_evals = 0

    def build(self, m: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, ...]:
        c = self.cfg
        w = c.w_bound * torch.tanh(m) if c.weight_bounded else m
        dw = c.w_bound * (1 - torch.tanh(m).square()) if c.weight_bounded else torch.ones_like(m)
        g = torch.sigmoid(z / c.tau_g) if c.use_gate else torch.ones_like(z)
        dg = g * (1 - g) / c.tau_g if c.use_gate else torch.zeros_like(z)
        w, dw, g, dg = [a * self.mask for a in (w, dw, g, dg)]
        return w * g, w, g, dw, dg

    @torch.no_grad()
    def domain(self, a: torch.Tensor, s: float) -> tuple[bool, torch.Tensor]:
        inv, info = torch.linalg.inv_ex(s * self.eye - a.square())
        inv = inv + 1e-16
        ok = int(info.item()) == 0 and bool(torch.isfinite(inv).all()) and not bool((inv < 0).any())
        return ok, inv

    def _head(self, z: torch.Tensor) -> torch.Tensor:
        dtype = torch.float32 if self.cfg.head_dtype == "float32" else torch.float64
        return cycle_loss(z.to(dtype), self.cfg)

    @torch.no_grad()
    def _stage(self, m0: torch.Tensor, z0: torch.Tensor, mu: float, mc: float, s: float,
               steps: int, lr: float, stage: int, retry: int) -> tuple[torch.Tensor, torch.Tensor, bool, float, int, str]:
        c = self.cfg
        m, z = m0.clone(), z0.clone()
        mm, vm, mz, vz = [torch.zeros_like(m) for _ in range(4)]
        b1p = b2p = 1.0
        prev_obj = 1e16
        prev_dm = prev_dz = None
        updates = 0
        for it in range(1, steps + 1):
            a, w, g, dw, dg = self.build(m, z)
            ok, inv = self.domain(a, s)
            while not ok:
                if it == 1 or s <= 0.9 or prev_dm is None:
                    return m, z, False, lr, updates, "out_of_domain"
                m.add_(prev_dm, alpha=lr)
                z.add_(prev_dz, alpha=lr)
                lr *= 0.5
                if lr <= c.lr_min:
                    return m, z, False, lr, updates, "learning_rate_floor"
                m.add_(prev_dm, alpha=-lr)
                z.add_(prev_dz, alpha=-lr)
                a, w, g, dw, dg = self.build(m, z)
                ok, inv = self.domain(a, s)
            grad_a = -mu * (self.cov @ (self.eye - a)) + mu * c.lambda1 * torch.sign(a) + 2 * a * inv.T
            gm, gz = grad_a * g * dw, grad_a * w * dg
            if mc and it % c.cycle_every == 0:
                with torch.enable_grad():
                    zv = z.detach().clone().requires_grad_(True)
                    extra, = torch.autograd.grad(mc * self._head(zv), (zv,))
                gz = gz + extra
                self.closure_grad_evals += 1
            gm, gz = gm * self.mask, gz * self.mask
            if not bool(torch.isfinite(gm).all() & torch.isfinite(gz).all()):
                return m, z, False, lr, updates, "nonfinite_gradient"
            b1p *= c.beta_1
            b2p *= c.beta_2
            directions = []
            for grad, mom, var in ((gm, mm, vm), (gz, mz, vz)):
                mom.mul_(c.beta_1).add_(grad, alpha=1 - c.beta_1)
                var.mul_(c.beta_2).addcmul_(grad, grad, value=1 - c.beta_2)
                directions.append((mom / (1 - b1p)) / ((var / (1 - b2p)).sqrt() + c.adam_eps))
            prev_dm, prev_dz = directions
            m.add_(prev_dm, alpha=-lr)
            z.add_(prev_dz, alpha=-lr)
            m.mul_(self.mask)
            z.mul_(self.mask)
            updates += 1
            self.total_updates += 1
            if it % c.checkpoint == 0 or it == steps:
                a, _, _, _, _ = self.build(m, z)
                ok, _ = self.domain(a, s)
                if not ok:
                    return m, z, False, lr, updates, "checkpoint_out_of_domain"
                dif = self.eye - a
                score = float((0.5 * torch.trace(dif.T @ self.cov @ dif)).item())
                h = float((-torch.linalg.slogdet(s * self.eye - a.square())[1] + self.d * math.log(s)).item())
                lc = float(self._head(z).item()) if mc else 0.0
                obj = mu * (score + c.lambda1 * float(a.abs().sum().item())) + h + mc * lc
                if not math.isfinite(obj):
                    return m, z, False, lr, updates, "nonfinite_objective"
                row = dict(stage=stage, retry=retry, iteration=it, mu=mu, mu_cycle=mc,
                           s=s, lr=lr, score=score, h=h, cycle_loss=lc, objective=obj)
                self.history.append(row)
                if self.verbose:
                    print(row, flush=True)
                if c.tol >= 0 and abs(prev_obj - obj) / max(abs(prev_obj), 1e-16) <= c.tol:
                    return m, z, True, lr, updates, "converged"
                prev_obj = obj
        return m, z, True, lr, updates, "budget_completed"

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        x = torch.as_tensor(x, dtype=torch.float64, device=self.device)
        if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2 or not bool(torch.isfinite(x).all()):
            raise ValueError("X must be a finite n x d matrix with n,d >= 2")
        self.history.clear()
        self.attempts.clear()
        self.total_updates = self.closure_grad_evals = 0
        self.d = x.shape[1]
        self.eye = torch.eye(self.d, dtype=x.dtype, device=x.device)
        self.mask = 1 - self.eye
        xc = x - x.mean(0, keepdim=True)
        self.cov = xc.T @ xc / x.shape[0]
        m = torch.zeros_like(self.eye)
        z = torch.full_like(m, c.z_init_offdiag) * self.mask
        self.A_init = self.build(m, z)[0].clone()  # zero for EVERY variant
        mu, mc = c.mu_init, c.mu_cycle
        for stage, s0 in enumerate(c.s, 1):
            steps = c.max_iter if stage == c.T else c.warm_iter
            s, lr, success = s0, c.lr, False
            for retry in range(c.max_retry):
                mn, zn, ok, lr_end, updates, reason = self._stage(m, z, mu, mc, s, steps, lr, stage, retry)
                self.attempts.append(dict(stage=stage, retry=retry, s=s, lr_start=lr,
                                         lr_end=lr_end, updates=updates, success=ok, reason=reason))
                if ok:
                    m, z, success = mn, zn, True
                    break
                if reason == "nonfinite_gradient":
                    raise FloatingPointError("Nonfinite gradient; inspect closure precision and data conditioning")
                s += c.s_increase
                lr *= c.lr_shrink
                if lr <= c.lr_min:
                    break
            if not success:
                raise RuntimeError(f"Stage {stage} failed; no successful result should be reported")
            mu *= c.mu_factor
            mc *= c.mu_cycle_factor
        self.A_raw, self.W_est, self.G_est, _, _ = self.build(m, z)
        self.M_est, self.Z_est = m, z
        return self.A_raw.detach().clone()


def fit_official_dagma(x: torch.Tensor, cfg: AblationConfig) -> tuple[torch.Tensor, dict[str, Any]]:
    """Optional actual official NumPy package, separate from the matched baseline.

    Same schedule/zero-diagonal restriction; tolerance is passed through minimize.
    No fake fallback when dagma is missing. CPU timings are NOT GPU-comparable.
    """
    cfg.validate()
    if cfg.use_gate or cfg.weight_bounded or cfg.mu_cycle:
        raise ValueError("Official DAGMA requires a direct-A configuration")
    # The official implementation hard-codes these values. Do not pretend that
    # changing their CLI counterparts also changes the external reference.
    fixed = {"adam_eps": 1e-8, "lr_shrink": 0.5, "s_increase": 0.1, "lr_min": 1e-16}
    for name, value in fixed.items():
        if getattr(cfg, name) != value:
            raise ValueError(f"Official DAGMA fixes {name} at {value}")
    xx = torch.as_tensor(x, dtype=torch.float64).detach().cpu().numpy().copy()
    if xx.ndim != 2 or min(xx.shape) < 2 or not np.isfinite(xx).all():
        raise ValueError("X must be a finite n x d matrix with n,d >= 2")
    try:
        from dagma.linear import DagmaLinear
    except ImportError as exc:
        raise ImportError("Install dagma to run dagma_official; no substitute was run") from exc

    class AuditedDagma(DagmaLinear):
        def __init__(self) -> None:
            super().__init__(loss_type="l2", verbose=False, dtype=np.float64)
            self.calls = self.updates = 0
            self.attempts: list[dict[str, Any]] = []
            self.stage = 1
            self.retry = 0

        def minimize(self, *args: Any, **kwargs: Any) -> Any:
            if self.retry >= cfg.max_retry:
                raise RuntimeError(f"Official DAGMA stage {self.stage} exceeded the retry safety cap")
            bound = inspect.signature(DagmaLinear.minimize).bind(self, *args, **kwargs)
            bound.arguments["tol"] = cfg.tol
            before = self.updates
            self.calls += 1
            out, ok = super().minimize(*bound.args[1:], **bound.kwargs)
            # Official code may return success at its learning-rate floor or
            # outside the domain after the final update. Record/check, do not
            # silently report such a matrix as an ordinary completed fit.
            effective_s = float(bound.arguments["s"])
            if ok:
                inv = np.linalg.inv(effective_s * np.eye(self.d) - out * out) + 1e-16
                if not np.isfinite(out).all() or not np.isfinite(inv).all() or (inv < 0).any():
                    raise FloatingPointError("Official DAGMA returned an invalid final stage point")
            self.attempts.append(dict(stage=self.stage, retry=self.retry,
                                     mu=float(bound.arguments["mu"]), s=effective_s,
                                     lr_start=float(bound.arguments["lr"]),
                                     updates=self.updates - before, success=bool(ok)))
            if ok:
                self.stage += 1
                self.retry = 0
            else:
                self.retry += 1
            return out, ok

        def _adam_update(self, *args: Any, **kwargs: Any) -> Any:
            self.updates += 1
            return super()._adam_update(*args, **kwargs)

    model = AuditedDagma()
    s = list(cfg.s)
    a = model.fit(xx, lambda1=cfg.lambda1, w_threshold=0.0, T=cfg.T,
                  mu_init=cfg.mu_init, mu_factor=cfg.mu_factor, s=s,
                  warm_iter=cfg.warm_iter, max_iter=cfg.max_iter, lr=cfg.lr,
                  checkpoint=cfg.checkpoint, beta_1=cfg.beta_1, beta_2=cfg.beta_2,
                  exclude_edges=tuple((i, i) for i in range(xx.shape[1])))
    if not np.isfinite(a).all() or np.any(np.diag(a) != 0):
        raise FloatingPointError("Official DAGMA returned an invalid adjacency")
    nominal = (cfg.T - 1) * cfg.warm_iter + cfg.max_iter
    return torch.as_tensor(a).clone(), dict(device="cpu", updates=model.updates,
        total_updates=model.updates, minimize_calls=model.calls, s_actual=s,
        nominal_updates=nominal, attempts=model.attempts,
        note="Official CPU implementation; internal backtracked learning rates are not exposed")
