"""Nonlinear induced-structure ablation; existing linear solvers stay unchanged.

One MLP/optimizer, three variants: DAGMA, closure gamma=0, closure gamma=1.
There is NO independent WG decomposition in the historical nonlinear method.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from smnc_linear_ablation import NEG_INF, soft_maxplus

VARIANTS = ("dagma", "closure_raw", "smnc")
LABELS = {
    "dagma": "DAGMA nonlinear (matched MLP/optimizer)",
    "closure_raw": "Induced structure + closure (gamma=0)",
    "smnc": "Induced structure + closure (gamma=1)",
    "dagma_official": "DAGMA nonlinear (official package, audited wrapper)",
}


@dataclass(frozen=True)
class NonlinearConfig:
    T: int = 5
    s: tuple[float, ...] = (1., 1., 1., 1., 1.)
    mu_init: float = .3
    mu_factor: float = .1
    warm_iter: int = 10000
    max_iter: int = 10000
    lr: float = 2e-4
    checkpoint: int = 1000
    tol: float = -1.  # negative disables early stopping
    hidden: int = 20
    decoder_depth: int = 1
    bias: bool = True
    allow_self_loops: bool = True  # historical training; output diagonal is zero
    lambda1: float = 1e-4  # fc1 L1, not linear-adjacency L1
    lambda2: float = .005  # Adam coupled weight decay = mu * lambda2
    beta_1: float = .99
    beta_2: float = .999
    adam_eps: float = 1e-8
    max_retry: int = 20
    lr_min: float = 1e-10
    domain_tol: float = 1e-10
    loss_eps: float = 1e-12
    adjacency_eps: float = 1e-12  # head sqrt only; NOT exported adjacency
    a_to_p_c: float = .1
    a_to_p_eps: float = 1e-8
    mu_cycle: float = .1
    mu_cycle_factor: float = 1.
    cycle_every: int = 1
    smnc_gamma: float = 1.
    smnc_tau: float = .1
    smnc_scale_tau: float = .1
    cycle_head: str = "smnc_all"  # nonlinear newv2 used cycle_scales='all'
    smnc_matmul_backend: str = "stable_gemm"
    head_dtype: str = "float32"
    smnc_logit_clip: float = 0.

    def validate(self) -> None:
        v = asdict(self)
        for k, x in v.items():
            if isinstance(x, (int, float)) and not math.isfinite(float(x)):
                raise ValueError(f"{k} must be finite")
        for k in ("T", "warm_iter", "max_iter", "checkpoint", "hidden", "decoder_depth", "max_retry", "cycle_every"):
            if isinstance(v[k], bool) or not isinstance(v[k], int) or v[k] < 1:
                raise ValueError(f"{k} must be a positive integer")
        if len(self.s) != self.T or any(not math.isfinite(x) or x <= 0 for x in self.s):
            raise ValueError("Supply exactly T positive s values")
        for k in ("mu_init", "mu_factor", "lr", "lr_min", "adam_eps", "loss_eps", "adjacency_eps", "a_to_p_c", "smnc_tau", "smnc_scale_tau"):
            if v[k] <= 0:
                raise ValueError(f"{k} must be positive")
        if self.lr < self.lr_min or not 0 < self.a_to_p_eps < .5:
            raise ValueError("Invalid learning rate or probability epsilon")
        if min(self.lambda1, self.lambda2, self.mu_cycle, self.mu_cycle_factor, self.domain_tol, self.smnc_logit_clip) < 0:
            raise ValueError("Weights/tolerances must be nonnegative")
        if not 0 <= self.beta_1 < 1 or not 0 <= self.beta_2 < 1:
            raise ValueError("Adam betas must be in [0,1)")
        if self.cycle_head not in ("smnc_all", "smnc_final"):
            raise ValueError("Invalid cycle_head")
        if self.smnc_matmul_backend not in ("stable_gemm", "exact", "legacy_clipped"):
            raise ValueError("Invalid closure backend")
        if self.head_dtype not in ("float32", "float64"):
            raise ValueError("Invalid head dtype")


def variant_config(base: NonlinearConfig, variant: str) -> NonlinearConfig:
    if variant not in (*VARIANTS, "dagma_official"):
        raise ValueError(f"Unknown nonlinear variant: {variant}")
    cfg = replace(base, mu_cycle=base.mu_cycle if variant in VARIANTS[1:] else 0.,
                  smnc_gamma=1. if variant == "smnc" else 0.)
    cfg.validate()
    return cfg


class LocalLinear(nn.Module):
    def __init__(self, d: int, nin: int, nout: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d, nin, nout, dtype=torch.float64))
        self.bias = nn.Parameter(torch.empty(d, nout, dtype=torch.float64)) if bias else None
        nn.init.uniform_(self.weight, -1 / math.sqrt(nin), 1 / math.sqrt(nin))
        if self.bias is not None:
            nn.init.uniform_(self.bias, -1 / math.sqrt(nin), 1 / math.sqrt(nin))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.matmul(x.unsqueeze(2), self.weight.unsqueeze(0)).squeeze(2)
        return y + self.bias if self.bias is not None else y


class NonlinearMLP(nn.Module):
    def __init__(self, d: int, cfg: NonlinearConfig):
        super().__init__()
        self.d, self.cfg = d, cfg
        dims = [d] + [cfg.hidden] * cfg.decoder_depth + [1]
        self.register_buffer("I", torch.eye(d, dtype=torch.float64))
        mask = torch.ones(d, d, dtype=torch.float64)
        if not cfg.allow_self_loops:
            mask.fill_diagonal_(0)
        self.register_buffer("pair_mask", mask)
        self.fc1 = nn.Linear(d, d * cfg.hidden, bias=cfg.bias, dtype=torch.float64)
        nn.init.zeros_(self.fc1.weight)
        if self.fc1.bias is not None:
            nn.init.zeros_(self.fc1.bias)
        self.fc2 = nn.ModuleList([LocalLinear(d, a, b, cfg.bias) for a, b in zip(dims[1:-1], dims[2:])])

    def first_weights(self) -> torch.Tensor:
        return self.fc1.weight.view(self.d, self.cfg.hidden, self.d) * self.pair_mask.T[:, None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.first_weights().reshape_as(self.fc1.weight), self.fc1.bias)
        y = y.view(-1, self.d, self.cfg.hidden)
        for layer in self.fc2:
            y = layer(torch.sigmoid(y))
        return y.squeeze(-1)

    def adjacency_squared(self) -> torch.Tensor:
        return self.first_weights().square().sum(dim=1).T

    def adjacency(self, head: bool = False) -> torch.Tensor:
        return torch.sqrt(self.adjacency_squared() + (self.cfg.adjacency_eps if head else 0.)) * self.pair_mask

    def fc1_l1_reg(self) -> torch.Tensor:
        return self.first_weights().abs().sum()

    def h_func(self, s: float) -> torch.Tensor:
        return -torch.linalg.slogdet(s * self.I - self.adjacency_squared())[1] + self.d * math.log(s)

    @torch.no_grad()
    def project(self) -> None:
        w = self.fc1.weight.view(self.d, self.cfg.hidden, self.d)
        w.mul_(self.pair_mask.T[:, None, :])


@torch.no_grad()
def in_domain(a2: torch.Tensor, s: float, tol: float) -> bool:
    if not bool(torch.isfinite(a2).all()):
        return False
    eye = torch.eye(a2.shape[0], device=a2.device, dtype=a2.dtype)
    inv, info = torch.linalg.inv_ex(s * eye - a2)
    return int(info.item()) == 0 and bool(torch.isfinite(inv).all()) and not bool((inv < -tol).any())


def induced_probability(a: torch.Tensor, cfg: NonlinearConfig) -> torch.Tensor:
    p = (a / (a + cfg.a_to_p_c)).clamp(max=1 - cfg.a_to_p_eps)
    return p.masked_fill(torch.eye(a.shape[0], device=a.device, dtype=torch.bool), 0.)


def scale_scores(p: torch.Tensor, cfg: NonlinearConfig) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.float32 if cfg.head_dtype == "float32" else torch.float64
    p = p.to(dtype)
    absent = (p <= 0) | torch.eye(p.shape[0], device=p.device, dtype=torch.bool)
    safe = torch.where(absent, torch.ones_like(p), p.clamp(cfg.a_to_p_eps, 1 - cfg.a_to_p_eps))
    u = torch.log(safe).masked_fill(absent, NEG_INF)
    scores = [u]
    for _ in range(math.ceil(math.log2(p.shape[0]))):
        if cfg.smnc_matmul_backend == "legacy_clipped":
            mass = torch.exp((u / cfg.smnc_tau).clamp(-60, 60))
            uu = cfg.smnc_tau * torch.log((mass @ mass).clamp_min(1e-30))
        else:
            uu = soft_maxplus(u, u, cfg.smnc_tau, cfg.smnc_matmul_backend)
        u = cfg.smnc_tau * torch.logaddexp(u / cfg.smnc_tau, uu / cfg.smnc_tau)
        scores.append(u)
    return torch.stack(scores), torch.stack([v / 2. ** (cfg.smnc_gamma * k) for k, v in enumerate(scores)])


def cycle_loss(a: torch.Tensor, cfg: NonlinearConfig) -> torch.Tensor:
    _, scores = scale_scores(induced_probability(a, cfg), cfg)
    logits = scores[-1] if cfg.cycle_head == "smnc_final" else cfg.smnc_scale_tau * torch.logsumexp(scores / cfg.smnc_scale_tau, dim=0)
    if cfg.smnc_logit_clip > 0:
        logits = logits.clamp(-cfg.smnc_logit_clip, cfg.smnc_logit_clip)
    return F.softplus(logits.diagonal().to(a.dtype)).mean()


def objective(model: NonlinearMLP, x: torch.Tensor, cfg: NonlinearConfig,
              mu: float, mc: float, s: float, step: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    score = .5 * x.shape[1] * torch.log(((model(x) - x).square().sum() / len(x)).clamp_min(cfg.loss_eps))
    h, l1 = model.h_func(s), model.fc1_l1_reg()
    cyc = cycle_loss(model.adjacency(head=True), cfg) if mc and step % cfg.cycle_every == 0 else x.new_zeros(())
    loss = mu * (score + cfg.lambda1 * l1) + h + mc * cyc
    return loss, dict(score=score, h=h, l1=l1, cycle_loss=cyc)


class NonlinearSolver:
    def __init__(self, cfg: NonlinearConfig, device: str = "cpu", verbose: bool = False):
        cfg.validate()
        self.cfg, self.device, self.verbose = cfg, torch.device(device), verbose
        self.attempts: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.total_updates = self.closure_grad_evals = 0

    def _stage(self, x, mu, mc, s, steps, lr, decay, stage, retry):
        c, m = self.cfg, self.model
        opt = torch.optim.Adam(m.parameters(), lr=lr, betas=(c.beta_1, c.beta_2),
                               eps=c.adam_eps, weight_decay=mu * c.lambda2)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=.8) if decay else None
        prev = 1e16
        for it in range(1, steps + 1):
            if not in_domain(m.adjacency_squared(), s, c.domain_tol):
                return False, "out_of_domain", opt.param_groups[0]["lr"]
            opt.zero_grad(set_to_none=True)
            loss, info = objective(m, x, c, mu, mc, s, it)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite nonlinear objective")
            loss.backward()
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in m.parameters()):
                raise FloatingPointError("Nonfinite nonlinear gradient")
            opt.step()
            m.project()
            self.total_updates += 1
            self.closure_grad_evals += int(bool(mc) and it % c.cycle_every == 0)
            if sch is not None and it % 1000 == 0:
                sch.step()
            if (it - 1) % c.checkpoint == 0 or it == steps:
                val = float(loss.detach())
                row = dict(stage=stage, retry=retry, iteration=it, mu=mu, mu_cycle=mc, s=s,
                           lr=opt.param_groups[0]["lr"], objective=val, **{k: float(v.detach()) for k, v in info.items()})
                self.history.append(row)
                if self.verbose:
                    print(row, flush=True)
                if c.tol >= 0 and abs(prev - val) / max(abs(prev), 1e-16) <= c.tol:
                    ok = in_domain(m.adjacency_squared(), s, c.domain_tol)
                    return ok, "converged" if ok else "final_out_of_domain", opt.param_groups[0]["lr"]
                prev = val
        ok = in_domain(m.adjacency_squared(), s, c.domain_tol)
        return ok, "budget_completed" if ok else "final_out_of_domain", opt.param_groups[0]["lr"]

    def fit(self, x: torch.Tensor, initial_state: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        c = self.cfg
        x = torch.as_tensor(x, device=self.device, dtype=torch.float64)
        if x.ndim != 2 or min(x.shape) < 2 or not bool(torch.isfinite(x).all()):
            raise ValueError("X must be finite n x d, n,d >= 2")
        self.model = NonlinearMLP(x.shape[1], c).to(self.device)
        if initial_state is not None:
            self.model.load_state_dict(initial_state, strict=True)
        self.model.project()
        self.initial_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.attempts, self.history = [], []
        self.total_updates = self.closure_grad_evals = 0
        mu, mc, lr = c.mu_init, c.mu_cycle, c.lr
        for stage, initial_s in enumerate(c.s, 1):
            steps = c.max_iter if stage == c.T else c.warm_iter
            saved = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            s, success = initial_s, False
            for retry in range(c.max_retry):
                self.model.load_state_dict(saved)
                before = self.total_updates
                try:
                    ok, reason, lr_end = self._stage(x, mu, mc, s, steps, lr, retry > 0, stage, retry)
                except Exception as exc:
                    self.attempts.append(dict(stage=stage, retry=retry, s=s, lr_start=lr,
                                             updates=self.total_updates-before, success=False, reason=repr(exc)))
                    raise
                self.attempts.append(dict(stage=stage, retry=retry, mu=mu, mu_cycle=mc, s=s,
                                         lr_start=lr, lr_end=lr_end, updates=self.total_updates-before, success=ok, reason=reason))
                if ok:
                    success = True
                    break
                lr *= .5
                s = 1.
                if lr < c.lr_min:
                    break
            if not success:
                self.model.load_state_dict(saved)
                raise RuntimeError(f"Nonlinear stage {stage} failed; no successful result was produced")
            mu *= c.mu_factor
            mc *= c.mu_cycle_factor
        with torch.no_grad():
            if not all(bool(torch.isfinite(p).all()) for p in self.model.parameters()):
                raise FloatingPointError("Nonfinite final decoder")
            full = self.model.adjacency()
            self.diagonal_max = float(full.diagonal().max())
            self.A_raw = full.clone().fill_diagonal_(0.)
            self.G_est = induced_probability(self.model.adjacency(head=True), c)
        return self.A_raw.detach().clone()


def validate_official_config(cfg: NonlinearConfig) -> None:
    cfg.validate()
    if cfg.mu_cycle or not cfg.allow_self_loops or not cfg.bias:
        raise ValueError("Official reference requires mu_cycle=0, bias=True, allow_self_loops=True")
    for name, value in dict(beta_1=.99, beta_2=.999, adam_eps=1e-8, lr_min=1e-10).items():
        if getattr(cfg, name) != value:
            raise ValueError(f"Official nonlinear DAGMA fixes {name}={value}")


def fit_official_dagma(x: torch.Tensor, cfg: NonlinearConfig, initial_state: dict[str, torch.Tensor]):
    """Real dagma.nonlinear package, same initial weights, with safety checks.

    Supports CPU/CUDA; moves the official non-buffer identity explicitly.
    No package fallback. Restores the global dtype changed by official code.
    """
    validate_official_config(cfg)
    from dagma.nonlinear import DagmaMLP, DagmaNonlinear

    class Audited(DagmaNonlinear):
        def minimize(self, *args, **kwargs):
            if self.retry >= cfg.max_retry:
                raise RuntimeError("Official nonlinear DAGMA exceeded retry cap")
            b = inspect.signature(DagmaNonlinear.minimize).bind(self, *args, **kwargs)
            b.arguments["tol"] = cfg.tol
            before = self.forward_calls
            ok = super().minimize(*b.args[1:], **b.kwargs)
            s, lr = float(b.arguments["s"]), float(b.arguments["lr"])
            with torch.no_grad():
                a2 = self.model.fc1.weight.view(self.model.d, -1, self.model.d).square().sum(1).T
                finite = all(bool(torch.isfinite(p).all()) for p in self.model.parameters())
                ok = bool(ok) and finite and in_domain(a2, s, cfg.domain_tol)
            self.attempts.append(dict(stage=self.stage, retry=self.retry, s=s, lr_start=lr,
                                     updates=self.forward_calls-before, success=ok))
            if ok:
                self.stage += 1
                self.retry = 0
            else:
                self.retry += 1
                if lr * .5 < cfg.lr_min:
                    raise RuntimeError("Official nonlinear DAGMA reached learning-rate floor")
            return ok

    previous_dtype = torch.get_default_dtype()
    try:
        model = DagmaMLP([x.shape[1]] + [cfg.hidden] * cfg.decoder_depth + [1], bias=True, dtype=torch.float64).to(x.device)
        model.I = model.I.to(x.device)
        model.load_state_dict({k: initial_state[k].to(x.device) for k in model.state_dict()}, strict=True)
        fitted = Audited(model, verbose=False, dtype=torch.float64)
        fitted.stage, fitted.retry, fitted.forward_calls, fitted.attempts = 1, 0, 0, []
        def count_calls(_m, _x, _y):
            fitted.forward_calls += 1
        hook = model.register_forward_hook(count_calls)
        try:
            a = fitted.fit(x.clone(), lambda1=cfg.lambda1, lambda2=cfg.lambda2, T=cfg.T,
                           mu_init=cfg.mu_init, mu_factor=cfg.mu_factor, s=list(cfg.s),
                           warm_iter=cfg.warm_iter, max_iter=cfg.max_iter, lr=cfg.lr,
                           checkpoint=cfg.checkpoint, w_threshold=0.)
        finally:
            hook.remove()
        if fitted.stage != cfg.T + 1 or not np.isfinite(a).all():
            raise RuntimeError("Official nonlinear fit did not complete successfully")
        diag = float(np.diag(a).max())
        np.fill_diagonal(a, 0.)
        audit = dict(total_updates=fitted.forward_calls, attempts=fitted.attempts, diagonal_max=diag,
                     device=str(x.device), official_wrapper=True,
                     note="Official minimize + tolerance/retry cap/final domain check; post-retry LR not exposed")
        trained = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return torch.tensor(a, dtype=torch.float64), audit, trained
    finally:
        torch.set_default_dtype(previous_dtype)
