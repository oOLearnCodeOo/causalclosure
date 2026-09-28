"""Experimental bounded-weight / Bernoulli-structure linear SEM.

This is a NEW solver, not a drop-in reproduction of the original optimizer.
ST mode fits actual binary graph samples. The optional exact estimator integrates
those Bernoulli samples analytically; it is NOT the soft-product score alone.
The original SMNC head is reused on probabilities. No truth/order input is used.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from typing import Callable, Literal

import torch
from torch import nn

from differentiable_order_wg_newv2_debug import (
    DagmaTorchLinearWGNewV2, DagmaWGNewV2Config,
)


@dataclass
class NewHardGateConfig:
    gate_mode: Literal['hard', 'soft'] = 'hard'
    fit_estimator: Literal['st_bernoulli', 'exact_bernoulli'] = 'st_bernoulli'
    variant: Literal['no_cycle', 'raw', 'normalized'] = 'normalized'
    w_bound: float = 5.0
    init_prob: float = 0.1
    init_weight_std: float = 0.0
    relaxation_tau: float = 1.0
    mc_samples: int = 4
    T: int = 5
    warm_iter: int = 10000
    max_iter: int = 10000
    lr: float = 3e-4
    beta1: float = 0.99
    beta2: float = 0.999
    adam_eps: float = 1e-8
    mu_init: float = 10.0
    mu_factor: float = 0.1
    s: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6)
    lambda1: float = 0.03
    lambda_weight: float = 0.0
    lambda_prob: float = 0.0
    # Deterministic barrier stays on the mean adjacency W*P, not sampled W*H.
    mu_cycle: float = 0.1
    mu_cycle_factor: float = 0.1
    smnc_tau: float = 0.1
    head_dtype: Literal['float32', 'float64'] = 'float64'
    smnc_backend: Literal['stable_gemm', 'exact'] = 'stable_gemm'
    gate_threshold: float = 0.5
    w_threshold: float = 0.3
    log_every: int = 1000
    max_backtracks: int = 20
    lr_min: float = 1e-12
    seed: int = 1

    def validate(self) -> None:
        if self.gate_mode not in ('hard', 'soft') or self.fit_estimator not in ('st_bernoulli', 'exact_bernoulli'):
            raise ValueError('Unknown gate mode or fit estimator')
        if self.variant not in ('no_cycle', 'raw', 'normalized'):
            raise ValueError('Unknown cycle variant')
        if self.head_dtype not in ('float32', 'float64') or self.smnc_backend not in ('stable_gemm', 'exact'):
            raise ValueError('Unsupported head dtype/backend')
        for key in ('w_bound', 'relaxation_tau', 'lr', 'adam_eps', 'mu_init', 'mu_factor',
                    'smnc_tau', 'lr_min'):
            v = float(getattr(self, key))
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f'{key} must be finite and positive')
        for key in ('init_weight_std', 'lambda1', 'lambda_weight', 'lambda_prob', 'mu_cycle', 'mu_cycle_factor', 'w_threshold'):
            v = float(getattr(self, key))
            if not math.isfinite(v) or v < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
        if not 0 < self.init_prob < 1 or not 0 < self.gate_threshold < 1:
            raise ValueError('init_prob and gate_threshold must lie in (0,1)')
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError('Adam betas must lie in [0,1)')
        for key in ('T', 'warm_iter', 'max_iter', 'mc_samples', 'log_every', 'max_backtracks'):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f'{key} must be a positive integer')
        if not self.s or any(not math.isfinite(float(v)) or v <= 0 for v in self.s):
            raise ValueError('s must contain positive finite values')
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError('seed must be a uint32 integer')
        if self.variant != 'no_cycle' and self.mu_cycle <= 0:
            raise ValueError('Closure variants require positive mu_cycle')


def covariance_score(cov: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    """1/(2n)||X-XA||^2 for centered X; batch graph scores are averaged."""
    eye = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
    residual = eye - adjacency
    return 0.5 * (residual * (cov @ residual)).sum(dim=(-2, -1)).mean()


def expected_bernoulli_score(cov: torch.Tensor, w: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Exact expected squared loss for independent edgewise Bernoulli masks.

    R(WP) + 1/2 sum_ij Sigma_ii W_ij^2 P_ij(1-P_ij).
    Removing the second term would silently restore soft-product compensation.
    """
    variance = 0.5 * (cov.diagonal()[:, None] * w.square() * p * (1 - p)).sum()
    return covariance_score(cov, w * p) + variance


def bernoulli_st(logits: torch.Tensor, uniforms: torch.Tensor, tau: float) -> torch.Tensor:
    """Binary forward; Binary-Concrete derivative (biased straight-through).

    The two temperatures are NOT conflated: P=sigmoid(logits) regardless of tau.
    One uniform per graph and edge; a graph mask is shared by all data rows.
    """
    if tau <= 0 or not math.isfinite(tau):
        raise ValueError('Relaxation temperature must be positive')
    eps = torch.finfo(logits.dtype).eps
    u = uniforms.clamp(eps, 1 - eps)
    perturbed = logits + u.log() - torch.log1p(-u)
    soft = torch.sigmoid(perturbed / tau)
    hard = (perturbed >= 0).to(logits.dtype)
    # Parentheses make the forward result exactly 0 or 1 in floating point.
    return hard + (soft - soft.detach())


@torch.no_grad()
def in_logdet_domain(a: torch.Tensor, s: float) -> bool:
    """Check rho(A*A)<s via a positive M-matrix witness, not determinant sign.

    For B>=0, (sI-B)x=1 with x>0 implies Bx<s*x, hence rho(B)<s.
    We also check the numerical residual and strict inequality.
    """
    if not bool(torch.isfinite(a).all()):
        return False
    b = a.square()
    eye = torch.eye(len(a), dtype=a.dtype, device=a.device)
    one = torch.ones(len(a), dtype=a.dtype, device=a.device)
    x, info = torch.linalg.solve_ex(s * eye - b, one)
    if int(info.item()) or not bool(torch.isfinite(x).all()) or not bool((x > 0).all()):
        return False
    slack = s * x - b @ x
    return bool((slack > 0).all() and torch.allclose(slack, one, atol=1e-7, rtol=1e-7))


def logdet_barrier(a: torch.Tensor, s: float) -> torch.Tensor:
    matrix = s * torch.eye(len(a), dtype=a.dtype, device=a.device) - a.square()
    sign, logabs = torch.linalg.slogdet(matrix)
    if float(sign.detach()) <= 0:
        raise FloatingPointError('Invalid logdet sign; check mean-adjacency domain')
    return len(a) * math.log(s) - logabs


class _ReferenceSafeHead(DagmaTorchLinearWGNewV2):
    def _soft_maxplus_matmul_exact(self, x, y, tau):
        valid = (x > -5e29)[:, :, None] & (y > -5e29)[None, :, :]
        scores = (x[:, :, None] + y[None, :, :]) / tau
        scores = torch.where(valid, scores, torch.full_like(scores, -1e30))
        result = tau * torch.logsumexp(scores, dim=1)
        return torch.where(valid.any(dim=1), result, torch.full_like(result, -1e30))


class NewHardGateLinear(nn.Module):
    def __init__(self, d: int, cfg: NewHardGateConfig, device: str | torch.device = 'cpu'):
        super().__init__()
        cfg.validate()
        if d < 2:
            raise ValueError('d must be >=2')
        self.cfg = replace(cfg)
        self.d = int(d)
        device = torch.device(device)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('This experimental implementation supports CPU/CUDA only')
        self.register_buffer('offdiag', 1 - torch.eye(d, dtype=torch.float64, device=device))
        # CPU initialization is paired even when execution moves to CUDA.
        gen = torch.Generator(device='cpu').manual_seed(cfg.seed)
        m = torch.randn((d, d), dtype=torch.float64, generator=gen) * cfg.init_weight_std
        self.M = nn.Parameter(m.to(device) * self.offdiag)
        self.Z = nn.Parameter(torch.full((d, d), math.log(cfg.init_prob / (1-cfg.init_prob)),
                                        dtype=torch.float64, device=device))
        self.project_diagonal()
        self.generator = torch.Generator(device=device).manual_seed(cfg.seed + 100000)
        self.head = _ReferenceSafeHead(d, device, dtype=torch.float64, verbose=False)
        self.head_cfg = DagmaWGNewV2Config(mu_rel=0., mu_cycle=cfg.mu_cycle, tau_g=1.,
            cycle_head='smnc_final', smnc_gamma=0. if cfg.variant == 'raw' else 1.,
            smnc_tau=cfg.smnc_tau, smnc_matmul_backend=cfg.smnc_backend,
            head_dtype=cfg.head_dtype, smnc_logit_clip=0., verbose=False)
        self.records: list[dict] = []
        self.cov = None
        self.data_mean = None
        self.completed = False

    @torch.no_grad()
    def project_diagonal(self) -> None:
        self.M.fill_diagonal_(0.)
        self.Z.fill_diagonal_(-30.)

    def factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.cfg.w_bound * torch.tanh(self.M) * self.offdiag,
                torch.sigmoid(self.Z) * self.offdiag)

    def sample_adjacency(self, uniforms: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        w, _ = self.factors()
        if uniforms is None:
            uniforms = torch.rand((self.cfg.mc_samples, self.d, self.d), dtype=self.Z.dtype,
                                  device=self.Z.device, generator=self.generator)
        if uniforms.device != self.Z.device or uniforms.shape[-2:] != self.Z.shape:
            raise ValueError('Uniform samples must match logits device and graph shape')
        h = bernoulli_st(self.Z, uniforms, self.cfg.relaxation_tau) * self.offdiag
        return w * h, h

    def objective(self, cov: torch.Tensor, mu: float, mu_cycle: float, s: float,
                  uniforms: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        w, p = self.factors()
        if self.cfg.gate_mode == 'soft':
            fit = covariance_score(cov, w*p)
        elif self.cfg.fit_estimator == 'exact_bernoulli':
            fit = expected_bernoulli_score(cov, w, p)
        else:
            a, _ = self.sample_adjacency(uniforms)
            fit = covariance_score(cov, a)
        # E|W*H|_1 = sum |W|*P. Do NOT penalize random mask L1 differently.
        l1 = (w.abs()*p).sum()
        regularizer = self.cfg.lambda1*l1 + self.cfg.lambda_weight*w.square().sum() + self.cfg.lambda_prob*p.sum()
        barrier = logdet_barrier(w*p, s)
        cycle = fit.new_zeros(())
        if mu_cycle:
            # Reuse the original head; probability logits are Z, no log(P) floor.
            head_z = self.Z.to(dtype=getattr(torch, self.cfg.head_dtype))
            _, _, cycle = self.head._compute_head_and_losses_from_Z(head_z, self.head_cfg)
            cycle = cycle.to(fit.dtype)
        total = mu*(fit+regularizer) + barrier + mu_cycle*cycle
        return total, dict(fit=fit, expected_l1=l1, barrier=barrier, cycle=cycle)

    @torch.no_grad()
    def export(self) -> dict[str, torch.Tensor]:
        w, p = self.factors()
        h = (p >= self.cfg.gate_threshold).to(w.dtype) * self.offdiag
        hard = w*h
        mean = w*p
        model = hard if self.cfg.gate_mode == 'hard' else mean
        effective = torch.where(model.abs() >= self.cfg.w_threshold, model, torch.zeros_like(model))
        return {k: v.detach().cpu().clone() for k, v in dict(
            M=self.M, Z=self.Z, Wf=w, P=p, H=h, A_hard=hard, A_mean=mean,
            A_model=model, A_effective=effective).items()}

    def fit(self, x: torch.Tensor, callback: Callable | None = None) -> 'NewHardGateLinear':
        """Fit using X only. Callback receives detached state and cannot change fit.

        Fixed accepted-step budgets; stochastic objective is not an early-stop test.
        Adam is reset per outer stage. Failed domain proposals reuse the SAME mask,
        restore both parameters and optimizer, and halve lr. No rejection resampling.
        """
        if self.cov is not None:
            raise RuntimeError('Create a fresh solver for each paired fit')
        x = torch.as_tensor(x, dtype=torch.float64, device=self.M.device).detach()
        if x.ndim != 2 or x.shape[1] != self.d or len(x) < 2 or not bool(torch.isfinite(x).all()):
            raise ValueError('X must be finite (n,d), n>=2')
        self.data_mean = x.mean(0)
        centered = x-self.data_mean
        self.cov = centered.T @ centered / len(x)
        cfg = self.cfg
        mu, mc, total_steps = cfg.mu_init, (0. if cfg.variant == 'no_cycle' else cfg.mu_cycle), 0
        lr = cfg.lr

        def record(stage: int, local: int, s: float, rejected: int) -> None:
            with torch.no_grad():
                w, p = self.factors()
                row = dict(stage=stage, stage_step=local, updates=total_steps, mu=mu, mu_cycle=mc,
                    s_actual=s, s_requested=float(cfg.s[min(stage-1, len(cfg.s)-1)]), lr=lr,
                    rejected_proposals=rejected,
                    mean_fit=float(covariance_score(self.cov,w*p)),
                    expected_hard_fit=float(expected_bernoulli_score(self.cov,w,p)),
                    hard_export_fit=float(covariance_score(self.cov,w*(p>=cfg.gate_threshold))),
                    barrier=float(logdet_barrier(w*p,s)), mean_probability=float(p.sum()/(self.d*(self.d-1))))
            if not all(math.isfinite(v) for v in row.values()):
                raise FloatingPointError('Nonfinite diagnostics')
            self.records.append(row)
            if callback is not None:
                callback(dict(row), self.export())

        for stage in range(1, cfg.T+1):
            s = float(cfg.s[min(stage-1, len(cfg.s)-1)])
            with torch.no_grad():
                w,p = self.factors()
                if not in_logdet_domain(w*p, s):
                    rho = float(torch.linalg.eigvals((w*p).square()).abs().max())
                    s = max(s, 1.1*rho + 1e-6)
                if not in_logdet_domain(w*p,s):
                    raise FloatingPointError('Cannot establish stage logdet domain')
            optimizer = torch.optim.Adam(self.parameters(), lr=lr, betas=(cfg.beta1,cfg.beta2), eps=cfg.adam_eps)
            rejected = 0
            record(stage, 0, s, rejected)
            steps = cfg.max_iter if stage == cfg.T else cfg.warm_iter
            for local in range(1,steps+1):
                uniforms = None
                if cfg.gate_mode == 'hard' and cfg.fit_estimator == 'st_bernoulli':
                    uniforms = torch.rand((cfg.mc_samples,self.d,self.d), dtype=self.M.dtype,
                                          device=self.M.device, generator=self.generator)
                # A proposal is stochastic only in its fixed uniforms, not in retries.
                saved_params = [t.detach().clone() for t in self.parameters()]
                saved_opt = copy.deepcopy(optimizer.state_dict())
                accepted = False
                for attempt in range(cfg.max_backtracks+1):
                    optimizer.zero_grad(set_to_none=True)
                    loss,_ = self.objective(self.cov,mu,mc,s,uniforms)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite objective; do not report a completed fit')
                    loss.backward()
                    if any(t.grad is None or not bool(torch.isfinite(t.grad).all()) for t in self.parameters()):
                        raise FloatingPointError('Nonfinite/missing gradient')
                    optimizer.step()
                    self.project_diagonal()
                    with torch.no_grad():
                        w,p = self.factors()
                        accepted = in_logdet_domain(w*p,s)
                    if accepted:
                        break
                    with torch.no_grad():
                        for t,old in zip(self.parameters(),saved_params): t.copy_(old)
                    optimizer.load_state_dict(saved_opt)
                    lr *= 0.5
                    rejected += 1
                    for group in optimizer.param_groups: group['lr'] = lr
                    if lr < cfg.lr_min:
                        break
                if not accepted:
                    raise RuntimeError('Mean-adjacency domain backtracking exhausted; fit incomplete')
                total_steps += 1
                if local%cfg.log_every == 0 or local == steps:
                    record(stage,local,s,rejected)
            mu *= cfg.mu_factor
            mc *= cfg.mu_cycle_factor
        self.completed = True
        return self
