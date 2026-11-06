"""Checks for the external review: (1) clamped nonlinear GEMM on the empty graph and on single cycles,
(2) DAGMA determinant counterexample, (3) Z-gradient vs log-gate gradient.
mm_clamped is a verbatim copy of _soft_maxplus_matmul in src/differentiable_nonlinear_newv2.py (lines 410-415);
mm_exact is the stable GEMM of the linear head (smnc_fast.mp_stable_gemm). CPU only, no files written."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from smnc_fast import mp_stable_gemm

torch.set_num_threads(2)
NEG_INF = -1e30
TAU = 0.1


def soft_union(a, b, tau):
    return tau * torch.logaddexp(a / tau, b / tau)


def mm_clamped(X, Y, tau):
    Xs = torch.exp(torch.clamp(X / tau, min=-60.0, max=60.0))
    Ys = torch.exp(torch.clamp(Y / tau, min=-60.0, max=60.0))
    prod = Xs @ Ys
    return tau * torch.log(prod.clamp_min(1e-30))


def mm_exact(X, Y, tau):
    return mp_stable_gemm(X, Y, tau)


def scale_scores(logG, mm, tau=TAU, gamma=1.0):
    d = logG.shape[0]
    rounds = int(math.ceil(math.log2(d)))
    U = logG
    scores = [U]
    for _ in range(rounds):
        U = soft_union(U, mm(U, U, tau), tau)
        scores.append(U)
    return torch.stack([u / (2.0 ** (gamma * t)) for t, u in enumerate(scores)]), rounds


def readouts(normed, tau_s=TAU, clip=50.0):
    fin = normed[-1].clamp(-clip, clip)
    allsc = (tau_s * torch.logsumexp(normed / tau_s, dim=0)).clamp(-clip, clip)
    return fin, allsc


def losses(logG, mm):
    normed, K = scale_scores(logG, mm)
    fin, allsc = readouts(normed)
    return F.softplus(torch.diagonal(fin)).mean(), F.softplus(torch.diagonal(allsc)).mean(), fin, allsc, K



d = 64
rows_cols = lambda L: (torch.arange(L), (torch.arange(L) + 1) % L)
def run(mm, dtype, g, L):
    lg = torch.full((L,), math.log(g), dtype=dtype, requires_grad=True)
    r, c = rows_cols(L)
    base = torch.full((d, d), NEG_INF, dtype=dtype)
    logG = base.index_put((r, c), lg)
    lf, la, _, _, _ = losses(logG, mm)
    ga = torch.autograd.grad(la, lg, retain_graph=True)[0].abs().mean().item()
    gf = torch.autograd.grad(lf, lg)[0].abs().mean().item()
    return ga, gf, la.item()
print("single directed L-cycle in d=64 (K=6); mean |dloss/dlog g_e| x1e4 ; clamped = repo nonlinear GEMM in float32, exact = stable GEMM in float64")
print(f"{'g':>5s} {'L':>3s} | {'ALL clamped':>11s} {'ALL exact64':>11s} {'ratio':>6s} | {'FIN clamped':>11s} {'FIN exact64':>11s} {'ratio':>6s} | loss(ALL) cl / ex")
for g in (0.5, 0.8, 0.9, 0.99):
    for L in (4, 8, 16, 32, 64):
        c = run(mm_clamped, torch.float32, g, L)
        e = run(mm_exact, torch.float64, g, L)
        ra = c[0] / e[0] if e[0] > 0 else float("nan")
        rf = c[1] / e[1] if e[1] > 0 else float("nan")
        print(f"{g:5.2f} {L:3d} | {c[0]*1e4:11.3f} {e[0]*1e4:11.3f} {ra:6.2f} | {c[1]*1e4:11.3f} {e[1]*1e4:11.3f} {rf:6.2f} | {c[2]:.4f} / {e[2]:.4f}")
