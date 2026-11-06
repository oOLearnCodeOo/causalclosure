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


print("=== (1a) empty graph, d=100, tau=0.1 (all entries NEG_INF)")
G0 = torch.full((100, 100), NEG_INF, dtype=torch.float32)
for name, mm in (("clamped (repo nonlinear head)", mm_clamped), ("exact stable GEMM", mm_exact)):
    lf, la, fin, allsc, K = losses(G0, mm)
    sf, sa = fin[0, 0].item(), allsc[0, 0].item()
    print(f"{name:32s} K={K} final diag logit={sf:.5f} sigmoid={torch.sigmoid(torch.tensor(sf)).item():.5f} | "
          f"all-scale logit={sa:.5f} sigmoid={torch.sigmoid(torch.tensor(sa)).item():.5f} | "
          f"BCE final={lf.item():.5f} all-scale={la.item():.5f}")
f = TAU * math.log(1e-30)
print(f"floor tau*log(1e-30) = {f:.4f};  closed form U^(7)/128 = {(f + TAU*math.log(7))/128:.5f}")

print()
print("=== (1b) single directed L-cycle in d=64 (other nodes isolated), edges with gate g")
print("columns: mean |d loss / d log g_e| over cycle edges, x1e4;  loss value.  readout = soft all-scale (nonlinear head) / final scale")
d = 64
rows_cols = lambda L: (torch.arange(L), (torch.arange(L) + 1) % L)
print(f"{'g':>5s} {'L':>3s} | {'ALL clamped':>12s} {'ALL exact':>12s} | {'FIN clamped':>12s} {'FIN exact':>12s} | loss(ALL) clamped/exact")
for g in (0.5, 0.8, 0.9, 0.99):
    for L in (4, 8, 16, 32, 64):
        out = {}
        for name, mm in (("c", mm_clamped), ("e", mm_exact)):
            lg = torch.full((L,), math.log(g), dtype=torch.float32, requires_grad=True)
            r, c = rows_cols(L)
            base = torch.full((d, d), NEG_INF, dtype=torch.float32)
            logG = base.index_put((r, c), lg)
            lf, la, _, _, _ = losses(logG, mm)
            ga = torch.autograd.grad(la, lg, retain_graph=True)[0].abs().mean().item()
            gf = torch.autograd.grad(lf, lg)[0].abs().mean().item()
            out[name] = (ga, gf, la.item())
        print(f"{g:5.2f} {L:3d} | {out['c'][0]*1e4:12.3f} {out['e'][0]*1e4:12.3f} | {out['c'][1]*1e4:12.3f} {out['e'][1]*1e4:12.3f} | {out['c'][2]:.4f}/{out['e'][2]:.4f}")

print()
print("=== (2) DAGMA domain: s=1, two disjoint 2-cycles, every edge a=2^(1/4)")
a = 2 ** 0.25
A = np.zeros((4, 4))
A[0, 1] = A[1, 0] = A[2, 3] = A[3, 2] = a
S = A * A
M = 1.0 * np.eye(4) - S
sign, logabs = np.linalg.slogdet(M)
print(f"det(sI - A*A) = {np.linalg.det(M):.6f}  slogdet sign={sign:+.0f} log|det|={logabs:.6f}  h_1(A) = -log|det| + d log s = {-logabs:.6f}")
print(f"spectral radius of A*A = {max(abs(np.linalg.eigvals(S))):.4f}  (> s = 1: outside the domain)")
Minv = np.linalg.inv(M)
print(f"min entry of (sI - A*A)^-1 = {Minv.min():.4f}  (an M-matrix has a nonnegative inverse -> linear code's inverse test rejects this point)")

print()
print("=== (3) Z-gradient vs log-gate gradient (exact head, final scale, L=16 in d=64, tau_g=1)")
L = 16
r, c = rows_cols(L)
for g in (0.5, 0.9, 0.99, 0.999):
    Z = torch.full((L,), math.log(g / (1 - g)), dtype=torch.float32, requires_grad=True)
    lg = F.logsigmoid(Z)
    lg.retain_grad()
    logG = torch.full((d, d), NEG_INF, dtype=torch.float32).index_put((r, c), lg)
    lf, _, _, _, _ = losses(logG, mm_exact)
    lf.backward()
    print(f"g={g:5.3f}  |dL/dlog g|={lg.grad.abs().mean().item():.3e}  |dL/dZ|={Z.grad.abs().mean().item():.3e}  ratio={Z.grad.abs().mean().item()/lg.grad.abs().mean().item():.4f}  (1-g)/tau_g={(1-g):.4f}")
