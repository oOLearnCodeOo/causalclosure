"""Optimized SMNC final-scale cycle head (standalone, does not import or modify the code repo).

Baseline functions are a verbatim copy of the repo logic at causalclosure commit 2d89c15
(src/differentiable_order_wg_newv2_debug.py: _soft_maxplus_matmul_stable_gemm, _soft_union,
_smnc_scale_scores_from_logG, normalization, _readout_from_scale_scores for cycle_head=smnc_final,
_cycle_loss_from_logit). Constants: smnc_tau=0.1, smnc_gamma=1.0, smnc_logit_clip=50.

Optimizations (all keep the objective; results agree up to floating point rounding):
  1. Custom autograd for one dyadic round (product + union). Saves U and UU only, instead of
     the ~15 d x d temporaries autograd keeps per product.
  2. Final round only needs diag(U^(K)) for the final-scale cycle head: O(d^2) instead of a GEMM.
  3. No stacking / normalizing of all K+1 scale matrices (only the final scale is read).
  4. Optional TF32 GEMM and CUDA graph capture (benchmark script).
"""
import math
import torch
import torch.nn.functional as F

NEG_INF = -1e30
INVALID = NEG_INF / 2.0


# ---------------------------------------------------------------- baseline (verbatim logic)
def soft_union(a, b, tau):
    tau_ = float(max(tau, 1e-6))
    return tau_ * torch.logaddexp(a / tau_, b / tau_)


def mp_stable_gemm(X, Y, tau):
    tau_ = float(max(tau, 1e-6))
    invalid = float(NEG_INF) / 2.0
    valid_X = X > invalid
    valid_Y = Y > invalid
    Xv = torch.where(valid_X, X, torch.full_like(X, -torch.inf))
    Yv = torch.where(valid_Y, Y, torch.full_like(Y, -torch.inf))
    row_shift = Xv.max(dim=1).values
    col_shift = Yv.max(dim=0).values
    row_ok = torch.isfinite(row_shift)
    col_ok = torch.isfinite(col_shift)
    row_shift_safe = torch.where(row_ok, row_shift, torch.zeros_like(row_shift))
    col_shift_safe = torch.where(col_ok, col_shift, torch.zeros_like(col_shift))
    X_exp_arg = (X - row_shift_safe[:, None]) / tau_
    Y_exp_arg = (Y - col_shift_safe[None, :]) / tau_
    Xs = torch.where(valid_X & row_ok[:, None], torch.exp(X_exp_arg), torch.zeros_like(X))
    Ys = torch.where(valid_Y & col_ok[None, :], torch.exp(Y_exp_arg), torch.zeros_like(Y))
    prod = Xs @ Ys
    tiny = torch.finfo(prod.dtype).tiny
    out = row_shift_safe[:, None] + col_shift_safe[None, :] + tau_ * torch.log(prod.clamp_min(tiny))
    out = torch.where((prod > 0) & row_ok[:, None] & col_ok[None, :], out, torch.full_like(out, NEG_INF))
    return out


def num_rounds(d):
    return 0 if d <= 1 else int(math.ceil(math.log2(d)))


def baseline_cycle_loss(logG, tau=0.1, gamma=1.0, clip=50.0, rounds=None):
    d = logG.shape[0]
    rounds = num_rounds(d) if rounds is None else rounds
    U = logG
    scores = [U]
    for _ in range(rounds):
        UU = mp_stable_gemm(U, U, tau)
        U = soft_union(U, UU, tau)
        scores.append(U)
    raw = torch.stack(scores, dim=0)
    normed = []
    for t, U_t in enumerate(raw):
        normed.append(U_t / float(2.0 ** (gamma * t)))
    normed = torch.stack(normed, dim=0)
    S = normed[-1]  # cycle_head=smnc_final: readout of the final scale only
    if clip > 0:
        S = S.clamp(min=-clip, max=clip)
    return F.softplus(torch.diagonal(S, 0)).mean()


# ---------------------------------------------------------------- optimized
class SMNCRound(torch.autograd.Function):
    """U -> soft_union(U, U (x)_tau U) with a recompute-friendly backward."""

    @staticmethod
    def forward(ctx, U, tau, save_uu):
        tau_ = float(max(tau, 1e-6))
        Ut = U / tau_
        r = U.amax(dim=1)
        c = U.amax(dim=0)
        rt = torch.where(r > INVALID, r, torch.zeros_like(r)) / tau_
        ct = torch.where(c > INVALID, c, torch.zeros_like(c)) / tau_
        Xs = torch.exp(Ut - rt[:, None])  # invalid entries underflow to exactly 0
        Ys = torch.exp(Ut - ct[None, :])
        P = Xs @ Ys
        del Xs, Ys
        pos = P > 0
        UU = torch.where(
            pos,
            (rt[:, None] + ct[None, :] + torch.log(P.clamp_min(torch.finfo(P.dtype).tiny))) * tau_,
            torch.full_like(P, NEG_INF),
        )
        del P
        Un = tau_ * torch.logaddexp(Ut, UU / tau_)
        ctx.tau = tau_
        ctx.save_uu = bool(save_uu)
        ctx.save_for_backward(U, UU if save_uu else None)
        return Un

    @staticmethod
    def backward(ctx, G):
        tau_ = ctx.tau
        U, UU = ctx.saved_tensors
        Ut = U / tau_
        r = U.amax(dim=1)
        c = U.amax(dim=0)
        rt = torch.where(r > INVALID, r, torch.zeros_like(r)) / tau_
        ct = torch.where(c > INVALID, c, torch.zeros_like(c)) / tau_
        Xs = torch.exp(Ut - rt[:, None])
        Ys = torch.exp(Ut - ct[None, :])
        if UU is None:  # checkpoint mode: recompute the product
            P = Xs @ Ys
            pos = P > 0
            UU = torch.where(
                pos,
                (rt[:, None] + ct[None, :] + torch.log(P.clamp_min(torch.finfo(P.dtype).tiny))) * tau_,
                torch.full_like(P, NEG_INF),
            )
            del P
        UUt = UU / tau_
        Unt = torch.logaddexp(Ut, UUt)
        gU = G * torch.exp(Ut - Unt)
        gUU = G * torch.exp(UUt - Unt)
        z = UUt - rt[:, None] - ct[None, :]  # log P where the product is positive
        log_tiny = math.log(torch.finfo(U.dtype).tiny)
        Pinv = torch.where(z > log_tiny, torch.exp(-z), torch.zeros_like(z))
        W = gUU * Pinv
        del gUU, Pinv, z, UUt, Unt
        gU = gU + Xs * (W @ Ys.t()) + Ys * (Xs.t() @ W)
        return gU, None, None


def final_diag(U, tau):
    """diag of soft_union(U, U (x) U) without forming the product."""
    tau_ = float(max(tau, 1e-6))
    s = (U + U.t()) / tau_
    lse = tau_ * torch.logsumexp(s, dim=1)
    dU = torch.diagonal(U, 0)
    return tau_ * torch.logaddexp(dU / tau_, lse / tau_)


def fast_cycle_loss(logG, tau=0.1, gamma=1.0, clip=50.0, rounds=None, diag_only_final=True, save_uu=True):
    d = logG.shape[0]
    rounds = num_rounds(d) if rounds is None else rounds
    U = logG
    n_full = rounds - 1 if (diag_only_final and rounds >= 1) else rounds
    for _ in range(n_full):
        U = SMNCRound.apply(U, tau, save_uu)
    if diag_only_final and rounds >= 1:
        dg = final_diag(U, tau)
    else:
        dg = torch.diagonal(U, 0)
    S = dg / float(2.0 ** (gamma * rounds))
    if clip > 0:
        S = S.clamp(min=-clip, max=clip)
    return F.softplus(S).mean()


# ---------------------------------------------------------------- inputs
def make_logG(d, dtype, device, seed=0, z_mean=-3.0, z_std=2.0, tau_g=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    Z = (torch.randn(d, d, generator=g, dtype=torch.float64) * z_std + z_mean).to(device=device, dtype=dtype)
    Z.requires_grad_(True)
    eye = torch.eye(d, dtype=torch.bool, device=device)
    return Z, (lambda Zv: F.logsigmoid(Zv / tau_g).masked_fill(eye, NEG_INF))
