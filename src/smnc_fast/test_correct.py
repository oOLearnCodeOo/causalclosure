"""Correctness: optimized head vs the verbatim baseline. Usage: python test_correct.py [cpu|cuda] [d ...]"""
import sys
import torch
import torch.nn.functional as F
from smnc_fast import (baseline_cycle_loss, fast_cycle_loss, NEG_INF)

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
ds = [int(x) for x in sys.argv[2:]] or [7, 33, 100]
torch.set_num_threads(2)


def build(d, dtype, mask_frac, seed, fully_masked_row=False):
    g = torch.Generator().manual_seed(seed)
    Z = (torch.randn(d, d, generator=g, dtype=torch.float64) * 2.0 - 3.0)
    m = (torch.rand(d, d, generator=g) < mask_frac)  # masked (disallowed) entries
    if fully_masked_row and d > 3:
        m[2, :] = True
        m[:, 3] = True
    Z = Z.to(device=dev, dtype=dtype).requires_grad_(True)
    eye = torch.eye(d, dtype=torch.bool, device=dev)
    mm = m.to(dev)

    def logG(Zv):
        out = F.logsigmoid(Zv).masked_fill(eye, NEG_INF)
        return torch.where(mm, torch.full_like(out, NEG_INF), out)
    return Z, logG


def run(fn, Z, logG, **kw):
    if Z.grad is not None:
        Z.grad = None
    loss = fn(logG(Z), **kw)
    loss.backward()
    return loss.detach().double(), Z.grad.detach().double().clone()


worst = 0.0
for d in ds:
    for mask_frac, frm in [(0.0, False), (0.6, False), (0.85, True)]:
        Z64, lg64 = build(d, torch.float64, mask_frac, seed=d, fully_masked_row=frm)
        ref_l, ref_g = run(baseline_cycle_loss, Z64, lg64)
        for dt in (torch.float64, torch.float32):
            Zb, lgb = build(d, dt, mask_frac, seed=d, fully_masked_row=frm)
            bl, bg = run(baseline_cycle_loss, Zb, lgb)
            for name, kw in [("fast", {}), ("fast_fullfinal", dict(diag_only_final=False)),
                             ("fast_ckpt", dict(save_uu=False))]:
                Zf, lgf = build(d, dt, mask_frac, seed=d, fully_masked_row=frm)
                fl, fg = run(fast_cycle_loss, Zf, lgf, **kw)
                scale = max(ref_g.abs().max().item(), 1e-30)
                e_f = (fg - ref_g).abs().max().item() / scale
                e_b = (bg - ref_g).abs().max().item() / scale
                l_f = abs(fl.item() - ref_l.item()) / max(abs(ref_l.item()), 1e-30)
                l_b = abs(bl.item() - ref_l.item()) / max(abs(ref_l.item()), 1e-30)
                print(f"d={d:4d} mask={mask_frac:.2f} {str(dt)[6:]:8s} {name:15s} loss_relerr fast={l_f:.2e} base={l_b:.2e} | grad_relerr_max fast={e_f:.2e} base={e_b:.2e}")
                if dt == torch.float64:
                    worst = max(worst, e_f, l_f)
print("worst float64 fast-vs-baseline relative error:", f"{worst:.2e}")
