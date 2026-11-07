"""Micro-benchmark of the SMNC final-scale cycle head (forward + backward of the head only).

Same protocol as the earlier scaling run (median of timed steps, cuda sync around each step,
peak memory minus the allocation present before the first step), different GPU.
Usage: python bench_a6000.py OUT.json [--dmax 8000] [--cpu-smoke]
"""
import json
import sys
import time
import statistics
import platform
import torch
import torch.nn.functional as F
from smnc_fast import baseline_cycle_loss, fast_cycle_loss, make_logG, NEG_INF

out_path = sys.argv[1]
cpu_smoke = "--cpu-smoke" in sys.argv
dmax = 8000
if "--dmax" in sys.argv:
    dmax = int(sys.argv[sys.argv.index("--dmax") + 1])
dev = "cpu" if cpu_smoke else "cuda"
D_LIST = [50, 100, 200, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000]
D_LIST = [d for d in D_LIST if d <= dmax]
if cpu_smoke:
    D_LIST = [50, 100]
    torch.set_num_threads(2)
GRAPH_DMAX = 1000
SLOW_STOP_S = 15.0

VARIANTS = {
    "base_fp32": dict(fn="base", tf32=False),
    "fast_fp32": dict(fn="fast", tf32=False),
    "fast_ckpt_fp32": dict(fn="fast_ckpt", tf32=False),
    "base_tf32": dict(fn="base", tf32=True),
    "fast_tf32": dict(fn="fast", tf32=True),
    "base_graph_fp32": dict(fn="base", tf32=False, graph=True),
    "fast_graph_fp32": dict(fn="fast", tf32=False, graph=True),
}


def get_fn(name):
    if name == "base":
        return lambda lg: baseline_cycle_loss(lg)
    if name == "fast":
        return lambda lg: fast_cycle_loss(lg)
    if name == "fast_ckpt":
        return lambda lg: fast_cycle_loss(lg, save_uu=False)
    raise ValueError(name)


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def step_plain(fn, Z, mk):
    Z.grad = None
    loss = fn(mk(Z))
    loss.backward()
    return loss


def bench_one(variant, d, n_timed):
    cfg = VARIANTS[variant]
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(cfg["tf32"])
    fn = get_fn(cfg["fn"])
    Z, mk = make_logG(d, torch.float32, dev, seed=0)
    use_graph = bool(cfg.get("graph", False))
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if dev == "cuda" else 0
    graph = None
    if use_graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step_plain(fn, Z, mk)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        Z.grad = None
        with torch.cuda.graph(graph):
            loss = fn(mk(Z))
            loss.backward()
    else:
        for _ in range(3):
            step_plain(fn, Z, mk)
    sync()
    times = []
    for _ in range(n_timed):
        sync()
        t0 = time.perf_counter()
        if use_graph:
            graph.replay()
        else:
            step_plain(fn, Z, mk)
        sync()
        times.append(time.perf_counter() - t0)
        if times[-1] > SLOW_STOP_S:
            break
    peak = (torch.cuda.max_memory_allocated() - base_mem) if dev == "cuda" else 0
    finite = bool(torch.isfinite(Z.grad).all().item())
    return dict(status="ok", step_ms_median=1000 * statistics.median(times), step_ms_min=1000 * min(times),
                n_timed=len(times), peak_minus_base_MiB=peak / 2 ** 20, grad_finite=finite)


results = {}
meta = dict(device=(torch.cuda.get_device_name(0) if dev == "cuda" else "cpu-smoke"), torch=torch.__version__,
            python=platform.python_version(), host=platform.node(),
            cuda_visible=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"), d_list=D_LIST)
print(json.dumps(meta), flush=True)
stopped = set()
for d in D_LIST:
    n_timed = 20 if d <= 1000 else (10 if d <= 3000 else 6)
    for v, cfg in VARIANTS.items():
        key = f"{v}"
        if key in stopped or (cfg.get("graph") and (d > GRAPH_DMAX or cpu_smoke)):
            continue
        try:
            r = bench_one(v, d, n_timed)
        except torch.cuda.OutOfMemoryError:
            r = dict(status="oom")
            stopped.add(key)
        except Exception as e:  # keep going, record the error
            r = dict(status="error", error=repr(e)[:300])
            stopped.add(key)
        if r.get("status") == "ok" and r["step_ms_median"] > 1000 * SLOW_STOP_S:
            stopped.add(key)
        results.setdefault(v, {})[str(d)] = r
        print(f"d={d:5d} {v:16s} {r}", flush=True)
        if dev == "cuda":
            torch.cuda.empty_cache()

# ---------------------------------------------------------------- accuracy (float64 baseline reference)
acc = {}
if not cpu_smoke:
    torch.backends.cuda.matmul.allow_tf32 = False
    for z_mean in (-3.0, -8.0):
        d = 400
        Zr, mk = make_logG(d, torch.float64, dev, seed=1, z_mean=z_mean)
        Zr.grad = None
        lr = baseline_cycle_loss(mk(Zr))
        lr.backward()
        ref_l, ref_g = lr.detach().double(), Zr.grad.detach().double().clone()
        row = {}
        for name, cfgv in [("base_fp32", ("base", False)), ("fast_fp32", ("fast", False)), ("fast_ckpt_fp32", ("fast_ckpt", False)),
                           ("base_tf32", ("base", True)), ("fast_tf32", ("fast", True))]:
            torch.backends.cuda.matmul.allow_tf32 = cfgv[1]
            Z32, mk32 = make_logG(d, torch.float32, dev, seed=1, z_mean=z_mean)
            Z32.grad = None
            l = get_fn(cfgv[0])(mk32(Z32))
            l.backward()
            g = Z32.grad.detach().double()
            scale = max(ref_g.abs().max().item(), 1e-30)
            row[name] = dict(loss_relerr=abs(l.item() - ref_l.item()) / max(abs(ref_l.item()), 1e-30),
                             grad_maxerr_over_maxgrad=(g - ref_g).abs().max().item() / scale,
                             grad_relnorm_err=(g - ref_g).norm().item() / max(ref_g.norm().item(), 1e-30),
                             grad_nonzero_frac_ref=(ref_g != 0).double().mean().item(),
                             grad_nonzero_frac=(g != 0).double().mean().item())
        acc[f"z_mean={z_mean}"] = row
        print("accuracy", z_mean, json.dumps(row), flush=True)

json.dump(dict(meta=meta, results=results, accuracy=acc), open(out_path, "w"), indent=1)
print("wrote", out_path)
