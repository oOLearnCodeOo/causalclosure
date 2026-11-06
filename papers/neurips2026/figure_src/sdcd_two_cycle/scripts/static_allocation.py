#!/usr/bin/env python3
"""Static (step-0) allocation of cycle-penalty gradient between two coexisting cycles.

For each penalty term P (unweighted, no fidelity, no barrier unless the term IS the
barrier) computes dP/dz_e per gate logit at the initial point z0 = logit(g0)
(tau_g = 1, W_f = 1 so A = G, non-support entries structurally zero), for:

  logdet       h_1(A) = -logdet(I - A o A)            (probe's dagma_logdet, s=1)
  notears      tr(exp(A o A)) - d
  sdcd_exact   rho(A), exact Perron gradient (analytic for node-disjoint cycles,
               cross-checked against scipy left/right eigenvectors)
  sdcd_piN     SDCD's PowerIterationGradient (real class, azizilab/sdcd @909feb3):
               u=v=1/sqrt(d), N iterations on A+1e-6, grad = u v^T/(u.v+1e-6),
               penalty (grad.detach()*A).sum().  N=30 is what the FIRST optimizer
               step sees (15 in __init__ + 15 in compute_gradient); every later
               step adds 15 (warm start).  N=15 is "one call from fresh init".
  raw / smnc   the paper's solver head through two_cycle_joint_smnc_probe's
               build_problem / make_model / make_cfg / closure_loss.

Read-only use of the causalclosure repo; outputs only under this script's folder.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
import torch

REPO = Path("/home/local/ASURITE/hyan46/workspace/research/causalclosure")
PROBE = REPO / "experiments/probes/two_cycle_joint_smnc_probe.py"
SOLVER = REPO / "src/differentiable_order_wg_newv2_debug.py"
SDCD_SRC = Path("/tmp/claude-757400943/-home-local-ASURITE-hyan46-Causal-closure/"
                "4055dbca-6ed3-4d4d-8535-f176659f7568/scratchpad/adversarial_sdcd/math/sdcd_src")
HERE = Path(__file__).resolve().parent

D, LS, RHO, Q = 64, 8, 0.8, 0.2
LONG_LENGTHS = (24, 32, 40, 48)
PI_STEPS = (15, 30, 45, 60, 150, 300, 1500, 15000)
CROSSCHECK_ARCHIVE = REPO / "results/two_cycle_ablation_L8_d64/mu60_steps500/initial_gradients.csv"


def load_probe():
    spec = importlib.util.spec_from_file_location("_tc_probe", PROBE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_tc_probe"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_sdcd_pig():
    sys.path.insert(0, str(SDCD_SRC))
    from sdcd.models.modules import PowerIterationGradient  # noqa: E402
    return PowerIterationGradient


probe = load_probe()
solver = probe.load_solver(SOLVER)
PowerIterationGradient = load_sdcd_pig()
CFG = probe.Settings(d=D, short_length=LS, rho=RHO, q=Q, mu_cycle=1.0)


def make_problem(Ll: int, rho_short: float, rho_long: float):
    """Same layout as probe.build_problem (path edges first, closing edge last per
    cycle) but allowing a different path-gate value in each cycle."""
    if rho_short == rho_long:
        return probe.build_problem(D, (LS, Ll), rho_short, Q)
    src, tgt, val, off = [], [], [], 0
    for L, r in ((LS, rho_short), (Ll, rho_long)):
        src.extend(range(off, off + L))
        tgt.extend(list(range(off + 1, off + L)) + [off])
        val.extend([r] * (L - 1) + [Q])
        off += L
    ei, ej = torch.tensor(src), torch.tensor(tgt)
    target = torch.tensor(val, dtype=torch.float64)
    mask = torch.zeros((D, D), dtype=torch.float64)
    mask[ei, ej] = 1
    return probe.Problem(D, (LS, Ll), ei, ej, target, mask)


def gm(vals) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(vals, float)))))


# ---------------------------------------------------------------- gradients
def grad_autograd(p, kind: str) -> np.ndarray:
    z = p.initial_logits(1.0)
    Z, G = p.matrices(z, 1.0)
    gates = G[p.edge_i, p.edge_j]
    if kind == "logdet":
        val = probe.dagma_logdet(G, gates, p, 1.0)
    elif kind == "notears":
        val = torch.trace(torch.linalg.matrix_exp(G * G)) - p.d
    elif kind in ("raw", "smnc"):
        model = probe.make_model(solver, p)
        val = probe.closure_loss(model, Z, probe.make_cfg(solver, CFG, kind))
    else:
        raise ValueError(kind)
    return torch.autograd.grad(val, z)[0].detach().numpy().copy()


def dg_dz(p) -> np.ndarray:
    g = p.target.numpy()
    return g * (1 - g)  # tau_g = 1


def grad_sdcd_exact(p) -> tuple[np.ndarray, dict]:
    """Analytic Perron gradient: rho = max_c GM_c; d rho / d g_e = rho/(L g_e) on the
    dominant cycle, 0 elsewhere.  Cross-checked with scipy eigenvectors."""
    g = p.target.numpy()
    gms = [gm(g[sl]) for sl in p.slices]
    k = int(np.argmax(gms))
    out = np.zeros_like(g)
    sl = p.slices[k]
    L = sl.stop - sl.start
    out[sl] = gms[k] / (L * g[sl])
    # scipy cross-check: pick the eigenvalue with largest real part (= Perron root)
    A = np.zeros((p.d, p.d))
    A[p.edge_i.numpy(), p.edge_j.numpy()] = g
    w, vl, vr = scipy.linalg.eig(A, left=True, right=True)
    idx = int(np.argmax(w.real))
    l, r = vl[:, idx], vr[:, idx]
    gradA = np.real(np.outer(l.conj(), r) / (l.conj() @ r))
    sc = gradA[p.edge_i.numpy(), p.edge_j.numpy()]
    check = {"rho_exact": float(gms[k]), "rho_scipy": float(w.real[idx]),
             "max_abs_dev_vs_scipy": float(np.max(np.abs(sc - out))),
             "gm_short": gms[0], "gm_long": gms[1]}
    return out * dg_dz(p), check


def grad_sdcd_pi(p, n_total: int, dtype=torch.float64) -> np.ndarray:
    """Real SDCD PowerIterationGradient. __init__ runs n_iter iterations; each
    compute_gradient runs n_iter more. Here n_iter=15 (SDCD default); n_total=15 means
    init with n_iter=0 then one 15-step call is NOT how SDCD works, so we emulate
    n_total by: construct with n_iter=15 (15 iters), then extra iterations so that
    the gradient is formed after exactly n_total iterations."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        g = p.target.to(dtype)
        A = torch.zeros((p.d, p.d), dtype=dtype)
        A[p.edge_i, p.edge_j] = g
        if n_total % 15 == 0:
            pig = PowerIterationGradient(A, p.d, n_iter=15)          # 15 iterations
            for _ in range(n_total // 15 - 2):                      # warm-start steps
                pig.compute_gradient(A)
            if n_total == 15:
                # gradient after only the 15 init iterations, using SDCD's formula
                grad = pig.u[:, None] @ pig.v[None] / (pig.u.dot(pig.v) + 1e-6)
            else:
                grad, _ = pig.compute_gradient(A)
        else:
            raise ValueError("n_total must be a multiple of 15")
        return (grad[p.edge_i, p.edge_j].double().numpy() * dg_dz(p)).copy()
    finally:
        torch.set_default_dtype(old)


def all_grads(p) -> tuple[dict[str, np.ndarray], dict]:
    out = {k: grad_autograd(p, k) for k in ("logdet", "notears", "raw", "smnc")}
    out["sdcd_exact"], chk = grad_sdcd_exact(p)
    for n in PI_STEPS:
        out[f"sdcd_pi{n}"] = grad_sdcd_pi(p, n)
    out["sdcd_pi30_f32"] = grad_sdcd_pi(p, 30, torch.float32)
    return out, chk


def shares(p, gz: np.ndarray) -> dict:
    s, l = p.slices
    a = np.abs(gz)
    tot = a.sum()
    qs, ql = a[s.stop - 1], a[l.stop - 1]
    ps, pl = a[s.start:s.stop - 1], a[l.start:l.stop - 1]
    return {
        "short_share_total": a[s].sum() / tot if tot > 0 else np.nan,
        "short_share_closing": qs / (qs + ql) if qs + ql > 0 else np.nan,
        "short_share_path": ps.sum() / (ps.sum() + pl.sum()) if ps.sum() + pl.sum() > 0 else np.nan,
        "short_share_mean_per_edge": a[s].mean() / (a[s].mean() + a[l].mean()) if tot > 0 else np.nan,
        "gz_short_closing": gz[s.stop - 1], "gz_long_closing": gz[l.stop - 1],
        "gz_short_path_mean": gz[s.start:s.stop - 1].mean(),
        "gz_long_path_mean": gz[l.start:l.stop - 1].mean(),
        "gz_short_path_max": gz[s.start:s.stop - 1].max(),
        "gz_long_path_max": gz[l.start:l.stop - 1].max(),
        "sum_abs_short": a[s].sum(), "sum_abs_long": a[l].sum(),
        "closing_over_pathmean_short": gz[s.stop - 1] / gz[s.start:s.stop - 1].mean()
            if gz[s.start:s.stop - 1].mean() != 0 else np.nan,
        "closing_over_pathmean_long": gz[l.stop - 1] / gz[l.start:l.stop - 1].mean()
            if gz[l.start:l.stop - 1].mean() != 0 else np.nan,
    }


def rho_long_for_ratio(Ll: int, ratio: float, gm_short: float) -> float:
    target = ratio * gm_short
    return float(math.exp((Ll * math.log(target) - math.log(Q)) / (Ll - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    args = ap.parse_args()
    torch.set_num_threads(2)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    gm_s = gm([RHO] * (LS - 1) + [Q])
    edge_rows, share_rows, checks = [], [], []

    def record(tag, Ll, rho_l, p, grads, chk):
        checks.append({"tag": tag, "long_length": Ll, "rho_long": rho_l, **chk})
        for m, gz in grads.items():
            share_rows.append({"experiment": tag, "long_length": Ll, "rho_short": RHO,
                               "rho_long": rho_l, "gm_short": chk["gm_short"],
                               "gm_long": chk["gm_long"],
                               "gm_ratio_long_over_short": chk["gm_long"] / chk["gm_short"],
                               "method": m, **shares(p, gz)})
            if tag == "paper" or m in ("logdet", "notears", "sdcd_exact", "sdcd_pi30", "raw", "smnc"):
                for name, sl in zip(("short", "long"), p.slices):
                    for k, idx in enumerate(range(sl.start, sl.stop)):
                        edge_rows.append({"experiment": tag, "long_length": Ll, "rho_long": rho_l,
                                          "method": m, "cycle": name, "pos_in_cycle": k,
                                          "source": int(p.edge_i[idx]), "target": int(p.edge_j[idx]),
                                          "role": "closing" if idx == sl.stop - 1 else "path",
                                          "g0": float(p.target[idx]), "grad_z": float(gz[idx])})

    # (1) paper two-cycle problems
    for Ll in LONG_LENGTHS:
        p = make_problem(Ll, RHO, RHO)
        grads, chk = all_grads(p)
        record("paper", Ll, RHO, p, grads, chk)
        print(f"paper Ll={Ll} done", flush=True)

    # (2) strength sweep on long path gates
    ratios = sorted(set(np.round(np.arange(0.70, 1.3001, 0.025), 3).tolist()
                        + [0.99, 0.995, 1.005, 1.01]) - {1.0})
    for Ll in LONG_LENGTHS:
        for r in ratios:
            rl = rho_long_for_ratio(Ll, r, gm_s)
            if not (Q < rl < 1):
                continue
            p = make_problem(Ll, RHO, rl)
            grads, chk = all_grads(p)
            record("sweep", Ll, rl, p, grads, chk)
        print(f"sweep Ll={Ll} done", flush=True)

    edges = pd.DataFrame(edge_rows)
    sh = pd.DataFrame(share_rows)
    ck = pd.DataFrame(checks)
    edges.to_csv(out / "per_edge_grad_z.csv", index=False)
    sh.to_csv(out / "shares.csv", index=False)
    ck.to_csv(out / "sdcd_exact_crosscheck.csv", index=False)

    # (3) cross-check closing-edge values with the archived probe diagnostics
    arch = pd.read_csv(CROSSCHECK_ARCHIVE)
    xr = []
    for _, row in arch.iterrows():
        if row["method"] == "logdet_only":
            continue
        m = row["method"]
        mine = edges[(edges.experiment == "paper") & (edges.long_length == row["long_length"])
                     & (edges.method == m) & (edges.cycle == row["cycle"]) & (edges.role == "closing")]
        mine_ld = edges[(edges.experiment == "paper") & (edges.long_length == row["long_length"])
                        & (edges.method == "logdet") & (edges.cycle == row["cycle"]) & (edges.role == "closing")]
        xr.append({"long_length": row["long_length"], "method": m, "cycle": row["cycle"],
                   "archived_grad_cycle_z_q": row["grad_cycle_z_q"], "recomputed": float(mine.grad_z.iloc[0]),
                   "archived_grad_logdet_z_q": row["grad_logdet_z_q"],
                   "recomputed_logdet": float(mine_ld.grad_z.iloc[0])})
    xr = pd.DataFrame(xr)
    xr["max_abs_diff"] = np.maximum((xr.archived_grad_cycle_z_q - xr.recomputed).abs(),
                                    (xr.archived_grad_logdet_z_q - xr.recomputed_logdet).abs())
    xr.to_csv(out / "archive_crosscheck.csv", index=False)

    # (4) weight grid: initial net z-gradient on closing edges for fidelity + logdet + mu*P
    #     (fidelity gradient is exactly 0 at z0 since g = g0). Also the no-logdet variant.
    mus = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 60, 80, 100, 300, 1000]
    wrows = []
    paper = edges[edges.experiment == "paper"]
    for Ll in LONG_LENGTHS:
        sub = paper[paper.long_length == Ll]
        ld = sub[sub.method == "logdet"].set_index(["cycle", "role", "pos_in_cycle"]).grad_z
        for m in ("notears", "sdcd_exact", "sdcd_pi30", "raw", "smnc"):
            P = sub[sub.method == m].set_index(["cycle", "role", "pos_in_cycle"]).grad_z
            for with_ld in (True, False):
                for mu in mus:
                    net = (ld if with_ld else 0 * ld) + mu * P
                    qs = float(net.xs(("short", "closing"), level=("cycle", "role")).iloc[0])
                    ql = float(net.xs(("long", "closing"), level=("cycle", "role")).iloc[0])
                    a = net.abs()
                    wrows.append({"long_length": Ll, "method": m, "with_logdet": with_ld, "mu": mu,
                                  "net_gz_short_closing": qs, "net_gz_long_closing": ql,
                                  "short_over_long_closing": qs / ql if ql != 0 else np.inf,
                                  "short_share_total": float(a.xs("short", level="cycle").sum() / a.sum())})
    pd.DataFrame(wrows).to_csv(out / "weight_grid_initial_net_grad.csv", index=False)

    meta = {"repo": str(REPO), "probe": str(PROBE), "solver": str(SOLVER),
            "probe_sha256": __import__("hashlib").sha256(PROBE.read_bytes()).hexdigest(),
            "solver_sha256": __import__("hashlib").sha256(SOLVER.read_bytes()).hexdigest(),
            "sdcd_src": str(SDCD_SRC), "torch": torch.__version__, "numpy": np.__version__,
            "d": D, "short_length": LS, "rho": RHO, "q": Q, "long_lengths": LONG_LENGTHS,
            "pi_steps": PI_STEPS, "sweep_ratios": ratios, "mus": mus, "tau_g": 1.0,
            "smnc_cfg": "probe.make_cfg(Settings(d=64,short_length=8,...), method)"}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
