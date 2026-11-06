#!/usr/bin/env python3
"""Adversarial (pro-SDCD) runner for the paper's two-cycle probe.

Re-uses, read-only, the two-cycle-dynamics agent's verified SDCD port
(SDCDPowerIteration == azizilab/sdcd PowerIterationGradient, diff 0.0) and the
verbatim copy of the repo runner (sha256 cd0c0400..., same as archive) for
log-det / raw / SMNC pieces.  Adds what that runner lacked:
  * weight schedules: const, SDCD-style linear ramp gamma_t = mu*t/T_ramp
    (SDCD _sdcd.py: gammas = linspace(0, gamma_increment*n_epochs, n_epochs)),
    optional SDCD freeze_gamma_at_dag (check every 20 steps, DAG at B>0.01,
    unfreeze if not DAG), optional hold after ramp;
  * optimizer: sgd (paper protocol, lr 0.2) or adam (SDCD's optimizer);
  * the same schedule/optimizer can be applied to raw / smnc for fairness.
Problem: d=64, L_s=8, L_l in {24,32,40,48}, path 0.8, closing 0.2, fid 5, s=1,
float64, threshold 0.1 -- identical to the paper's two-cycle probe.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import torch

# The SDCD port and the verbatim probe copy sit next to this file.
TC = Path(__file__).resolve().parent
sys.path.insert(0, str(TC))
import two_cycle_sdcd_probe as port  # noqa: E402
orig = port.orig
# Override with the CAUSALCLOSURE_SOLVER environment variable.
SOLVER = Path(os.environ.get(
    "CAUSALCLOSURE_SOLVER",
    "/home/local/ASURITE/hyan46/workspace/research/causalclosure/src/differentiable_order_wg_newv2_debug.py"))


def mu_at(step, a, frozen_mu):
    if frozen_mu is not None:
        return frozen_mu
    if a.schedule == "const":
        return a.mu
    T = a.ramp_steps if a.ramp_steps > 0 else a.steps
    return a.mu * min(step, T) / T


def run(module, cfg, p, method, a):
    model = orig.make_model(module, p)
    head_cfg = orig.make_cfg(module, cfg, method if method in ("raw", "smnc") else "smnc")
    z = p.initial_logits(cfg.tau_g)
    opt = torch.optim.SGD([z], lr=a.lr) if a.optimizer == "sgd" else torch.optim.Adam([z], lr=a.lr)
    sdcd = None
    if method.startswith("sdcd"):
        with torch.no_grad():
            sdcd = port.SDCDPowerIteration(p.matrices(z, cfg.tau_g)[1], p.d, a.n_iter)
    first = {k: None for k in ("short_broken", "long_broken", "dag_success")}
    stable_dag = None
    frozen_mu, freeze_step, n_unfreeze = None, None, 0
    trace = []
    t0 = time.perf_counter()
    for step in range(a.steps + 1):
        opt.zero_grad(set_to_none=True)
        Z, G = p.matrices(z, cfg.tau_g)
        gates = G[p.edge_i, p.edge_j]
        fid = 0.5 * cfg.fidelity_weight * (gates - p.target).square().sum()
        barrier = z.sum() * 0 if method == "sdcd_nologdet" else orig.dagma_logdet(G, gates, p, cfg.s)
        if method in ("raw", "smnc"):
            cyc = orig.closure_loss(model, Z, head_cfg)
        else:
            gm = sdcd.compute_gradient(G.detach())
            cyc = (gm.detach() * G).sum()
        mu = mu_at(step, a, frozen_mu)
        total = fid + barrier + mu * cyc
        m = orig.threshold_metrics(gates, p, cfg.threshold)
        for k in first:
            if m[k] and first[k] is None:
                first[k] = step
        if m["dag_success"]:
            stable_dag = step if stable_dag is None else stable_dag
        else:
            stable_dag = None
        # SDCD freeze_gamma_at_dag: every 20 epochs, epoch>1, DAG at B_pred > 0.01
        if a.freeze and step > 1 and step % 20 == 0:
            m01 = orig.threshold_metrics(gates, p, 0.01)
            if frozen_mu is None and m01["dag_success"]:
                frozen_mu, freeze_step = mu, step
            elif frozen_mu is not None and not m01["dag_success"]:
                frozen_mu = None; n_unfreeze += 1
        if step % a.record_every == 0 or step == a.steps:
            trace.append({"method": method, "long_length": p.lengths[1], "step": step, "mu_t": mu,
                          "short_q_gate": m["short_q_gate"], "long_q_gate": m["long_q_gate"],
                          "short_min_gate": m["short_min_gate"], "long_min_gate": m["long_min_gate"],
                          "extra_path_edges_removed": m["extra_path_edges_removed"]})
        if step == a.steps:
            break
        total.backward()
        opt.step()
    sl_s, sl_l = p.slices
    g = gates.detach()
    ret = lambda sl: float((g[sl][:-1] / p.target[sl][:-1]).mean())
    return {"method": method, "schedule": a.schedule, "mu_max": a.mu, "ramp_steps": a.ramp_steps or a.steps,
            "freeze": a.freeze, "optimizer": a.optimizer, "lr": a.lr, "steps": a.steps, "n_iter": a.n_iter,
            "long_length": p.lengths[1],
            "first_short_broken": first["short_broken"], "first_long_broken": first["long_broken"],
            "first_dag": first["dag_success"], "stable_dag_from": stable_dag,
            "final_short_q": float(g[sl_s.stop - 1]), "final_long_q": float(g[sl_l.stop - 1]),
            "short_path_retention": ret(sl_s), "long_path_retention": ret(sl_l),
            "extra_path_edges_removed": m["extra_path_edges_removed"],
            "final_dag": m["dag_success"], "freeze_step": freeze_step, "frozen_mu": frozen_mu,
            "n_unfreeze": n_unfreeze, "wall_s": round(time.perf_counter() - t0, 1)}, trace


def wcsv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--methods", default="sdcd")
    ap.add_argument("--mu-list", default="30")
    ap.add_argument("--schedule", choices=["const", "linear"], default="const")
    ap.add_argument("--ramp-steps", type=int, default=0, help="0 = ramp over the whole budget (SDCD default)")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--long-lengths", default="24,32,40,48")
    ap.add_argument("--record-every", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(2)
    module = orig.load_solver(SOLVER)
    cfg = orig.Settings(d=64, short_length=8, rho=0.8, q=0.2, mu_cycle=0.0, steps=a.steps)
    out = a.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    (out / "config.json").write_text(json.dumps({**vars(a), "out_dir": str(out), "argv": sys.argv,
        "runner_sha256": sha(__file__), "port_sha256": sha(TC / "two_cycle_sdcd_probe.py"),
        "orig_copy_sha256": sha(TC / "two_cycle_probe_orig_copy.py"), "solver_sha256": sha(SOLVER),
        "sdcd_shift_eps": port.SHIFT_EPS[0], "sdcd_den_eps": port.SDCD_EPS}, indent=2, default=str))
    rows, traces = [], []
    for mu in [float(x) for x in a.mu_list.split(",")]:
        a.mu = mu
        for L in [int(x) for x in a.long_lengths.split(",")]:
            p = port.build_problem(64, (8, L), 0.8, 0.8, 0.2)
            for meth in a.methods.split(","):
                r, tr = run(module, cfg, p, meth, a)
                for t in tr:
                    t["mu_max"] = mu
                rows.append(r); traces.extend(tr)
                wcsv(out / "summary.csv", rows); wcsv(out / "trajectories.csv", traces)
                print({k: r[k] for k in ("method", "mu_max", "long_length", "first_short_broken", "first_long_broken",
                                         "final_short_q", "final_long_q", "extra_path_edges_removed", "freeze_step",
                                         "wall_s")}, flush=True)
    (out / "COMPLETED").write_text("ok\n")


if __name__ == "__main__":
    main()
