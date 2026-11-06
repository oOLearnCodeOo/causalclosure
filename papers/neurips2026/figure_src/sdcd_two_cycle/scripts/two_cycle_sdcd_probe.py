#!/usr/bin/env python3
"""Two-cycle controlled probe with an added SDCD spectral-radius penalty.

Extends experiments/probes/two_cycle_joint_smnc_probe.py (copied verbatim next to
this file as two_cycle_probe_orig_copy.py, sha256 cd0c0400...) WITHOUT changing the
original methods: logdet_only / raw / smnc call the copy's own objective pieces
(dagma_logdet, closure_loss, make_cfg, make_model, threshold_metrics).

Added methods
-------------
sdcd            fidelity + log-det h_s(A) + mu * h_SDCD(A)
sdcd_nologdet   fidelity + mu * h_SDCD(A)
sdcd_exact      fidelity + log-det + mu * h_exact(A)   (diagnostic ablation)

h_SDCD reproduces azizilab/sdcd @909feb3 sdcd/models/modules.py:
  PowerIterationGradient.__init__/init_eigenvect: u=v=normalize(ones(d)), then n_iter
      power iterations on (A + 1e-6) [no grad];
  compute_gradient (called every optimizer step): n_iter more iterations on
      (A + 1e-6) continuing from the stored (warm-started) u, v;
      grad = u v^T / (u.v + 1e-6);
  dag_reg_power_grad: h = sum(grad.detach() * A)  -> dh/dA = grad.
  one_iteration: u <- normalize(A^T u); v <- normalize(A v).
  Default power_iteration_n_steps = 15 (sdcd/models/_sdcd.py _DEFAULT_MODEL_KWARGS).
h_exact uses the exact left/right Perron vectors of (A + 1e-6) from a dense
eigendecomposition instead of the warm-started power iteration (same eps, same
u v^T/(u.v+1e-6) formula), to separate power-iteration effects from the
spectral-radius objective itself.

Here A = G (W_f = 1 on the support, zeros elsewhere), as in the original probe.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("orig_probe", HERE / "two_cycle_probe_orig_copy.py")
orig = importlib.util.module_from_spec(_spec)
sys.modules["orig_probe"] = orig
_spec.loader.exec_module(orig)

ALL_METHODS = ("logdet_only", "raw", "smnc", "sdcd", "sdcd_nologdet", "sdcd_exact")
SDCD_EPS = 1e-6        # denominator eps in u v^T/(u.v + eps) (SDCD literal)
SHIFT_EPS = [1e-6]     # additive shift A + eps in power iteration (SDCD literal); ablation via --sdcd-shift-eps


def build_problem(d, lengths, rho_short, rho_long, q, device="cpu"):
    """Same as orig.build_problem but path-gate value may differ per cycle."""
    sources, targets, values, offset = [], [], [], 0
    for length, rho in zip(lengths, (rho_short, rho_long)):
        sources.extend(range(offset, offset + length))
        targets.extend(list(range(offset + 1, offset + length)) + [offset])
        values.extend([rho] * (length - 1) + [q])
        offset += length
    ei = torch.tensor(sources, dtype=torch.long, device=device)
    ej = torch.tensor(targets, dtype=torch.long, device=device)
    target = torch.tensor(values, dtype=torch.float64, device=device)
    mask = torch.zeros((d, d), dtype=torch.float64, device=device)
    mask[ei, ej] = 1
    return orig.Problem(d, tuple(lengths), ei, ej, target, mask)


def normalize(v):
    return v / torch.linalg.vector_norm(v)


class SDCDPowerIteration:
    """Faithful port of sdcd.models.modules.PowerIterationGradient (float64 here)."""

    def __init__(self, init_adj, d, n_iter):
        self.d, self.n_iter = d, n_iter
        self.u, self.v = torch.ones(size=(2, d), dtype=init_adj.dtype)
        self.u = normalize(self.u)
        self.v = normalize(self.v)
        self.iterate(init_adj, n_iter)

    def iterate(self, adj, n):
        with torch.no_grad():
            A = adj + SHIFT_EPS[0]
            for _ in range(n):
                self.u = normalize(A.T @ self.u)
                self.v = normalize(A @ self.v)

    def compute_gradient(self, adj):
        self.iterate(adj, self.n_iter)
        return self.u[:, None] @ self.v[None] / (self.u.dot(self.v) + SDCD_EPS)


def exact_perron_grad(adj):
    """Exact left/right Perron vectors of adj + eps, same gradient formula."""
    A = adj.detach().cpu().numpy() + SHIFT_EPS[0]
    w, vl, vr = scipy.linalg.eig(A, left=True, right=True)
    k = int(np.argmax(w.real))
    u = np.abs(vl[:, k].real); v = np.abs(vr[:, k].real)
    u /= np.linalg.norm(u); v /= np.linalg.norm(v)
    g = np.outer(u, v) / (u @ v + SDCD_EPS)
    return torch.from_numpy(g).to(adj.dtype), float(w.real[k])


def cycle_gm(gates, sl):
    return float(torch.exp(torch.log(gates[sl].detach()).mean()))


def run_variant(module, cfg, p, method, mu, n_iter):
    model = orig.make_model(module, p)
    head_cfg = orig.make_cfg(module, cfg, method if method in ("raw", "smnc") else "smnc")
    z = p.initial_logits(cfg.tau_g)
    optimizer = torch.optim.SGD([z], lr=cfg.lr)
    meta = {"method": method, "d": p.d, "short_length": p.lengths[0], "long_length": p.lengths[1],
            "rho_short": float(p.target[p.slices[0]][0]), "rho_long": float(p.target[p.slices[1]][0]),
            "mu_cycle": 0.0 if method == "logdet_only" else mu,
            "power_iteration_n_steps": n_iter if method in ("sdcd", "sdcd_nologdet") else None}
    first = {k: None for k in ("short_broken", "long_broken", "dag_success", "selective_success")}
    stable = dict(first)
    trace, edge_hist = [], []
    sdcd = None
    if method in ("sdcd", "sdcd_nologdet"):
        with torch.no_grad():
            sdcd = SDCDPowerIteration(p.matrices(z, cfg.tau_g)[1], p.d, n_iter)
    sl_s, sl_l = p.slices
    qs, ql = sl_s.stop - 1, sl_l.stop - 1
    # switch diagnostics (SDCD only), computed EVERY step from the gradient actually applied
    sw = {"switch_step": None, "long_q_at_switch": None, "short_q_at_switch": None,
          "min_long_q_before_switch": None, "first_short_dominant_gm_step": None,
          "n_steps_short_mass_gt_long": 0, "n_mass_flips": 0}
    prev_short_dom = None
    start = time.perf_counter()
    for step in range(cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        Z, G = p.matrices(z, cfg.tau_g)
        gates = G[p.edge_i, p.edge_j]
        fid = 0.5 * cfg.fidelity_weight * (gates - p.target).square().sum()
        barrier = z.sum() * 0 if method == "sdcd_nologdet" else orig.dagma_logdet(G, gates, p, cfg.s)
        extra = {}
        if method == "logdet_only":
            cyc = z.sum() * 0
        elif method in ("raw", "smnc"):
            cyc = orig.closure_loss(model, Z, head_cfg)
        else:
            if method == "sdcd_exact":
                grad_mat, lam = exact_perron_grad(G)
            else:
                grad_mat = sdcd.compute_gradient(G.detach())
                lam = None
            cyc = (grad_mat.detach() * G).sum()
            ge = grad_mat[p.edge_i, p.edge_j]
            ga = (ge * gates).detach()  # Euler share: sum_e a_e dh/da_e (= rho_c for an isolated cycle)
            m_s, m_l = float(ga[sl_s].sum()), float(ga[sl_l].sum())
            raw_s, raw_l = float(ge[sl_s].sum()), float(ge[sl_l].sum())
            gm_s, gm_l = cycle_gm(gates, sl_s), cycle_gm(gates, sl_l)
            short_dom = m_s > m_l
            if short_dom:
                sw["n_steps_short_mass_gt_long"] += 1
                if sw["switch_step"] is None:
                    sw.update(switch_step=step, long_q_at_switch=float(gates[ql]),
                              short_q_at_switch=float(gates[qs]))
            if prev_short_dom is not None and short_dom != prev_short_dom:
                sw["n_mass_flips"] += 1
            prev_short_dom = short_dom
            if sw["switch_step"] is None:
                lq = float(gates[ql])
                sw["min_long_q_before_switch"] = lq if sw["min_long_q_before_switch"] is None else min(lq, sw["min_long_q_before_switch"])
            if gm_s > gm_l and sw["first_short_dominant_gm_step"] is None:
                sw["first_short_dominant_gm_step"] = step
            extra = {"h_penalty": float(cyc.detach()), "gm_short": gm_s, "gm_long": gm_l,
                     "rho_exact_noeps": max(gm_s, gm_l), "share_short": m_s, "share_long": m_l,
                     "dA_sum_short": raw_s, "dA_sum_long": raw_l,
                     "dA_short_q": float(ge[qs]), "dA_long_q": float(ge[ql]),
                     "short_mass_dominant": short_dom}
            if step % cfg.record_every == 0 or step == cfg.steps:
                eg, lam_e = exact_perron_grad(G) if lam is None else (grad_mat, lam)
                ege = eg[p.edge_i, p.edge_j]
                ega = (ege * gates).detach()
                extra.update(exact_lambda_eps=lam_e,
                             exact_share_short=float(ega[sl_s].sum()),
                             exact_share_long=float(ega[sl_l].sum()),
                             exact_dA_short_q=float(ege[qs]), exact_dA_long_q=float(ege[ql]))
        mu_eff = 0.0 if method == "logdet_only" else mu
        total = fid + barrier + mu_eff * cyc
        if not bool(torch.isfinite(total).item()) or not bool(torch.isfinite(gates).all().item()):
            raise FloatingPointError(f"Nonfinite state: {meta}, step={step}.")
        metrics = orig.threshold_metrics(gates, p, cfg.threshold)
        for key in first:
            if metrics[key]:
                if first[key] is None:
                    first[key] = step
                if stable[key] is None:
                    stable[key] = step
            else:
                stable[key] = None
        if step % cfg.record_every == 0 or step == cfg.steps:
            trace.append({**meta, "step": step, "objective": float(total.detach()),
                          "fidelity_loss": float(fid.detach()), "logdet_loss": float(barrier.detach()),
                          "cycle_loss": float(cyc.detach()), **metrics, **extra})
        if step == cfg.steps:
            break
        total.backward()
        if z.grad is None or not bool(torch.isfinite(z.grad).all().item()):
            raise FloatingPointError(f"Nonfinite gradient: {meta}, step={step}.")
        optimizer.step()
    final = {k: v for k, v in trace[-1].items()}
    checked = orig.is_dag_after_threshold(gates, p, cfg.threshold)
    if checked != final["dag_success"]:
        raise AssertionError("Known-cycle count disagrees with full graph DAG check.")
    final.update(steps_completed=cfg.steps, wall_seconds=time.perf_counter() - start, dag_check=checked,
                 **{f"first_{k}_step": v for k, v in first.items()},
                 **{f"stable_{k}_from_step": v for k, v in stable.items()})
    if method.startswith("sdcd"):
        final.update(sw)
    return final, trace, gates.detach().cpu().tolist()


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver-file", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--methods", default="sdcd")
    ap.add_argument("--mu-list", default="80", help="comma-separated weights; each method is run at every weight")
    ap.add_argument("--long-lengths", default="24,32,40,48")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--short-length", type=int, default=8)
    ap.add_argument("--rho", type=float, default=0.8, help="long-cycle path gate (and short unless --rho-short)")
    ap.add_argument("--rho-short", type=float, default=None)
    ap.add_argument("--q", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--record-every", type=int, default=5)
    ap.add_argument("--power-iteration-n-steps", type=int, default=15)
    ap.add_argument("--num-threads", type=int, default=2)
    ap.add_argument("--sdcd-shift-eps", type=float, default=1e-6, help="ablation only; SDCD uses 1e-6")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.num_threads)
    SHIFT_EPS[0] = a.sdcd_shift_eps
    rho_s = a.rho if a.rho_short is None else a.rho_short
    cfg = orig.Settings(d=a.d, short_length=a.short_length, rho=a.rho, q=a.q, mu_cycle=0.0,
                        steps=a.steps, record_every=a.record_every)
    lengths = [int(x) for x in a.long_lengths.split(",")]
    methods = [m.strip() for m in a.methods.split(",")]
    assert all(m in ALL_METHODS for m in methods), methods
    mus = [float(x) for x in a.mu_list.split(",")]
    module = orig.load_solver(a.solver_file)
    out = a.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    src = lambda pth: {"path": str(pth.resolve()), "sha256": hashlib.sha256(pth.read_bytes()).hexdigest()}
    (out / "config.json").write_text(json.dumps({**asdict(cfg), "argv": sys.argv, "methods": methods,
        "mu_list": mus, "long_lengths": lengths, "rho_short": rho_s, "rho_long": a.rho,
        "power_iteration_n_steps": a.power_iteration_n_steps, "sdcd_eps": SDCD_EPS, "sdcd_shift_eps": a.sdcd_shift_eps,
        "solver": src(a.solver_file), "runner": src(Path(__file__)),
        "orig_runner_copy": src(HERE / "two_cycle_probe_orig_copy.py"),
        "torch_version": torch.__version__, "head_logit_clip": 0, "dtype": "float64"}, indent=2))
    summaries, traces, edges = [], [], []
    for mu in mus:
        for L in lengths:
            p = build_problem(a.d, (a.short_length, L), rho_s, a.rho, a.q)
            for m in methods:
                final, trace, gv = run_variant(module, cfg, p, m, mu, a.power_iteration_n_steps)
                summaries.append(final); traces.extend(trace)
                for name, sl in zip(("short", "long"), p.slices):
                    for i in range(sl.start, sl.stop):
                        edges.append({"method": m, "mu_cycle": mu, "long_length": L, "cycle": name,
                                      "source": int(p.edge_i[i]), "target": int(p.edge_j[i]),
                                      "role": "q" if i == sl.stop - 1 else "path",
                                      "initial_gate": float(p.target[i]), "final_gate": gv[i],
                                      "removed": gv[i] < cfg.threshold})
                write_csv(out / "optimization_summary.csv", summaries)
                write_csv(out / "trajectories.csv", traces)
                write_csv(out / "final_edges.csv", edges)
                print(f"mu={mu:g} L=({a.short_length},{L}) {m:13s} first(short,long)=({final['first_short_broken_step']},"
                      f"{final['first_long_broken_step']}) q=({final['short_q_gate']:.3g},{final['long_q_gate']:.3g}) "
                      f"extra={final['extra_path_edges_removed']} switch={final.get('switch_step')} "
                      f"t={final['wall_seconds']:.1f}s", flush=True)
    (out / "COMPLETED.json").write_text(json.dumps({"runs": len(summaries)}) + "\n")


if __name__ == "__main__":
    main()
