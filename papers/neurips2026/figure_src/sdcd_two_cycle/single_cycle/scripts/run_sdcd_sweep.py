#!/usr/bin/env python3
"""
SDCD spectral-radius-penalty sweep on the single-cycle controlled probe.

Reuses the exact problem construction (build_cycle_problem), optimizer loop
(optimize_variant), and DAGMA log-det barrier (dagma_logdet) from the copied
long_cycle_joint_smnc_probe_sdcd.py (itself a copy of
experiments/probes/long_cycle_joint_smnc_probe.py from the causalclosure repo,
with an added SDCD "penalty" variant path -- see PowerIterationGradient in
that file). Only the cycle-structure penalty term differs across variants:
SMNC/raw go through the imported WG solver's closure head; "sdcd" goes
through PowerIterationGradient, a faithful port of SDCD's
PowerIterationGradient (azizilab/sdcd @909feb3, sdcd/models/modules.py):
power_iteration_n_steps=15, warm-started u,v persisted across every real
optimizer step, eps=1e-6, fidelity+log-det+mu*rho(A) on top of log-det,
exactly mirroring how raw/SMNC are added on top of log-det in this probe.

Bypasses the full CLI (build_variants/main) and calls optimize_variant
directly per (L, mu_sdcd, steps) cell, which keeps the sweep (5 mu x 5 L x
2 step-counts = 50 runs) fast and avoids re-plumbing argparse for a penalty
type the original script was never designed to carry.

Writes:
  sdcd_sweep/optimization_summary_sdcd.csv   -- one row per (L, mu, steps)
  sdcd_sweep/trajectories_sdcd.csv           -- recorded trace rows
  sdcd_sweep/gradient_ratio.csv              -- initial closing-edge gradient
                                                 vs L, all three penalty types
  sdcd_sweep/run_config.json                 -- full config for reproducibility
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

SCRATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRATCH))
import long_cycle_joint_smnc_probe_sdcd as probe  # noqa: E402

REPO = Path("/home/local/ASURITE/hyan46/workspace/research/causalclosure")
SOLVER_FILE = REPO / "src" / "differentiable_order_wg_newv2_debug.py"

OUT_DIR = SCRATCH / "sdcd_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

D = 32
LENGTHS = [4, 8, 16, 24, 32]
RHO = 0.8
Q = 0.2
S_FIXED = 1.0
MU_GRID = [1.0, 3.0, 10.0, 30.0, 100.0]
STEP_COUNTS = [500, 5000]
BREAK_THRESHOLD = 0.1
SEED = 20260822
SDCD_N_ITER = 15
SDCD_EPS = 1e-6

device = torch.device("cpu")
torch.set_num_threads(2)


def build_args():
    parser = probe.build_parser()
    args = parser.parse_args(
        [
            "--solver-file",
            str(SOLVER_FILE),
            "--out-dir",
            str(OUT_DIR),
            "--d",
            str(D),
            "--lengths",
            ",".join(str(x) for x in LENGTHS),
            "--rho",
            str(RHO),
            "--q",
            str(Q),
            "--s-protocol",
            "fixed",
            "--s",
            str(S_FIXED),
            "--steps",
            "500",
            "--mu-smnc",
            "10",
            "--no-plots",
            "--threads",
            "2",
        ]
    )
    # Not real argparse flags; optimize_variant's PowerIterationGradient setup
    # reads these via getattr(..., default) so the absence of a flag is fine,
    # but we pin them explicitly here for an auditable, reproducible config.
    args.sdcd_power_iters = SDCD_N_ITER
    args.sdcd_eps = SDCD_EPS
    return args


def make_problem(args, L: int):
    probe.set_all_seeds(int(args.seed))
    return probe.build_cycle_problem(
        d=int(args.d),
        L=int(L),
        rho=float(RHO),
        q=float(Q),
        device=device,
        dtype=torch.float64,
        z_diag=float(args.z_diag),
        q_position=str(args.q_position),
        approx_tol=float(args.approx_tol),
        seed=int(args.seed),
    )


def run_cell(args, SolverClass, ConfigClass, L: int, mu_sdcd: float, steps: int):
    problem = make_problem(args, L)
    model = SolverClass(d=int(args.d), work_device=device, dtype=torch.float64, verbose=False)
    probe.configure_exact_candidate_mask(model, problem)
    variant = probe.Variant(
        name=f"sdcd_mu{mu_sdcd:g}",
        gamma=0.0,
        mu_smnc=float(mu_sdcd),
        calibration="none",
        penalty="sdcd",
    )
    protocol = probe.SProtocol(name="fixed_s", s_values=(float(S_FIXED),), steps_per_stage=int(steps))
    t0 = time.time()
    summary, trace, stage_rows = probe.optimize_variant(
        model=model,
        ConfigClass=ConfigClass,
        problem=problem,
        variant=variant,
        args=args,
        protocol=protocol,
    )
    summary["wall_seconds"] = time.time() - t0
    summary["mu_sdcd"] = float(mu_sdcd)
    summary["steps_requested"] = int(steps)
    return summary, trace


def initial_gradient_ratio_row(args, SolverClass, ConfigClass, L: int):
    """Initial closing-edge |d loss/d logit| for logdet-only, raw (gamma=0),
    SMNC (gamma=1), and SDCD (mu=1, i.e. just rho(A) by itself), each
    evaluated at the initial edge logits (before any optimizer step), plus
    the SDCD analytic prediction rho_A*(1-q0)/L.
    """
    problem = make_problem(args, L)
    q_idx = int(problem.q_edge_index)
    edge_logits = probe.initial_edge_logits(problem, tau_g=float(args.tau_g)).detach().clone().requires_grad_(True)
    Z = probe.assemble_Z(problem, edge_logits)
    G, A = probe.build_G_A(problem, Z, tau_g=float(args.tau_g))
    ld_loss = probe.dagma_logdet(A, s=float(S_FIXED))
    grad_ld = torch.autograd.grad(ld_loss, edge_logits, retain_graph=True)[0]

    model = SolverClass(d=int(args.d), work_device=device, dtype=torch.float64, verbose=False)
    probe.configure_exact_candidate_mask(model, problem)

    def head_grad(gamma: float):
        logits_v = probe.initial_edge_logits(problem, tau_g=float(args.tau_g)).detach().clone().requires_grad_(True)
        Zv = probe.assemble_Z(problem, logits_v)
        cfg = probe.make_cfg(ConfigClass, args, gamma=gamma, L=L)
        loss = probe.smnc_outputs(model, Zv, cfg)["loss"]
        return torch.autograd.grad(loss, logits_v)[0]

    grad_raw = head_grad(0.0)
    grad_smnc = head_grad(1.0)

    # SDCD: rho(A) at the initial A via one-shot power iteration (construction
    # call only, i.e. the penalty before any training step has advanced it).
    pig = probe.PowerIterationGradient(d=int(args.d), init_adj_mtx=A.detach(), n_iter=SDCD_N_ITER, eps=SDCD_EPS)
    logits_v2 = probe.initial_edge_logits(problem, tau_g=float(args.tau_g)).detach().clone().requires_grad_(True)
    Zv2 = probe.assemble_Z(problem, logits_v2)
    _, A2 = probe.build_G_A(problem, Zv2, tau_g=float(args.tau_g))
    sdcd_loss = pig.peek_penalty(A2)
    grad_sdcd = torch.autograd.grad(sdcd_loss, logits_v2)[0]

    # Analytic spectral radius of this cycle (GM of edge weights: (L-1) edges
    # at rho, one at q).
    rho_A = (float(RHO) ** (L - 1) * float(Q)) ** (1.0 / L)
    analytic_sdcd_closing_grad = rho_A * (1.0 - float(Q)) / float(L)

    return {
        "L": int(L),
        "rho_A_spectral_radius": float(rho_A),
        "grad_logit_closing_logdet": float(grad_ld[q_idx].item()),
        "grad_logit_closing_raw": float(grad_raw[q_idx].item()),
        "grad_logit_closing_smnc": float(grad_smnc[q_idx].item()),
        "grad_logit_closing_sdcd": float(grad_sdcd[q_idx].item()),
        "analytic_sdcd_closing_grad_dlogit": float(analytic_sdcd_closing_grad),
    }


def main():
    args = build_args()
    module = probe.load_solver_module(args.solver_file)
    SolverClass = getattr(module, "DagmaTorchLinearWGNewV2")
    ConfigClass = getattr(module, "DagmaWGNewV2Config")

    summary_rows = []
    trace_rows = []
    for L in LENGTHS:
        for mu in MU_GRID:
            for steps in STEP_COUNTS:
                summary, trace = run_cell(args, SolverClass, ConfigClass, L, mu, steps)
                summary_rows.append(summary)
                for row in trace:
                    row["mu_sdcd"] = float(mu)
                    row["steps_requested"] = int(steps)
                    trace_rows.append(row)
                print(
                    f"L={L:3d} mu_sdcd={mu:7.3g} steps={steps:5d} "
                    f"first_min_cost_break_iter={summary.get('first_min_cost_break_iteration')} "
                    f"q_edge_gate_final={summary.get('q_edge_gate_final'):.4f} "
                    f"over_deletion={summary.get('over_deletion')} "
                    f"wall_s={summary.get('wall_seconds'):.1f}"
                )

    with open(OUT_DIR / "optimization_summary_sdcd.csv", "w", newline="") as fh:
        fieldnames = sorted({k for row in summary_rows for k in row.keys()})
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    with open(OUT_DIR / "trajectories_sdcd.csv", "w", newline="") as fh:
        fieldnames = sorted({k for row in trace_rows for k in row.keys()})
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in trace_rows:
            writer.writerow(row)

    gradient_rows = [initial_gradient_ratio_row(args, SolverClass, ConfigClass, L) for L in LENGTHS]
    ref = gradient_rows[0]
    for row in gradient_rows:
        for key in ("logdet", "raw", "smnc", "sdcd"):
            row[f"grad_ratio_vs_L4_{key}"] = (
                row[f"grad_logit_closing_{key}"] / ref[f"grad_logit_closing_{key}"]
                if ref[f"grad_logit_closing_{key}"] != 0
                else float("nan")
            )
    with open(OUT_DIR / "gradient_ratio.csv", "w", newline="") as fh:
        fieldnames = sorted({k for row in gradient_rows for k in row.keys()})
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in gradient_rows:
            writer.writerow(row)

    config = {
        "d": D,
        "lengths": LENGTHS,
        "rho": RHO,
        "q": Q,
        "s_fixed": S_FIXED,
        "mu_grid": MU_GRID,
        "step_counts": STEP_COUNTS,
        "break_threshold": BREAK_THRESHOLD,
        "seed": SEED,
        "sdcd_power_iter_n_steps": SDCD_N_ITER,
        "sdcd_eps": SDCD_EPS,
        "solver_file": str(SOLVER_FILE),
        "script": str(Path(__file__).resolve()),
        "probe_module": str((SCRATCH / "long_cycle_joint_smnc_probe_sdcd.py").resolve()),
    }
    with open(OUT_DIR / "run_config.json", "w") as fh:
        json.dump(config, fh, indent=2)

    print("Wrote:", OUT_DIR)


if __name__ == "__main__":
    main()
