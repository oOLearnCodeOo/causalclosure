#!/usr/bin/env python3
"""Paired Sachs nonlinear test: no order versus positive-only soft order.

Use the existing 12 curated intervention cues. The positive O matrix is also
the supervision mask, so zeros (including reverse entries) are unobserved.
Both arms retain the established acyclicity barrier and cycle regularizer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mu-order", type=float, default=0.5)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    out = args.out_root.resolve()
    if out.exists():
        parser.error(f"Output already exists; choose a fresh directory: {out}")

    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "runners/sachs"))
    sys.path.insert(0, str(ROOT / "src"))
    from run_sachs_nonlinear_new import load_order_csv_tensors
    from differentiable_nonlinear_newv2 import (
        DagmaNonlinearNewV2Config, DagmaTorchNonlinearWGNewV2,
    )

    data = ROOT / "data/sachs/Data Files"
    cue = data / "order_cue_sanity_check_17edge/balanced_12_O.csv"
    names = ["Raf", "Mek", "Plcg", "PIP2", "PIP3", "Erk", "Akt", "PKA", "PKC", "P38", "Jnk"]
    O, M, stats = load_order_csv_tensors(cue, cue, names, device=torch.device("cpu"), dtype=torch.float64)
    cfg = DagmaNonlinearNewV2Config(mu_order=args.mu_order, order_balance=False,
                                    hard_forbid_direct_from_order=False, verbose=False)
    model = DagmaTorchNonlinearWGNewV2(11, torch.device("cpu"), verbose=False)
    model.set_order_supervision(O, M, cfg)
    logits = torch.zeros((11, 11), dtype=torch.float64, requires_grad=True)
    loss = model._order_loss_from_logit(logits, cfg)
    grad, = torch.autograd.grad(loss, logits)
    assert stats["positive_entries"] == stats["supervised_entries"] == 12
    assert stats["negative_entries"] == 0
    assert model.order_forbid_mask is None and bool((model.edge_allowed_mask == 1).all())
    assert bool((grad[M == 0] == 0).all()) and bool((grad[M > 0] < 0).all())

    out.mkdir(parents=True)
    save_json(out / "preflight.json", {
        **stats, "hard_forbid_direct_from_order": False, "order_balance": False,
        "hard_forbidden_entries": 0, "loss_at_zero_logits": loss.item(),
        "positive_logit_gradient": grad[M > 0].tolist(),
        "unsupervised_logit_gradient_max_abs": grad[M == 0].abs().max().item(),
        "cue_pairs": [[names[i], names[j]] for i, j in zip(*np.where(M.numpy() > 0))],
    })
    runner = ROOT / "runners/sachs/run_sachs_nonlinear_new.py"
    common = [sys.executable, "-u", str(runner),
        "--sachs-root", str(ROOT / "data/sachs"), "--data-files-dir", str(data),
        "--gt-path", str(data / "Ground_Truth_17edge.csv"), "--algo-dir", str(ROOT / "src"),
        "--dataset", "all", "--device", args.device, "--seed", str(args.seed),
        "--policy", "standard", "--T", "4", "--mu-init", "0.1", "--mu-factor", "0.1",
        "--s", "1.0", "--warm-iter", "10000", "--max-iter", "10000",
        "--lr", "2e-4", "--hidden", "10", "--lambda-A-l1", "0.02",
        "--lambda-dec-l2", "0.005", "--w-threshold", "0.3",
        "--mu-cycle", "0.3", "--mu-cycle-factor", "0.1", "--smnc-gamma", "1",
        "--smnc-tau", "0.1", "--smnc-scale-tau", "0.1",
        "--hard-forbid-direct-from-order", "0", "--order-balance", "0",
        "--mu-order-factor", "0.99"]
    extras = {
        "no_order": ["--order-cue-source", "none", "--mu-order", "0"],
        "positive_only": ["--order-cue-source", "csv", "--order-o-csv", str(cue),
                          "--order-m-csv", str(cue), "--mu-order", str(args.mu_order)],
    }
    commands = {name: common + ["--out-dir", str(out / name)] + extra for name, extra in extras.items()}
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    source_paths = [Path(__file__), runner, ROOT / "src/differentiable_nonlinear_newv2.py", cue,
                    data / "Ground_Truth_17edge.csv"] + sorted(data.glob("*.csv"))
    save_json(out / "manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "commands": commands,
        "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "threads_per_arm": 1, "workers": args.workers,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        "interpretation": "Single-seed mechanism test using curated, ground-truth-informed intervention cues; not an independent benchmark.",
        "loss_normalization": "Positive-only averages 12 terms at mu_order=0.5 by default. This doubles the per-positive coefficient relative to the historical 24-label balanced loss at mu_order=0.5.",
    })

    def run_arm(item):
        name, command = item
        started = time.monotonic()
        print(f"Starting {name}; log: {out / (name + '.log')}", flush=True)
        with (out / f"{name}.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        status = {"returncode": result.returncode, "elapsed_seconds": time.monotonic() - started}
        save_json(out / f"{name}_status.json", status)
        print(f"Finished {name}: {status}", flush=True)
        return name, status

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        statuses = dict(pool.map(run_arm, commands.items()))
    if any(s["returncode"] for s in statuses.values()):
        raise RuntimeError(f"Training failed; inspect logs in {out}")

    def closure(graph):
        reach = graph.copy()
        for k in range(len(reach)):
            reach |= reach[:, k, None] & reach[None, k, :]
        return reach

    rows = []
    for name in commands:
        saved = out / name / f"dataset=all_seed={args.seed}"
        metrics = json.loads((saved / "metrics.json").read_text())
        result = torch.load(saved / "result.pt", map_location="cpu", weights_only=False)
        for evaluation, key in [("raw", "A_est"), ("topk", "A_topk")]:
            graph = result[key].numpy() != 0
            np.fill_diagonal(graph, False)
            reach = closure(graph)
            true_reach = closure(result["W_true"].numpy() != 0)
            offdiag = ~np.eye(11, dtype=bool)
            em = metrics[evaluation]
            p, r = em["precision"], em["recall"]
            rows.append({"variant": name, "evaluation": evaluation, **em,
                "f1": 2*p*r/(p+r) if p+r else 0,
                "positive_cues_reached": int(reach[M.numpy() > 0].sum()),
                "reverse_cue_paths": int(reach.T[M.numpy() > 0].sum()),
                "closure_hamming_offdiag": int(((reach != true_reach) & offdiag).sum()),
                "is_dag": not bool(np.diag(reach).any()),
            })
    save_json(out / "comparison.json", rows)
    import csv
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
