#!/usr/bin/env python3
"""Generate paired d=100, ER8 exponential-noise datasets at several means."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


SCALES = (0.8, 1.0, 2.0, 3.0, 4.0, 5.0)


def scale_tag(scale: float) -> str:
    return f"scale{str(scale).replace('.', 'p')}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic/exp_d100_er8_noise_levels"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    repo = Path(__file__).resolve().parents[1]
    root = args.out if args.out.is_absolute() else repo / args.out
    generator = Path(__file__).with_name("run_exp_data.py")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    for scale in SCALES:
        out = root / scale_tag(scale)
        command = [
            sys.executable, str(generator), "--out", str(out),
            "--family", "both", "--dims", "100", "--ers", "8",
            "--mids", "1", "2", "3", "4", "5", "--n", "10000",
            "--noise-scale", str(scale), "--base-seed", "0",
            "--nonlinear-sem", "mlp", "--sample-num", "0",
            "--workers", str(args.workers), "--threads", "1", "--skip-existing",
        ]
        print(f"\n=== Generating {scale_tag(scale)} ===", flush=True)
        subprocess.run(command, cwd=repo, env=env, check=True)
        batch = {
            "schema": 1,
            "status": "generated",
            "family": ["linear", "nonlinear"],
            "noise": "uncentered exponential",
            "noise_scale": scale,
            "noise_mean": scale,
            "noise_variance": scale * scale,
            "noise_centered": False,
            "d": 100,
            "er": 8,
            "dims": [100],
            "ers": [8],
            "mids": [1, 2, 3, 4, 5],
            "n": 10000,
            "nonlinear_sem": "mlp",
            "base_seed": 0,
            "expected_dags": 5,
            "expected_data_files": 10,
            "same_graphs_and_weights_across_scales": True,
            "generator": str(generator.relative_to(repo)),
        }
        (out / "batch_manifest.json").write_text(json.dumps(batch, indent=2) + "\n")

    root.mkdir(parents=True, exist_ok=True)
    root_manifest = {
        "schema": 1,
        "status": "generated",
        "description": "Paired d=100, ER8 exp datasets across noise means.",
        "scales": list(SCALES),
        "scale_directories": {str(s): scale_tag(s) for s in SCALES},
        "d": 100,
        "er": 8,
        "mids": [1, 2, 3, 4, 5],
        "n": 10000,
        "families": ["linear", "nonlinear"],
        "datasets_per_scale": 10,
        "total_dags": 5,
        "total_data_files": len(SCALES) * 10,
        "same_graphs_and_weights_across_scales": True,
        "noise_is_uncentered": True,
        "seed_protocol": "exp_sem_v1, base_seed=0; scale does not enter graph/weight/noise RNG seeds",
    }
    (root / "batch_manifest.json").write_text(json.dumps(root_manifest, indent=2) + "\n")
    (root / "README.md").write_text(
        "# Paired d=100 ER8 exponential-noise datasets\n\n"
        "Each `scale*` directory contains linear and nonlinear datasets for m=1..5, "
        "with n=10000. Exponential noise is uncentered, so its theoretical mean is "
        "the scale and variance is scale squared. All noise levels reuse the same "
        "graph, linear weights, and random streams; only the noise scale changes.\n\n"
        "Scales: 0.8, 1, 2, 3, 4, 5. Each level has 5 DAGs and 10 data files.\n"
    )
    print(f"\nWrote {root_manifest['total_data_files']} data files under {root}", flush=True)


if __name__ == "__main__":
    main()
