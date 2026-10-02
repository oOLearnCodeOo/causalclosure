#!/usr/bin/env python3
"""Run uncertainty_proj's DAGMA nonlinear solver with the exp SMNC schedule."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/component_ablation"))
VENDOR = Path(__file__).resolve().parent / "vendor_uncertainty_dagma"
sys.path.insert(0, str(VENDOR))

import numpy as np
import torch

from nonlinear import DagmaMLP, DagmaNonlinear
from run_smnc_linear_ablation import digest_file, evaluate, load_dataset

SCALE_NAMES = ("0p8", "1p0", "2p0", "3p0", "4p0", "5p0")
BASE = dict(
    T=5,
    s=[1.0] * 5,
    mu_init=0.3,
    mu_factor=0.1,
    warm_iter=10_000,
    main_iter=10_000,
    lr=2e-4,
    tol=1e-6,
    lambda1=0.01,
    lambda2=0.005,
    threshold=0.3,
    hidden=20,
    decoder_depth=1,
    activation="sigmoid",
    loss_fn="log_mse",
    checkpoint=1_000,
    dtype="float64",
    betas=[0.99, 0.999],
    eps=1e-8,
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def training_seed(m: int) -> int:
    ref = ROOT / "results/recovery_trajectories/exp/noise_sensitivity_d100_er8/references/nonlinear" / \
        "d100_s0800_er8_result" / f"m={m}" / "metrics.json"
    if not ref.is_file():
        raise FileNotFoundError(f"Missing SMNC seed reference: {ref}")
    payload = json.loads(ref.read_text())
    if (payload.get("d"), payload.get("s0"), payload.get("er"), payload.get("m")) != (100, 800, 8, m):
        raise ValueError(f"Reference identity mismatch: {ref}")
    cfg = payload.get("cfg_used", {})
    for key, expected in (("T", 5), ("mu_init", 0.3), ("mu_factor", 0.1),
                          ("warm_iter", 10000), ("max_iter", 10000), ("lr", 0.0002),
                          ("hidden", 20), ("decoder_depth", 1), ("s", 1.0),
                          ("w_threshold", 0.3)):
        if cfg.get(key) != expected:
            raise ValueError(f"SMNC reference {key}={cfg.get(key)!r}, expected {expected!r}: {ref}")
    return int(payload["seed"])


def discover(scale: str) -> list[dict]:
    data_root = ROOT / "data/synthetic/exp_d100_er8_noise_levels" / f"scale{scale}" / "exp_nonlinear"
    pattern = re.compile(r"dag_data_d=(\d+)_s0=(\d+)_m=(\d+)_without_standardization_exp_nonlinear\.pt$")
    rows = []
    for path in sorted(data_root.glob("*.pt")):
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        d, s0, m = map(int, match.groups())
        if (d, s0, m) not in {(100, 800, mid) for mid in range(1, 6)}:
            continue
        rows.append(dict(d=d, s0=s0, er=8, m=m, path=str(path.resolve()), seed=training_seed(m)))
    if [(r["d"], r["s0"], r["m"]) for r in rows] != [(100, 800, m) for m in range(1, 6)]:
        raise ValueError(f"Expected exactly the five d100 ER8 nonlinear datasets at scale {scale}; found {rows}")
    return rows


def manifest_for(scale: str, rows: list[dict], device: str) -> dict:
    sources = [VENDOR / name for name in ("nonlinear.py", "locally_connected.py", "utils.py", "utils_new.py")]
    sources.append(Path(__file__).resolve())
    return dict(
        method="DAGMA nonlinear copied from uncertainty_proj/dagma/nonlinear.py",
        scale=scale,
        family="exp_nonlinear",
        config=BASE,
        notes={
            "matched_to_smnc": ["T", "s", "mu_init", "mu_factor", "warm_iter", "main_iter", "lr", "hidden", "decoder_depth", "threshold"],
            "mu_by_stage": [0.3, 0.03, 0.003, 0.0003, 0.00003],
            "regularization_mapping": "DAGMA lambda1=SMNC lambda_A_l1=0.01; DAGMA lambda2=SMNC lambda_dec_l2=0.005; penalties act on DAGMA's MLP weights, so this is a coefficient transfer rather than an identical penalty.",
            "loss": "DagmaNonlinear.log_mse_loss; no SMNC cycle or closure terms.",
            "evaluation": "Same threshold 0.3 and oracle-sparsity top-k evaluation (k=800) as SMNC recovery runs.",
            "implementation": "Uses copied uncertainty_proj/DAGMA nonlinear source in experiments/dagma_smnc_matched/vendor_uncertainty_dagma/; source hashes are recorded below.",
        },
        device=device,
        datasets=[{**row, "sha256": digest_file(Path(row["path"]))} for row in rows],
        reference_hashes={str(ROOT / "results/recovery_trajectories/exp/noise_sensitivity_d100_er8/references/nonlinear" / "d100_s0800_er8_result" / f"m={m}" / "metrics.json"): digest_file(ROOT / "results/recovery_trajectories/exp/noise_sensitivity_d100_er8/references/nonlinear" / "d100_s0800_er8_result" / f"m={m}" / "metrics.json") for m in range(1, 6)},
        source_hashes={str(path): digest_file(path) for path in sources},
    )


def run_one(row: dict, out: Path, device: str, manifest_hash: str) -> dict:
    dest = out / f"d{row['d']}_s{row['s0']:04d}_er{row['er']}_result" / f"m={row['m']}"
    dest.mkdir(parents=True, exist_ok=True)
    metrics_path, result_path = dest / "metrics.json", dest / "result.pt"
    if metrics_path.exists() and result_path.exists():
        old = json.loads(metrics_path.read_text())
        if old.get("manifest_sha256") == manifest_hash and old.get("status") == "success" and \
                digest_file(result_path) == old.get("result_sha256"):
            print(f"CACHED scale={out.name} m={row['m']}", flush=True)
            return old

    info = {k: row[k] for k in ("d", "s0", "er", "m", "path")}
    record = {**{k: row[k] for k in ("d", "s0", "er", "m")}, "method": "dagma_nonlinear",
              "dataset_path": row["path"], "dataset_sha256": digest_file(Path(row["path"])),
              "seed": row["seed"], "manifest_sha256": manifest_hash, "status": "running",
              "config": BASE}
    write_json(metrics_path, record)
    start = time.perf_counter()
    try:
        x, truth = load_dataset({**info, "s0": row["s0"]}, trust_pickle=True)
        x = x.to(device)
        random.seed(row["seed"])
        np.random.seed(row["seed"])
        torch.manual_seed(row["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(row["seed"])
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        kwargs = dict(lambda1=BASE["lambda1"], lambda2=BASE["lambda2"], T=BASE["T"],
                      mu_init=BASE["mu_init"], mu_factor=BASE["mu_factor"], s=BASE["s"],
                      warm_iter=BASE["warm_iter"], max_iter=BASE["main_iter"], lr=BASE["lr"],
                      w_threshold=BASE["threshold"], checkpoint=BASE["checkpoint"])
        with (dest / "train.log").open("w", buffering=1) as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            log.write(json.dumps({"seed": row["seed"], "dataset": row["path"], "dagma_kwargs": kwargs,
                                  "dims": [row["d"]] + [BASE["hidden"]] * BASE["decoder_depth"] + [1],
                                  "activation": BASE["activation"], "loss": BASE["loss_fn"]}, default=str) + "\n")
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            model = DagmaMLP(dims=[row["d"]] + [BASE["hidden"]] * BASE["decoder_depth"] + [1],
                             bias=True, dtype=torch.float64).to(device)
            fitted = DagmaNonlinear(model, verbose=True, dtype=torch.float64).to(device)
            fitted.fit(x, **kwargs)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
        a = torch.as_tensor(fitted.model.fc1_to_adj(), dtype=torch.float64).detach().cpu()
        raw, topk, a_thresholded, a_topk = evaluate(a, truth, BASE["threshold"], row["s0"])
        elapsed = time.perf_counter() - start
        payload = dict(A_continuous=a, A_thresholded=torch.tensor(a_thresholded), A_topk=torch.tensor(a_topk),
                       config=BASE, dataset_path=row["path"], seed=row["seed"])
        temp = result_path.with_suffix(".pt.tmp")
        torch.save(payload, temp)
        temp.replace(result_path)
        record.update(status="success", raw=raw, topk=topk, runtime_seconds=elapsed,
                      result_sha256=digest_file(result_path))
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc(),
                      runtime_seconds=time.perf_counter() - start)
        write_json(metrics_path, record)
        raise
    write_json(metrics_path, record)
    print(f"DONE scale={out.name} m={row['m']} SHD={raw['shd_directed_edgewise']} F1={raw['f1_dir']:.6f} seconds={elapsed:.1f}", flush=True)
    return record


def summarize(out: Path, records: list[dict]) -> None:
    import csv
    from run_smnc_linear_ablation import write_csv
    successful = [r for r in records if r.get("status") == "success"]
    write_csv(out / "per_run.csv", [{"scale": out.name, "d": r["d"], "s0": r["s0"], "er": r["er"], "m": r["m"], "view": view,
                                    **r[view], "runtime_seconds": r["runtime_seconds"]}
                                   for r in successful for view in ("raw", "topk")])
    rows = []
    for view in ("raw", "topk"):
        group = [r for r in successful if view in r]
        row = {"scale": out.name, "method": "dagma_nonlinear", "view": view, "n_expected": 5,
               "n_success": len(group), "n_failed": sum(r.get("status") == "failed" for r in records),
               "n_pending": 5 - len(records)}
        for metric in ("shd_directed_edgewise", "f1_dir", "is_dag"):
            vals = np.asarray([r[view][metric] for r in group], dtype=float)
            row[metric + "_mean"] = float(vals.mean()) if vals.size else None
            row[metric + "_std"] = float(vals.std(ddof=1)) if vals.size > 1 else None
        rows.append(row)
    write_csv(out / "summary.csv", rows)
    write_json(out / "run_status.json", {"planned": 5, "recorded": len(records),
                                          "success": len(successful),
                                          "failed": sum(r.get("status") == "failed" for r in records),
                                          "pending": 5 - len(records)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALE_NAMES, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not args.dry_run and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")
    rows = discover(args.scale)
    out = (args.out_dir or ROOT / "results/recovery_trajectories/exp/noise_sensitivity_d100_er8/dagma_matched_smnc" / f"scale{args.scale}").resolve()
    manifest = manifest_for(args.scale, rows, args.device)
    manifest_json = json.dumps(manifest, sort_keys=True, allow_nan=False)
    manifest_hash = hashlib.sha256(manifest_json.encode()).hexdigest()
    print(f"DAGMA nonlinear scale={args.scale}: {len(rows)} datasets, device={args.device}")
    print(f"Output: {out}")
    print(json.dumps(BASE, indent=2, sort_keys=True))
    if args.dry_run:
        for row in rows:
            print(f"m={row['m']} seed={row['seed']} file={row['path']}")
        return 0
    if out.exists() and (out / "manifest.json").exists():
        old = json.loads((out / "manifest.json").read_text())
        if old != manifest:
            raise RuntimeError(f"Manifest mismatch in {out}; refusing to mix runs")
        if not args.resume and any(out.rglob("metrics.json")):
            raise RuntimeError("Existing results found; use --resume or choose a new --out-dir")
    else:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "manifest.json", manifest)
    records = []
    for row in rows:
        try:
            record = run_one(row, out, args.device, manifest_hash)
            records.append(record)
        except Exception:
            records.append(json.loads((out / f"d{row['d']}_s{row['s0']:04d}_er{row['er']}_result" / f"m={row['m']}" / "metrics.json").read_text()))
            summarize(out, records)
            raise
        summarize(out, records)
    return 0 if all(r["status"] == "success" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
