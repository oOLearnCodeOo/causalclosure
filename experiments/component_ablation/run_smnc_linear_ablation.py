"""Run paired cue-free linear ablations on existing Gaussian-SEM .pt datasets."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from smnc_linear_ablation import (
    AblationConfig, LABELS, VARIANTS, LinearAblationSolver,
    fit_official_dagma, variant_config,
)


def json_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def is_dag(adj: np.ndarray) -> bool:
    adj = np.asarray(adj, dtype=bool)
    degree = adj.sum(axis=0).astype(int)
    queue = list(np.flatnonzero(degree == 0))
    seen = 0
    while queue:
        i = queue.pop()
        seen += 1
        for j in np.flatnonzero(adj[i]):
            degree[j] -= 1
            if degree[j] == 0:
                queue.append(int(j))
    return seen == adj.shape[0]


def metrics(truth: np.ndarray, adj: np.ndarray) -> dict[str, Any]:
    truth, adj = np.asarray(truth, bool), np.asarray(adj, bool)
    tp = int((truth & adj).sum())
    fp = int((~truth & adj).sum())
    fn = int((truth & ~adj).sum())
    return dict(shd_directed_edgewise=fp + fn, f1_dir=2 * tp / max(2 * tp + fp + fn, 1),
                precision_dir=tp / max(tp + fp, 1), recall_dir=tp / max(tp + fn, 1),
                tp_dir=tp, fp_dir=fp, fn_dir=fn, pred_size_dir=int(adj.sum()), is_dag=is_dag(adj))


def evaluate(a: torch.Tensor, truth: np.ndarray, threshold: float, k: int) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    scores = a.detach().cpu().numpy().copy()
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or scores.shape != np.shape(truth):
        raise ValueError("Adjacency and truth must be matching square matrices")
    if not np.isfinite(scores).all():
        raise FloatingPointError("Cannot evaluate a nonfinite adjacency")
    if not math.isfinite(threshold) or threshold < 0 or not 0 <= k <= scores.size - len(scores):
        raise ValueError("Invalid threshold or TOPK budget")
    np.fill_diagonal(scores, 0)
    raw = np.where(np.abs(scores) >= threshold, scores, 0.0)
    # Rank the UNTHRESHOLDED scores; do not invent edges at exactly zero.
    candidates = np.flatnonzero(scores.ravel() != 0)
    order = np.argsort(-np.abs(scores.ravel()[candidates]), kind="stable")
    keep = candidates[order[:k]]
    topk = np.zeros_like(scores)
    topk.ravel()[keep] = scores.ravel()[keep]
    return metrics(truth, raw != 0), metrics(truth, topk != 0), raw, topk


def discover(root: Path, dims: list[int], ers: list[int], seeds: list[int], all_data: bool) -> list[dict[str, Any]]:
    found, keys = [], set()
    for path in sorted(root.rglob("*.pt")):
        tokens = {name: re.search(rf"(?:^|_){name}=(\d+)(?=_|\.|$)", path.name) for name in ("d", "s0", "m", "er")}
        if any(tokens[name] is None for name in ("d", "s0", "m")):
            continue
        d, s0, m = (int(tokens[name].group(1)) for name in ("d", "s0", "m"))
        if d < 2 or s0 % d:
            raise ValueError(f"Expected integer ER=s0/d in this runner: {path}")
        er = s0 // d
        if tokens["er"] and int(tokens["er"].group(1)) != er:
            raise ValueError(f"Filename er disagrees with s0/d: {path}")
        if not all_data and not (d in dims and er in ers and m in seeds):
            continue
        key = d, s0, m
        if key in keys:
            raise ValueError(f"Duplicate dataset key {key}; narrow --data-dir")
        keys.add(key)
        found.append(dict(d=d, s0=s0, er=er, m=m, path=str(path.resolve())))
    return sorted(found, key=lambda t: (t["d"], t["er"], t["m"]))


def load_dataset(info: dict[str, Any], trust_pickle: bool) -> tuple[torch.Tensor, np.ndarray]:
    try:
        obj = torch.load(info["path"], map_location="cpu", weights_only=not trust_pickle)
    except Exception as exc:
        raise RuntimeError("Failed to load dataset. For your own trusted legacy NumPy/pickle .pt only, use --trust-pickle") from exc
    if not isinstance(obj, dict) or not {"X", "W_true"} <= obj.keys():
        raise ValueError("Dataset must contain X and W_true")
    x = torch.as_tensor(obj["X"], dtype=torch.float64)
    w = torch.as_tensor(obj["W_true"], dtype=torch.float64)
    d = info["d"]
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != d or tuple(w.shape) != (d, d):
        raise ValueError("Dataset shapes disagree with filename")
    if not bool(torch.isfinite(x).all() & torch.isfinite(w).all()):
        raise ValueError("Dataset contains nonfinite values")
    truth = w.numpy() != 0
    if truth.trace() or not is_dag(truth):
        raise ValueError("W_true must be an acyclic, zero-diagonal adjacency")
    if int(truth.sum()) != info["s0"]:
        raise ValueError("Actual truth edge count disagrees with filename s0; cannot silently change oracle TOPK")
    return x, truth


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically replace even an empty table, so stale values cannot survive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def summarize(root: Path, records: list[dict[str, Any]]) -> None:
    """Use joint-success seeds for increments and expose every missing/failed fit.

    Means in summary.csv use successful fits; paired_summary.csv is the correct
    table for component comparisons when success sets differ. No failed fit is
    imputed as an empty graph or silently replaced by another seed.
    """
    mf = root / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else None
    keys = ("d", "s0", "er", "m", "variant")
    index = {tuple(r[k] for k in keys): r for r in records}
    if len(index) != len(records):
        raise ValueError("Duplicate run records in summary")
    if manifest is not None:
        expected = [(*[d[k] for k in keys[:-1]], v)
                    for d in manifest["datasets"] for v in manifest["variants"]]
    else:
        expected = sorted(index)
    if not set(index) <= set(expected):
        raise ValueError("Run record not in experiment manifest")
    counts = []
    groups = sorted({(k[0], k[1], k[2], k[4]) for k in expected})
    for d, s0, er, variant in groups:
        group_keys = [k for k in expected if (k[0], k[1], k[2], k[4]) == (d, s0, er, variant)]
        states = [index[k]["status"] if k in index else "pending" for k in group_keys]
        counts.append(dict(d=d, s0=s0, er=er, variant=variant, n_expected=len(states),
                           n_success=states.count("success"), n_failed=states.count("failed"),
                           n_pending=states.count("pending")))
    write_csv(root / "counts.csv", counts)
    per_run = []
    for r in records:
        if r["status"] == "success":
            for view in ("raw", "topk"):
                per_run.append({**{k: r[k] for k in keys}, "view": view, **r[view],
                                "runtime_seconds": r["runtime_seconds"]})
    write_csv(root / "per_run.csv", per_run)
    summaries = []
    for count in counts:
        for view in ("raw", "topk"):
            group = [r for r in per_run if all(r[k] == count[k] for k in ("d", "s0", "er", "variant")) and r["view"] == view]
            row = {**count, "view": view, "n": len(group)}
            for metric in ("shd_directed_edgewise", "f1_dir", "is_dag", "runtime_seconds"):
                arr = np.array([x[metric] for x in group], dtype=float)
                row[metric + "_mean"] = float(arr.mean()) if len(arr) else None
                row[metric + "_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else None
            summaries.append(row)
    write_csv(root / "summary.csv", summaries)
    contrasts = [(a, b, component) for a, b, component in zip(
        VARIANTS[:-1], VARIANTS[1:], ("decomposition", "bounding", "closure", "normalization"))]
    available = {k[-1] for k in expected}
    if {"dagma_official", "dagma"} <= available:
        contrasts.append(("dagma_official", "dagma", "implementation_check"))
    pairs, pair_summaries = [], []
    data_groups = sorted({k[:3] for k in expected})
    for left, right, component in contrasts:
        if not {left, right} <= available:
            continue
        for d, s0, er in data_groups:
            mids = sorted({k[3] for k in expected if k[:3] == (d, s0, er) and k[-1] in (left, right)})
            paired, failed, pending = [], 0, 0
            for mid in mids:
                a, b = (index.get((d, s0, er, mid, v)) for v in (left, right))
                if any(r is not None and r["status"] == "failed" for r in (a, b)):
                    failed += 1
                elif any(r is None or r["status"] != "success" for r in (a, b)):
                    pending += 1
                else:
                    paired.append((mid, a, b))
            for view in ("raw", "topk"):
                group_pairs = []
                for mid, a, b in paired:
                    row = dict(d=d, s0=s0, er=er, m=mid, component=component,
                               before=left, after=right, view=view,
                               dshd_improvement=a[view]["shd_directed_edgewise"] - b[view]["shd_directed_edgewise"],
                               f1_improvement=b[view]["f1_dir"] - a[view]["f1_dir"])
                    pairs.append(row)
                    group_pairs.append(row)
                row = dict(d=d, s0=s0, er=er, component=component, before=left, after=right, view=view,
                           n_expected=len(mids), n_paired=len(paired), n_failed_pair=failed, n_pending_pair=pending)
                for metric in ("dshd_improvement", "f1_improvement"):
                    arr = np.array([p[metric] for p in group_pairs], dtype=float)
                    row[metric + "_mean"] = float(arr.mean()) if len(arr) else None
                    row[metric + "_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else None
                pair_summaries.append(row)
    write_csv(root / "paired_differences.csv", pairs)
    write_csv(root / "paired_summary.csv", pair_summaries)
    json_write(root / "run_status.json", dict(success=sum(c["n_success"] for c in counts),
        failed=sum(c["n_failed"] for c in counts), pending=sum(c["n_pending"] for c in counts),
        selected_records=len(records), planned_records=len(expected)))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("gaussian_linear_component_ablation"))
    p.add_argument("--dims", nargs="+", type=int, default=[60, 90])
    p.add_argument("--ers", nargs="+", type=int, default=[2, 8])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5], help="Dataset m identifiers, not extra optimization replicates")
    p.add_argument("--all-data", action="store_true", help="Use every discovered dataset, ignoring dims/ers/seeds")
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--variants", nargs="+", choices=(*VARIANTS, "dagma_official"), default=list(VARIANTS))
    p.add_argument("--include-official-dagma", action="store_true", help="Add the actual official NumPy package as an extra CPU reference")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--base-seed", type=int, default=20260918)
    p.add_argument("--resume", action="store_true", help="Skip only successful outputs with matching source/config/data hashes")
    p.add_argument("--trust-pickle", action="store_true", help="Allow unrestricted torch.load ONLY for your trusted datasets")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Synthetic d=6, n=128 plumbing test; never a scientific result")
    common = AblationConfig()
    excluded = {"s", "use_gate", "weight_bounded", "smnc_gamma"}
    for f in fields(common):
        if f.name in excluded:
            continue
        val = getattr(common, f.name)
        p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(val), default=val)
    p.add_argument("--s", nargs="+", type=float, default=list(common.s))
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not math.isfinite(args.threshold) or args.threshold < 0 or args.threads < 1:
        raise ValueError("Invalid threshold or thread count")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kwargs = {f.name: getattr(args, f.name) for f in fields(AblationConfig) if hasattr(args, f.name)}
    kwargs["s"] = tuple(args.s)
    base = AblationConfig(**kwargs)
    variants = list(dict.fromkeys(args.variants))
    if args.include_official_dagma and "dagma_official" not in variants:
        variants.append("dagma_official")
    if args.smoke:
        if args.all_data or args.data_dir is not None:
            raise ValueError("--smoke must not be mixed with real data")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.data_dir = args.out_dir / "smoke_data"
        args.data_dir.mkdir(exist_ok=True)
        rng = np.random.default_rng(321)
        w = np.zeros((6, 6))
        for i, j in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5)):
            w[i, j] = rng.uniform(0.3, 0.7)
        x = rng.normal(size=(128, 6)) @ np.linalg.inv(np.eye(6) - w)
        path = args.data_dir / "dag_data_d=6_s0=6_m=1_gauss_linear.pt"
        if not path.exists():
            torch.save({"X": torch.tensor(x), "W_true": torch.tensor(w)}, path)
        args.dims, args.ers, args.seeds = [6], [1], [1]
        base = replace(base, T=2, s=(1.0, 0.9), warm_iter=10, max_iter=10, checkpoint=10, lr=1e-3)
    base.validate()
    if args.data_dir is None or not args.data_dir.is_dir():
        raise ValueError("Supply the existing Gaussian-linear dataset directory with --data-dir")
    datasets = discover(args.data_dir, args.dims, args.ers, args.seeds, args.all_data)
    if not datasets:
        raise ValueError("No matching .pt datasets")
    if not args.all_data and not args.allow_incomplete:
        expected = {(d, d * er, m) for d in args.dims for er in args.ers for m in args.seeds}
        actual = {(r["d"], r["s0"], r["m"]) for r in datasets}
        if expected != actual:
            raise ValueError(f"Missing requested datasets: {sorted(expected - actual)}. Use --allow-incomplete only intentionally")
    print(f"{'SMOKE' if args.smoke else 'REAL DATA'}: {len(datasets)} datasets x {len(variants)} variants = {len(datasets) * len(variants)} fits")
    print(json.dumps({v: asdict(variant_config(base, v)) for v in variants}, indent=2))
    if args.dry_run:
        return 0
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    script_dir = Path(__file__).resolve().parent
    sources = {name: digest_file(script_dir / name) for name in ("smnc_linear_ablation.py", "run_smnc_linear_ablation.py")}
    packages = {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()}
    if "dagma_official" in variants:
        try:
            packages["dagma"] = importlib.metadata.version("dagma")
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError("dagma_official requested but dagma is not installed; no replacement baseline will be substituted") from exc
    environment = dict(packages=packages, requested_device=args.device, threads=args.threads,
                       cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                       tf32=False)
    manifest = dict(base_config=asdict(base), variants=variants, threshold=args.threshold,
                    base_seed=args.base_seed, sources=sources, environment=environment, smoke=args.smoke,
                    datasets=[{**r, "sha256": digest_file(Path(r["path"]))} for r in datasets])
    manifest = json.loads(json.dumps(manifest))
    mf = root / "manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text())
        if not args.resume or old != manifest:
            raise RuntimeError("Output directory is already used. Resume requires an identical manifest; otherwise use a NEW --out-dir")
    else:
        json_write(mf, manifest)
    experiment_id = fingerprint(manifest)
    records = []
    for info in manifest["datasets"]:
        x, truth = load_dataset(info, args.trust_pickle)
        for variant in variants:
            cfg = variant_config(base, variant)
            destination = root / f"d{info['d']}_s0{info['s0']}_er{info['er']}" / f"m={info['m']}" / variant
            destination.mkdir(parents=True, exist_ok=True)
            result_path, metrics_path = destination / "result.pt", destination / "metrics.json"
            record = {**{k: info[k] for k in ("d", "s0", "er", "m")}, "variant": variant,
                      "label": LABELS[variant], "experiment_id": experiment_id, "config": asdict(cfg),
                      "dataset_sha256": info["sha256"], "status": "failed", "smoke": args.smoke}
            if args.resume and metrics_path.exists():
                previous = json.loads(metrics_path.read_text())
                if previous.get("experiment_id") != experiment_id:
                    raise RuntimeError(f"Stale output: {metrics_path}")
                if previous.get("status") == "success":
                    if not result_path.exists() or digest_file(result_path) != previous.get("result_sha256"):
                        raise RuntimeError(f"Missing or corrupted result: {result_path}")
                    records.append(previous)
                    print(f"RESUME {destination}")
                    continue
            seed = args.base_seed + 1000 * info["m"] + 10 * info["d"] + info["s0"]
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            if args.device == "cuda":
                torch.cuda.manual_seed_all(seed)
            record["seed"] = seed
            solver = None
            try:
                with (destination / "train.log").open("w", encoding="utf-8") as log:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        print(json.dumps(record, indent=2), flush=True)
                        if variant == "dagma_official":
                            start = time.perf_counter()
                            a, audit = fit_official_dagma(x, cfg)
                            elapsed = time.perf_counter() - start
                            learned = {}
                        else:
                            xx = x.to(args.device)
                            solver = LinearAblationSolver(cfg, args.device, verbose=True)
                            if args.device == "cuda":
                                torch.cuda.synchronize()
                            start = time.perf_counter()
                            a = solver.fit(xx)
                            if args.device == "cuda":
                                torch.cuda.synchronize()
                            elapsed = time.perf_counter() - start
                            audit = dict(device=args.device, total_updates=solver.total_updates,
                                         closure_grad_evals=solver.closure_grad_evals,
                                         attempts=solver.attempts, history=solver.history)
                            learned = {k: getattr(solver, k).detach().cpu() for k in ("A_init", "W_est", "G_est", "M_est", "Z_est")}
                        raw_metrics, topk_metrics, raw, topk = evaluate(a, truth, args.threshold, info["s0"])
                        payload = dict(A_continuous=a.detach().cpu(), A_thresholded=torch.tensor(raw),
                                       A_topk=torch.tensor(topk), config=asdict(cfg), audit=audit,
                                       experiment_id=experiment_id, **learned)
                        tmp = result_path.with_suffix(".tmp")
                        torch.save(payload, tmp)
                        tmp.replace(result_path)
                        record.update(status="success", raw=raw_metrics, topk=topk_metrics,
                                      runtime_seconds=elapsed, audit=audit, result_sha256=digest_file(result_path))
                json_write(metrics_path, record)
                print(f"DONE {variant} d={info['d']} er={info['er']} m={info['m']}: dSHD={record['raw']['shd_directed_edgewise']} F1={record['raw']['f1_dir']:.4f}")
            except Exception as exc:
                record.update(error=repr(exc), traceback=traceback.format_exc(),
                              attempts=solver.attempts if solver is not None else [])
                json_write(metrics_path, record)
                records.append(record)
                summarize(root, records)
                if not args.continue_on_error:
                    raise
                print(f"FAILED {variant}: {exc}", file=sys.stderr)
                continue
            records.append(record)
            summarize(root, records)
    # Rebuild missing summaries even when every fit was resumed.
    summarize(root, records)
    return 1 if any(r["status"] != "success" for r in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
