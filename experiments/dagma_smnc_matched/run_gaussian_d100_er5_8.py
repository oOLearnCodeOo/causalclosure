#!/usr/bin/env python3
"""Run matched DAGMA linear/nonlinear on Gaussian d=100 ER5-8 datasets."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "results/recovery_trajectories/gaussian/d100_er5_8/dagma_matched_smnc"
SMNC_LINEAR_ROOT = ROOT / "results/smnc_rep_0807_per_m_lambda"
SMNC_NONLINEAR_ROOT = ROOT / "results/smnc_nonlinear_rep_0809"
LINEAR_SHARED = ("lambda1", "w_threshold", "lr", "warm_iter", "max_iter", "T",
                 "mu_init", "mu_factor", "s", "checkpoint", "beta_1", "beta_2")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def reference_dir(root: Path, er: int) -> Path:
    s0 = er * 100
    matches = [p for p in root.iterdir() if p.is_dir() and
               (p / f"d100_s{s0:04d}_er{er}_result/m=1/metrics.json").is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one canonical reference directory under {root} for ER{er}, got {matches}")
    return matches[0]


def get_rows(family: str) -> list[dict]:
    ref_root = SMNC_LINEAR_ROOT if family == "linear" else SMNC_NONLINEAR_ROOT
    rows = []
    for er in range(5, 9):
        s0 = er * 100
        ref_dir = reference_dir(ref_root, er)
        for m in range(1, 6):
            ref_path = ref_dir / f"d100_s{s0:04d}_er{er}_result/m={m}/metrics.json"
            ref = json.loads(ref_path.read_text())
            assert (ref["d"], ref["s0"], ref["er"], ref["m"]) == (100, s0, er, m)
            assert ref["used_order"] is False
            data_path = Path(ref["dataset_path"])
            if not data_path.is_file():
                raise FileNotFoundError(data_path)
            cfg = ref["cfg_used"]
            if family == "linear":
                dagma_cfg = dict(method="dagma_linear", loss_type="l2", dtype="float64", verbose=False)
                dagma_cfg.update({key: cfg[key] for key in LINEAR_SHARED})
            else:
                dagma_cfg = dict(
                    T=int(cfg["T"]), s=[float(cfg["s"])] * int(cfg["T"]),
                    mu_init=float(cfg["mu_init"]), mu_factor=float(cfg["mu_factor"]),
                    warm_iter=int(cfg["warm_iter"]), max_iter=int(cfg["max_iter"]),
                    lr=float(cfg["lr"]), tol=float(cfg["tol"]),
                    lambda1=float(cfg["lambda_A_l1"]), lambda2=float(cfg["lambda_dec_l2"]),
                    threshold=float(cfg["w_threshold"]), hidden=int(cfg["hidden"]),
                    decoder_depth=int(cfg["decoder_depth"]), activation="sigmoid",
                    loss_fn=str(cfg["data_loss"]), checkpoint=int(cfg["checkpoint"]),
                    dtype="float64", betas=[float(cfg["beta_1"]), float(cfg["beta_2"])], eps=1e-8,
                )
            rows.append(dict(d=100, s0=s0, er=er, m=m, seed=int(ref["seed"]),
                             dataset_path=str(data_path.resolve()), dataset_sha256=digest(data_path),
                             reference_path=str(ref_path.resolve()), reference_sha256=digest(ref_path),
                             reference_cfg=cfg, cfg=dagma_cfg))
    if len(rows) != 20:
        raise RuntimeError(f"Expected 20 {family} datasets; got {len(rows)}")
    return rows


def run_linear(row: dict, out: Path, manifest_hash: str) -> dict:
    sys.path.insert(0, str(ROOT / "benchmark/dagma"))
    import run_gaussian_linear_dagma as runner

    dest = out / f"d{row['d']}_s{row['s0']:04d}_er{row['er']}_result" / f"m={row['m']}"
    dest.mkdir(parents=True, exist_ok=True)
    mp, rp = dest / "metrics.json", dest / "result.pt"
    if mp.is_file() and rp.is_file():
        cached = runner.load_json(mp)
        runner.validate_cached_metrics(cached, (row["d"], row["s0"], row["er"], row["m"]), row["cfg"])
        if cached.get("status") == "success" and cached.get("seed") == row["seed"] and \
                cached.get("dataset_sha256") == row["dataset_sha256"] and \
                cached.get("manifest_sha256") == manifest_hash and digest(rp) == cached.get("result_sha256"):
            print(f"CACHED linear ER{row['er']} m={row['m']}", flush=True)
            return cached
    base_seed = row["seed"] - (1000 * row["m"] + 10 * row["d"] + row["s0"])
    with (dest / "train.log").open("w", buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        metrics, result = runner.run_one_dataset(row["d"], row["s0"], row["er"], row["m"],
                                                Path(row["dataset_path"]), row["cfg"], base_seed)
        metrics.update(matched_smnc_metrics_path=row["reference_path"],
                       matched_smnc_metrics_sha256=row["reference_sha256"],
                       dataset_sha256=row["dataset_sha256"], manifest_sha256=manifest_hash)
        temp = rp.with_suffix(".pt.tmp")
        torch.save(result, temp)
        temp.replace(rp)
        metrics.update(status="success", result_sha256=digest(rp))
        runner.save_json(mp, metrics)
    print(f"DONE linear ER{row['er']} m={row['m']} F1={metrics['raw']['f1_dir']:.4f} "
          f"SHD={metrics['raw']['shd_directed_edgewise']} sec={metrics['time_sec']:.1f}", flush=True)
    return metrics


def run_nonlinear(row: dict, out: Path, manifest_hash: str) -> dict:
    sys.path.insert(0, str(ROOT / "experiments/component_ablation"))
    sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor_uncertainty_dagma"))
    from nonlinear import DagmaMLP, DagmaNonlinear
    from run_smnc_linear_ablation import evaluate, load_dataset

    dest = out / f"d{row['d']}_s{row['s0']:04d}_er{row['er']}_result" / f"m={row['m']}"
    dest.mkdir(parents=True, exist_ok=True)
    mp, rp = dest / "metrics.json", dest / "result.pt"
    if mp.is_file() and rp.is_file():
        cached = json.loads(mp.read_text())
        if cached.get("manifest_sha256") == manifest_hash and cached.get("seed") == row["seed"] and \
                cached.get("status") == "success" and digest(rp) == cached.get("result_sha256"):
            print(f"CACHED nonlinear ER{row['er']} m={row['m']}", flush=True)
            return cached
    cfg = row["cfg"]
    record = dict(d=row["d"], s0=row["s0"], er=row["er"], m=row["m"], seed=row["seed"],
                  method="dagma_nonlinear_matched_smnc", dataset_path=row["dataset_path"],
                  dataset_sha256=row["dataset_sha256"], reference_path=row["reference_path"],
                  reference_sha256=row["reference_sha256"], manifest_sha256=manifest_hash,
                  cfg_used=cfg, status="running")
    write_json(mp, record)
    start = time.perf_counter()
    try:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(row["seed"]); np.random.seed(row["seed"]); torch.manual_seed(row["seed"])
        torch.cuda.manual_seed_all(row["seed"])
        x, truth = load_dataset(dict(d=row["d"], s0=row["s0"], er=row["er"], m=row["m"],
                                     path=row["dataset_path"]), trust_pickle=True)
        x = x.to("cuda")
        kwargs = dict(lambda1=cfg["lambda1"], lambda2=cfg["lambda2"], T=cfg["T"],
                      mu_init=cfg["mu_init"], mu_factor=cfg["mu_factor"], s=cfg["s"],
                      warm_iter=cfg["warm_iter"], max_iter=cfg["max_iter"], lr=cfg["lr"],
                      w_threshold=cfg["threshold"], checkpoint=cfg["checkpoint"])
        with (dest / "train.log").open("w", buffering=1) as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            log.write(json.dumps({"seed": row["seed"], "dataset": row["dataset_path"],
                                  "dagma_kwargs": kwargs, "config": cfg}, default=str) + "\n")
            model = DagmaMLP(dims=[row["d"]] + [cfg["hidden"]] * cfg["decoder_depth"] + [1],
                             bias=True, dtype=torch.float64).to("cuda")
            fitted = DagmaNonlinear(model, verbose=False, dtype=torch.float64).to("cuda")
            fitted.fit(x, **kwargs)
            torch.cuda.synchronize()
        adj = torch.as_tensor(fitted.model.fc1_to_adj(), dtype=torch.float64).detach().cpu()
        raw, topk, a_thr, a_topk = evaluate(adj, truth, cfg["threshold"], row["s0"])
        payload = dict(A_continuous=adj, A_thresholded=torch.tensor(a_thr), A_topk=torch.tensor(a_topk),
                       config=cfg, dataset_path=row["dataset_path"], seed=row["seed"])
        temp = rp.with_suffix(".pt.tmp"); torch.save(payload, temp); temp.replace(rp)
        record.update(status="success", raw=raw, topk=topk, runtime_seconds=time.perf_counter()-start,
                      result_sha256=digest(rp))
    except Exception as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc(),
                      runtime_seconds=time.perf_counter()-start)
        write_json(mp, record)
        raise
    write_json(mp, record)
    print(f"DONE nonlinear ER{row['er']} m={row['m']} F1={raw['f1_dir']:.4f} "
          f"SHD={raw['shd_directed_edgewise']} sec={record['runtime_seconds']:.1f}", flush=True)
    return record


def summarize(out: Path, rows: list[dict]) -> None:
    records = []
    for row in rows:
        p = out / f"d{row['d']}_s{row['s0']:04d}_er{row['er']}_result/m={row['m']}/metrics.json"
        if p.is_file():
            records.append(json.loads(p.read_text()))
    statuses = {"planned": len(rows), "recorded": len(records),
                "success": sum(r.get("status") == "success" for r in records),
                "failed": sum(r.get("status") == "failed" for r in records),
                "pending": len(rows) - len(records)}
    write_json(out / "run_status.json", statuses)
    summary = []
    for er in range(5, 9):
        group = [r for r in records if r["er"] == er and r.get("status") == "success"]
        for view in ("raw", "topk"):
            item = {"d": 100, "er": er, "view": view, "n_success": len(group), "n_expected": 5}
            for metric in ("f1_dir", "shd_directed_edgewise", "prec_dir", "rec_dir"):
                aliases = {"prec_dir": "precision_dir", "rec_dir": "recall_dir"}
                vals = [r[view][metric] if metric in r[view] else r[view][aliases[metric]] for r in group]
                item[metric + "_mean"] = float(np.mean(vals)) if vals else None
                item[metric + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            summary.append(item)
    import csv
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("linear", "nonlinear"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.family == "nonlinear" and args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no CUDA device is available")
    rows = get_rows(args.family)
    out = OUT_ROOT / args.family
    out.mkdir(parents=True, exist_ok=True)
    if args.family == "nonlinear":
        source_files = [Path(__file__).resolve()] + [Path(__file__).resolve().parent / "vendor_uncertainty_dagma" / n
                       for n in ("nonlinear.py", "locally_connected.py", "utils.py", "utils_new.py")]
    else:
        source_files = [ROOT / "benchmark/dagma/linear.py", ROOT / "benchmark/dagma/utils_new.py",
                        ROOT / "benchmark/dagma/run_gaussian_linear_dagma.py"]
    manifest = dict(family=args.family, d=100, ers=[5, 6, 7, 8], repeats=[1, 2, 3, 4, 5],
                    method="uncertainty_proj DAGMA with transferable SMNC hyperparameters",
                    device=args.device, source_hashes={str(p): digest(p) for p in source_files},
                    matched_fields=(list(LINEAR_SHARED) if args.family == "linear" else
                                    ["T", "s", "mu_init", "mu_factor", "warm_iter", "max_iter", "lr",
                                     "lambda_A_l1→lambda1", "lambda_dec_l2→lambda2", "hidden", "decoder_depth",
                                     "w_threshold→threshold"]),
                    datasets=rows,
                    note="Same Gaussian data and seeds as canonical SMNC metrics. Algorithm-specific losses/regularizers differ; no SMNC cycle or closure term is added to DAGMA.")
    manifest_text = json.dumps(manifest, sort_keys=True, allow_nan=False)
    manifest_hash = hashlib.sha256(manifest_text.encode()).hexdigest()
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError(f"Manifest mismatch at {manifest_path}; refusing to mix runs")
    if not manifest_path.exists():
        write_json(manifest_path, manifest)
    print(f"family={args.family} rows={len(rows)} output={out} device={args.device}", flush=True)
    if args.dry_run:
        for row in rows:
            print(f"ER{row['er']} m={row['m']} seed={row['seed']} cfg={row['cfg']}")
        return 0
    if not args.resume and any(out.rglob("metrics.json")):
        raise RuntimeError(f"Existing results found in {out}; pass --resume or use a new output directory")
    if args.family == "nonlinear":
        torch.set_num_threads(1)
    for row in rows:
        try:
            if args.family == "linear":
                run_linear(row, out, manifest_hash)
            else:
                run_nonlinear(row, out, manifest_hash)
        finally:
            summarize(out, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
