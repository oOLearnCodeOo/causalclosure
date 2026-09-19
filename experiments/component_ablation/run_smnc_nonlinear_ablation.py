"""Paired nonlinear DAGMA/raw-closure/SMNC experiments on existing .pt data."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import torch

from run_smnc_linear_ablation import digest_file, evaluate, fingerprint, json_write, load_dataset, write_csv
from smnc_nonlinear_ablation import (LABELS, VARIANTS, NonlinearConfig, NonlinearMLP,
    NonlinearSolver, fit_official_dagma, validate_official_config, variant_config)


def discover(root, pattern, dims, ers, seeds, all_data):
    found, seen = [], set()
    for path in sorted(root.rglob(pattern)):
        if not path.is_file() or path.suffix != ".pt":
            continue
        tok = {k: re.search(rf"(?:^|_){k}=(\d+)(?=_|\.|$)", path.name) for k in ("d", "s0", "m", "er")}
        if any(tok[k] is None for k in ("d", "s0", "m")):
            continue
        d, s0, mid = (int(tok[k].group(1)) for k in ("d", "s0", "m"))
        if d < 2 or s0 % d:
            raise ValueError(f"Expected d>=2 and integer s0/d: {path}")
        er = s0 // d
        if not all_data and not (d in dims and er in ers and mid in seeds):
            continue
        if tok["er"] and int(tok["er"].group(1)) != er:
            raise ValueError(f"Inconsistent ER token: {path}")
        key = d, s0, mid
        if key in seen:
            raise ValueError(f"Duplicate nonlinear dataset {key}; narrow --data-dir")
        seen.add(key)
        found.append(dict(d=d, s0=s0, er=er, m=mid, path=str(path.resolve())))
    return sorted(found, key=lambda r: (r["d"], r["er"], r["m"]))


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        t = value.detach().cpu().contiguous()
        h.update(json.dumps([key, str(t.dtype), list(t.shape)]).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def summarize(root, manifest, records):
    keys = ("d", "s0", "er", "m", "variant")
    index = {tuple(r[k] for k in keys): r for r in records}
    if len(index) != len(records):
        raise ValueError("Duplicate records")
    expected = [(*[d[k] for k in keys[:-1]], v) for d in manifest["datasets"] for v in manifest["variants"]]
    if not set(index) <= set(expected):
        raise ValueError("Run record not in nonlinear manifest")
    if any(r["status"] not in ("success", "failed") for r in records):
        raise ValueError("Unexpected run status")
    counts, per_run, summary = [], [], []
    for d, s0, er, variant in sorted({(k[0], k[1], k[2], k[4]) for k in expected}):
        ks = [k for k in expected if (k[0], k[1], k[2], k[4]) == (d, s0, er, variant)]
        states = [index[k]["status"] if k in index else "pending" for k in ks]
        count = dict(d=d, s0=s0, er=er, variant=variant, n_expected=len(ks),
                     n_success=states.count("success"), n_failed=states.count("failed"), n_pending=states.count("pending"))
        counts.append(count)
        for view in ("raw", "topk"):
            valid = [index[k] for k in ks if k in index and index[k]["status"] == "success"]
            row = {**count, "view": view}
            for r in valid:
                per_run.append({**{k: r[k] for k in keys}, "view": view, **r[view], "runtime_seconds": r["runtime_seconds"]})
            for metric in ("shd_directed_edgewise", "f1_dir", "is_dag", "runtime_seconds"):
                vals = np.array([r[metric] if metric == "runtime_seconds" else r[view][metric] for r in valid], dtype=float)
                row[metric + "_mean"] = float(vals.mean()) if len(vals) else None
                row[metric + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
            summary.append(row)
    pairs, summaries = [], []
    contrasts = [("dagma", "closure_raw", "closure"), ("closure_raw", "smnc", "normalization"),
                 ("dagma_official", "dagma", "implementation_check")]
    for left, right, component in contrasts:
        if not {left, right} <= set(manifest["variants"]):
            continue
        for d, s0, er in sorted({k[:3] for k in expected}):
            mids = sorted({k[3] for k in expected if k[:3] == (d, s0, er)})
            valid, failed, pending = [], 0, 0
            for mid in mids:
                a, b = (index.get((d, s0, er, mid, v)) for v in (left, right))
                if any(r is not None and r["status"] == "failed" for r in (a, b)):
                    failed += 1
                elif any(r is None for r in (a, b)):
                    pending += 1
                else:
                    valid.append((mid, a, b))
            for view in ("raw", "topk"):
                group = []
                for mid, a, b in valid:
                    row = dict(d=d, s0=s0, er=er, m=mid, before=left, after=right, component=component, view=view,
                               dshd_improvement=a[view]["shd_directed_edgewise"] - b[view]["shd_directed_edgewise"],
                               f1_improvement=b[view]["f1_dir"] - a[view]["f1_dir"])
                    pairs.append(row)
                    group.append(row)
                row = dict(d=d, s0=s0, er=er, before=left, after=right, component=component, view=view,
                           n_expected=len(mids), n_paired=len(valid), n_failed_pair=failed, n_pending_pair=pending)
                for metric in ("dshd_improvement", "f1_improvement"):
                    vals = np.array([p[metric] for p in group])
                    row[metric + "_mean"] = float(vals.mean()) if len(vals) else None
                    row[metric + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
                summaries.append(row)
    for name, rows in (("per_run", per_run), ("counts", counts), ("summary", summary),
                       ("paired_differences", pairs), ("paired_summary", summaries)):
        write_csv(root / (name + ".csv"), rows)
    json_write(root / "run_status.json", dict(planned=len(expected), recorded=len(records),
        success=sum(r["status"] == "success" for r in records), failed=sum(r["status"] == "failed" for r in records),
        pending=len(expected) - len(records)))


@contextlib.contextmanager
def writer_lock(root):
    path = root / ".writer.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"Output directory locked: {path}; remove only after confirming no active writer") from exc
    try:
        with os.fdopen(fd, "w") as f:
            f.write(f"pid={os.getpid()}\n")
        yield
    finally:
        path.unlink(missing_ok=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--file-glob", default="*nonlinear*.pt", help="Explicit override required for custom filenames")
    p.add_argument("--out-dir", type=Path, default=Path("gaussian_nonlinear_component_ablation"))
    p.add_argument("--dims", type=int, nargs="+", default=[60, 90])
    p.add_argument("--ers", type=int, nargs="+", default=[2, 8])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Dataset m IDs")
    p.add_argument("--all-data", action="store_true", help="Ignore dims/ers/seeds; use every discovered nonlinear file")
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--variants", nargs="+", choices=(*VARIANTS, "dagma_official"), default=list(VARIANTS))
    p.add_argument("--include-official-dagma", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--threshold", type=float, default=.2)
    p.add_argument("--base-seed", type=int, default=20260918)
    for flag in ("resume", "dry-run", "smoke", "trust-pickle", "continue-on-error"):
        p.add_argument("--" + flag, action="store_true")
    default = NonlinearConfig()
    for f in fields(default):
        if f.name in ("s", "smnc_gamma"):
            continue
        val = getattr(default, f.name)
        kw = dict(action=argparse.BooleanOptionalAction) if isinstance(val, bool) else dict(type=type(val))
        p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, default=val, **kw)
    p.add_argument("--s", type=float, nargs="+", default=[1.], help="One value repeats T times; otherwise supply T values")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.threads < 1 or not math.isfinite(args.threshold) or args.threshold < 0:
        raise ValueError("Invalid thread count or threshold")
    if args.device == "cuda" and not args.dry_run and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kw = {f.name: getattr(args, f.name) for f in fields(NonlinearConfig) if hasattr(args, f.name)}
    kw["s"] = tuple(args.s * args.T if len(args.s) == 1 else args.s)
    base = NonlinearConfig(**kw)
    variants = list(dict.fromkeys(args.variants))
    if args.include_official_dagma and "dagma_official" not in variants:
        variants.append("dagma_official")
    root = args.out_dir.resolve()
    if args.smoke:
        if args.data_dir or args.all_data:
            raise ValueError("Smoke must not be mixed with real data")
        args.data_dir = root / "smoke_data"
        args.data_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(321)
        w, x = np.zeros((6, 6)), rng.normal(scale=.6, size=(128, 6))
        for i, j in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5)):
            w[i, j] = .8
        for j in range(6):
            x[:, j] += np.tanh(x @ w[:, j])
        path = args.data_dir / "dag_data_d=6_s0=6_m=1_gauss_nonlinear.pt"
        if not path.exists():
            torch.save(dict(X=torch.tensor(x), W_true=torch.tensor(w)), path)
        args.dims, args.ers, args.seeds = [6], [1], [1]
        base = replace(base, T=2, s=(1., 1.), hidden=4, warm_iter=5, max_iter=5, checkpoint=5)
    base.validate()
    configs = {v: variant_config(base, v) for v in variants}
    if "dagma_official" in configs:
        validate_official_config(configs["dagma_official"])
    if args.data_dir is None or not args.data_dir.is_dir():
        raise ValueError("Supply the Gaussian nonlinear data directory")
    data = discover(args.data_dir, args.file_glob, args.dims, args.ers, args.seeds, args.all_data)
    if not data:
        raise ValueError("No nonlinear files matched; check directory and --file-glob")
    if not args.all_data and not args.allow_incomplete:
        expected = {(d, d * er, m) for d in args.dims for er in args.ers for m in args.seeds}
        actual = {(r["d"], r["s0"], r["m"]) for r in data}
        if actual != expected:
            raise ValueError(f"Missing requested datasets: {sorted(expected - actual)}")
    print(f"{'SMOKE' if args.smoke else 'NONLINEAR'}: {len(data)} datasets x {len(variants)} variants = {len(data)*len(variants)} fits")
    print(json.dumps(dict(configs={v: asdict(c) for v, c in configs.items()}, datasets=data), indent=2))
    if args.dry_run:
        return 0  # filename plan only, not tensor/graph validation
    src = Path(__file__).resolve().parent
    sources = {n: digest_file(src / n) for n in ("smnc_nonlinear_ablation.py", "run_smnc_nonlinear_ablation.py",
                                               "smnc_linear_ablation.py", "run_smnc_linear_ablation.py")}
    packages = dict(torch=torch.__version__, numpy=np.__version__, python=platform.python_version())
    if "dagma_official" in variants:
        try:
            packages["dagma"] = importlib.metadata.version("dagma")
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError("Install official dagma for --include-official-dagma; no substitute is used") from exc
        import dagma.nonlinear as official
        import dagma.locally_connected as local
        sources["official_nonlinear"] = digest_file(Path(official.__file__))
        sources["official_locally_connected"] = digest_file(Path(local.__file__))
    manifest = json.loads(json.dumps(dict(family="nonlinear_induced", configs={v: asdict(c) for v, c in configs.items()},
        variants=variants, threshold=args.threshold, seed=args.base_seed, smoke=args.smoke, sources=sources,
        environment=dict(packages=packages, device=args.device, cuda=torch.version.cuda, threads=args.threads,
                         gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None, tf32=False),
        datasets=[{**r, "sha256": digest_file(Path(r["path"]))} for r in data])))
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        mf = root / "manifest.json"
        if mf.exists():
            if not args.resume or json.loads(mf.read_text()) != manifest:
                raise RuntimeError("Resume requires an identical manifest; use a new out-dir after code/config/data changes")
        else:
            if any(p.name not in (".writer.lock", "smoke_data") for p in root.iterdir()):
                raise RuntimeError("Nonempty output directory without its manifest")
            json_write(mf, manifest)
        experiment = fingerprint(manifest)
        records = []
        for info in manifest["datasets"]:
            seed = args.base_seed + 1000 * info["m"] + 10 * info["d"] + info["s0"]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                model = NonlinearMLP(info["d"], base)
            initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ihash = state_hash(initial)
            data_error = None
            try:
                x, truth = load_dataset(info, args.trust_pickle)
                x = x.to(args.device)
            except Exception as exc:
                data_error = exc
            for variant, cfg in configs.items():
                dest = root / f"d{info['d']}_s0{info['s0']}_er{info['er']}" / f"m={info['m']}" / variant
                dest.mkdir(parents=True, exist_ok=True)
                mp, rp = dest / "metrics.json", dest / "result.pt"
                rec = {**{k: info[k] for k in ("d", "s0", "er", "m")}, "variant": variant,
                       "label": LABELS[variant], "status": "failed", "experiment_id": experiment,
                       "config": asdict(cfg), "initial_state_sha256": ihash, "seed": seed, "smoke": args.smoke}
                if args.resume and mp.exists():
                    old = json.loads(mp.read_text())
                    if old.get("experiment_id") != experiment or old.get("initial_state_sha256") != ihash:
                        raise RuntimeError(f"Stale run: {mp}")
                    if old["status"] == "success":
                        if not rp.exists() or digest_file(rp) != old.get("result_sha256"):
                            raise RuntimeError(f"Corrupted result: {rp}")
                        records.append(old)
                        continue
                solver = None
                try:
                    if data_error is not None:
                        raise RuntimeError(f"Dataset validation failed: {data_error}") from data_error
                    with (dest / "train.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        if args.device == "cuda":
                            torch.cuda.synchronize()
                        started = time.perf_counter()
                        if variant == "dagma_official":
                            a, audit, trained = fit_official_dagma(x, cfg, initial)
                        else:
                            solver = NonlinearSolver(cfg, args.device, verbose=True)
                            a = solver.fit(x, initial)
                            trained = {k: v.detach().cpu().clone() for k, v in solver.model.state_dict().items()}
                            audit = dict(attempts=solver.attempts, history=solver.history, total_updates=solver.total_updates,
                                         closure_grad_evals=solver.closure_grad_evals, diagonal_max=solver.diagonal_max, device=args.device)
                        if args.device == "cuda":
                            torch.cuda.synchronize()
                        elapsed = time.perf_counter() - started
                        raw, top, ar, at = evaluate(a, truth, args.threshold, info["s0"])
                        payload = dict(A_continuous=a.detach().cpu(), A_thresholded=torch.tensor(ar), A_topk=torch.tensor(at),
                                       model_state=trained, initial_state=initial, config=asdict(cfg), audit=audit,
                                       experiment_id=experiment, initial_state_sha256=ihash)
                        if solver is not None:
                            payload["G_induced"] = solver.G_est.detach().cpu()
                        temp = rp.with_suffix(".tmp")
                        torch.save(payload, temp)
                        temp.replace(rp)
                        rec.update(status="success", raw=raw, topk=top, runtime_seconds=elapsed,
                                   audit=audit, result_sha256=digest_file(rp))
                    json_write(mp, rec)
                    print(f"DONE {variant} d={info['d']} er={info['er']} m={info['m']}: dSHD={raw['shd_directed_edgewise']} F1={raw['f1_dir']:.4f}", flush=True)
                except Exception as exc:
                    rec.update(error=repr(exc), traceback=traceback.format_exc(), attempts=solver.attempts if solver else [])
                    json_write(mp, rec)
                    records.append(rec)
                    summarize(root, manifest, records)
                    if not args.continue_on_error:
                        raise
                    print(f"FAILED {variant}: {exc}", file=sys.stderr, flush=True)
                    continue
                records.append(rec)
                summarize(root, manifest, records)
        summarize(root, manifest, records)
        return int(any(r["status"] != "success" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
