#!/usr/bin/env python3
"""Run the NumPy DAGMA linear baseline with SMNC-style result files.

Output layout::

    results/
      full_run.log
      noorder/
        d60_s0480_er8_result/
          run.log
          m=1/
            metrics.json
            result.pt
          ...
          m=5/
            metrics.json
            result.pt
          summary.json

The runner is resumable: an existing complete per-m result is reused when its
configuration matches. ``summary.json`` is written only after all five m
results for the group are available.
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(
    "/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear"
)
DEFAULT_OUT_DIR = SCRIPT_DIR / "results"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from linear import DagmaLinear
from utils_new import eval_dag_metrics_whole, hard_adj_topk_global


METHOD = "dagma_linear"
MODE = "noorder"
PATTERN = re.compile(
    r"dag_data_d=(\d+)_s0=(\d+)_m=(\d+)_without_standardization_gauss_linear\.pt$"
)


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for file_obj in self.files:
            file_obj.write(data)
            file_obj.flush()

    def flush(self):
        for file_obj in self.files:
            file_obj.flush()


@contextmanager
def tee_to(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a", buffering=1, encoding="utf-8")
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(old_stdout, log_file)
    sys.stderr = Tee(old_stderr, log_file)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        log_file.close()


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, torch.Tensor):
        return to_jsonable(value.detach().cpu().tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_int_filter(value):
    if value is None:
        return None
    parsed = {int(part.strip()) for part in value.split(",") if part.strip()}
    if not parsed:
        raise ValueError("Integer filter must contain at least one value")
    return parsed


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def allowed_ers_for_d(d):
    if d == 10:
        return {2, 4}
    if d == 15:
        return {2, 4, 5, 6, 7}
    return {2, 4, 5, 6, 7, 8}


def infer_er(d, s0):
    return int(np.round(float(s0) / float(d)))


def find_datasets(data_dir):
    files = sorted(
        data_dir.rglob("dag_data_d=*_s0=*_without_standardization_gauss_linear.pt")
    )
    items = []
    for path in files:
        match = PATTERN.search(path.name)
        if match is None:
            continue
        d, s0, m = (int(match.group(index)) for index in (1, 2, 3))
        er = infer_er(d, s0)
        if d in {10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100} and er in allowed_ers_for_d(d):
            items.append((d, s0, er, m, path))
    items.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return items


def mean_std(metric_rows):
    keys = sorted(metric_rows[0])
    if any(sorted(row) != keys for row in metric_rows):
        raise ValueError("Metric keys differ across m")
    means = {}
    stds = {}
    for key in keys:
        values = [row[key] for row in metric_rows]
        if any(value is None for value in values):
            means[key] = None
            stds[key] = None
            continue
        numeric = np.asarray([float(value) for value in values], dtype=np.float64)
        if not np.all(np.isfinite(numeric)):
            means[key] = None
            stds[key] = None
            continue
        means[key] = float(np.mean(numeric))
        stds[key] = float(np.std(numeric, ddof=0))
    return means, stds


def group_name(d, s0, er):
    return f"d{d}_s{s0:04d}_er{er}_result"


def validate_cached_metrics(payload, identity, cfg):
    d, s0, er, m = identity
    actual = (
        int(payload.get("d", -1)),
        int(payload.get("s0", -1)),
        int(payload.get("er", -1)),
        int(payload.get("m", -1)),
    )
    if actual != identity:
        raise ValueError(f"Cached metrics identity mismatch: {actual} != {identity}")
    if payload.get("cfg_used") != to_jsonable(cfg):
        raise ValueError(
            f"Cached metrics for d={d}, s0={s0}, er={er}, m={m} use a different cfg; "
            "use a new --out-dir instead of mixing configurations"
        )


def run_one_dataset(d, s0, er, m, dataset_path, cfg, base_seed):
    seed = int(base_seed + 1000 * m + 10 * d + s0)
    set_all_seeds(seed)

    dataset = torch.load(dataset_path, map_location="cpu", weights_only=False)
    X = dataset["X"].detach().cpu().numpy().astype(np.float64)
    W_true = dataset["W_true"].detach().cpu().numpy()
    G_true = W_true != 0
    cov = X.T @ X / float(X.shape[0])
    cov_cond = float(np.linalg.cond(cov))

    model = DagmaLinear(
        loss_type=str(cfg["loss_type"]),
        verbose=bool(cfg["verbose"]),
        dtype=np.float64,
    )
    start = time.time()
    W_est = model.fit(
        X,
        lambda1=float(cfg["lambda1"]),
        w_threshold=float(cfg["w_threshold"]),
        lr=float(cfg["lr"]),
        T=int(cfg["T"]),
        mu_init=float(cfg["mu_init"]),
        mu_factor=float(cfg["mu_factor"]),
        s=list(cfg["s"]),
        warm_iter=int(cfg["warm_iter"]),
        max_iter=int(cfg["max_iter"]),
        checkpoint=int(cfg["checkpoint"]),
        beta_1=float(cfg["beta_1"]),
        beta_2=float(cfg["beta_2"]),
    )
    elapsed = float(time.time() - start)

    G_est = np.abs(W_est) > 0
    raw = eval_dag_metrics_whole(G_true, G_est)
    A_topk = hard_adj_topk_global(torch.from_numpy(W_est), k=int(s0))
    G_topk = A_topk.detach().cpu().numpy() != 0
    topk = eval_dag_metrics_whole(G_true, G_topk)

    metrics = {
        "method": METHOD,
        "d": int(d),
        "s0": int(s0),
        "er": int(er),
        "m": int(m),
        "mode": MODE,
        "order_mode": "none",
        "used_order": False,
        "seed": seed,
        "dataset_seed": int(d * 10000 + s0 * 10 + m),
        "dataset_path": str(dataset_path),
        "time_sec": elapsed,
        "cov_cond": cov_cond,
        "exact_k": int(s0),
        "cfg_used": to_jsonable(cfg),
        "raw": to_jsonable(raw),
        "topk": to_jsonable(topk),
    }
    result = {
        **metrics,
        "metrics_raw": to_jsonable(raw),
        "metrics_topk": to_jsonable(topk),
        "A_est": torch.from_numpy(W_est.copy()),
        "A_topk": A_topk.detach().cpu(),
        "G_est": torch.from_numpy(G_est.astype(np.uint8)),
        "W_true": torch.from_numpy(W_true.copy()),
        "h_final": float(model.h_final),
        "score_final": float(model.score_final),
    }
    return metrics, result


def build_summary(group_dir, identity, expected_m, cfg):
    d, s0, er = identity
    metric_payloads = []
    missing_m = []
    for m in expected_m:
        metrics_path = group_dir / f"m={m}" / "metrics.json"
        result_path = group_dir / f"m={m}" / "result.pt"
        if not metrics_path.is_file() or not result_path.is_file():
            missing_m.append(int(m))
            continue
        payload = load_json(metrics_path)
        validate_cached_metrics(payload, (d, s0, er, m), cfg)
        metric_payloads.append(payload)

    if missing_m:
        print(f"[SUMMARY_PENDING] {group_name(d, s0, er)} missing_m={missing_m}")
        return None

    raw_mean, raw_std = mean_std([payload["raw"] for payload in metric_payloads])
    topk_mean, topk_std = mean_std([payload["topk"] for payload in metric_payloads])
    summary = {
        "method": METHOD,
        "d": int(d),
        "s0": int(s0),
        "er": int(er),
        "mode": MODE,
        "order_mode": "none",
        "order_value": None,
        "num_m_expected": len(expected_m),
        "num_m_found": len(metric_payloads),
        "missing_m": [],
        "cfg_used": to_jsonable(cfg),
        "raw_mean": raw_mean,
        "raw_std": raw_std,
        "topk_mean": topk_mean,
        "topk_std": topk_std,
    }
    summary_path = group_dir / "summary.json"
    save_json(summary_path, summary)
    print(
        f"[SUMMARY] {summary_path} raw_shd={raw_mean['shd_structural']:.3f}/"
        f"{raw_mean['shd_directed_edgewise']:.3f} topk_shd={topk_mean['shd_structural']:.3f}/"
        f"{topk_mean['shd_directed_edgewise']:.3f}"
    )
    return summary


def run_all(data_dir, out_dir, cfg, base_seed, filters, no_log):
    items = find_datasets(data_dir)
    groups = {}
    for d, s0, er, m, path in items:
        groups.setdefault((d, s0, er), []).append((m, path))
    for group_items in groups.values():
        group_items.sort(key=lambda item: item[0])

    only_d, only_s0, only_er, only_m = filters
    selected_groups = []
    for identity, group_items in sorted(groups.items()):
        d, s0, er = identity
        if only_d is not None and d not in only_d:
            continue
        if only_s0 is not None and s0 not in only_s0:
            continue
        if only_er is not None and er not in only_er:
            continue
        selected_groups.append((identity, group_items))

    print(f"[DISCOVERY] datasets={len(items)} groups={len(groups)} selected_groups={len(selected_groups)}")
    mode_dir = out_dir / MODE
    mode_dir.mkdir(parents=True, exist_ok=True)

    for (d, s0, er), group_items in selected_groups:
        expected_m = [m for m, _ in group_items]
        if expected_m != [1, 2, 3, 4, 5]:
            raise ValueError(f"Expected m=1..5 for {(d, s0, er)}, found {expected_m}")
        group_dir = mode_dir / group_name(d, s0, er)
        group_dir.mkdir(parents=True, exist_ok=True)
        context = tee_to(group_dir / "run.log") if not no_log else nullcontext()

        with context:
            print("\n" + "=" * 88)
            print(f"[GROUP] d={d} s0={s0} er={er} expected_m={expected_m}")
            print("=" * 88)
            for m, dataset_path in group_items:
                if only_m is not None and m not in only_m:
                    continue
                m_dir = group_dir / f"m={m}"
                metrics_path = m_dir / "metrics.json"
                result_path = m_dir / "result.pt"
                if metrics_path.exists() or result_path.exists():
                    if not metrics_path.is_file() or not result_path.is_file():
                        raise FileExistsError(f"Incomplete cached result under {m_dir}")
                    cached = load_json(metrics_path)
                    validate_cached_metrics(cached, (d, s0, er, m), cfg)
                    print(f"[SKIP] d={d} s0={s0} er={er} m={m} complete cached result")
                    continue

                print(f"[RUN] d={d} s0={s0} er={er} m={m} dataset={dataset_path.name}")
                metrics, result = run_one_dataset(d, s0, er, m, dataset_path, cfg, base_seed)
                m_dir.mkdir(parents=True, exist_ok=False)
                torch.save(result, result_path)
                save_json(metrics_path, metrics)
                print(
                    f"[RESULT] m={m} time={metrics['time_sec']:.3f}s "
                    f"raw={metrics['raw']['shd_structural']:.0f}/"
                    f"{metrics['raw']['shd_directed_edgewise']:.0f} "
                    f"topk={metrics['topk']['shd_structural']:.0f}/"
                    f"{metrics['topk']['shd_directed_edgewise']:.0f}"
                )

            build_summary(group_dir, (d, s0, er), expected_m, cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--only-d", type=str)
    parser.add_argument("--only-s0", type=str)
    parser.add_argument("--only-er", type=str)
    parser.add_argument("--only-m", type=str)
    parser.add_argument("--no-log", action="store_true")

    # Effective configuration used by gaussian_linear_dagma_outdefault.
    parser.add_argument("--lambda1", type=float, default=0.03)
    parser.add_argument("--w-threshold", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--warm-iter", type=int, default=20000)
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--mu-init", type=float, default=1.0)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=float, nargs="+", default=[1.0, 0.9, 0.8, 0.7, 0.6])
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--beta1", type=float, default=0.99)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "method": METHOD,
        "loss_type": "l2",
        "dtype": "float64",
        "lambda1": float(args.lambda1),
        "w_threshold": float(args.w_threshold),
        "lr": float(args.lr),
        "warm_iter": int(args.warm_iter),
        "max_iter": int(args.max_iter),
        "T": int(args.T),
        "mu_init": float(args.mu_init),
        "mu_factor": float(args.mu_factor),
        "s": [float(value) for value in args.s],
        "checkpoint": int(args.checkpoint),
        "beta_1": float(args.beta1),
        "beta_2": float(args.beta2),
        "verbose": bool(args.verbose),
    }
    filters = (
        parse_int_filter(args.only_d),
        parse_int_filter(args.only_s0),
        parse_int_filter(args.only_er),
        parse_int_filter(args.only_m),
    )

    print(f"[INFO] timestamp={datetime.now().isoformat(timespec='seconds')}")
    print(f"[INFO] script={SCRIPT_DIR}")
    print(f"[INFO] data_dir={data_dir}")
    print(f"[INFO] out_dir={out_dir}")
    print(f"[INFO] cfg={cfg}")
    print(f"[INFO] filters={filters}")

    if args.no_log:
        run_all(data_dir, out_dir, cfg, args.base_seed, filters, no_log=True)
        return

    with tee_to(out_dir / "full_run.log"):
        run_all(data_dir, out_dir, cfg, args.base_seed, filters, no_log=False)


if __name__ == "__main__":
    main()
