#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run DAGMA (nonlinear) on gaussian_nonlinear datasets and save outputs in a JSON/PT layout
similar to run_differentiable_gaussian_linear.py.

Expected output layout (default):
.../SMNC_proj/benchmark/dagma/results_nonlinear/
  noorder/
    d10_s020_er2_result/
      run.log
      summary.json
      m=1/
        metrics.json
        result.pt
      m=2/
        ...
  full_run.log
"""

import argparse
import json
import random
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# =============================================================================
# Paths (robust to Slurm / different cwd)  -- matches your linear script style
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]

DATA_DIR = PROJECT_DIR / "data" / "synthetic" / "gauss_nonlinear"
OUT_DIR = SCRIPT_DIR / "results_nonlinear"

# Support both direct execution and python -m benchmark.dagma.run_gaussian_nonlinear_dagma.
if __package__:
    from .nonlinear import DagmaNonlinear, DagmaMLP
    from .utils_new import hard_adj_topk_global_t, eval_dag_metrics_whole
else:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from nonlinear import DagmaNonlinear, DagmaMLP
    from utils_new import hard_adj_topk_global_t, eval_dag_metrics_whole


# =============================================================================
# Filename pattern
# =============================================================================
PAT = re.compile(
    r"dag_data_d=(\d+)_s0=(\d+)_m=(\d+)_without_standardization_gauss_nonlinear\.pt$"
)


# =============================================================================
# Logging helpers
# =============================================================================
class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data: str):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


@contextmanager
def tee_to(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w", buffering=1, encoding="utf-8")  # line-buffered
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = Tee(old_out, logf)  # type: ignore
    sys.stderr = Tee(old_err, logf)  # type: ignore
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        logf.close()


# =============================================================================
# Reproducibility
# =============================================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Dataset filtering (match your linear script behavior)
# =============================================================================
def allowed_ers_for_d(d: int):
    if d == 10:
        return {2, 4}
    if d == 15:
        return {2, 4, 5, 6, 7}
    return {2, 4, 5, 6, 7, 8}


def infer_er(d: int, s0: int) -> int:
    return int(np.round(float(s0) / float(d)))


def find_datasets(data_dir: Path) -> List[Tuple[int, int, int, int, Path]]:
    files = sorted(data_dir.rglob("dag_data_d=*_s0=*_without_standardization_gauss_nonlinear.pt"))
    items: List[Tuple[int, int, int, int, Path]] = []
    for p in files:
        m = PAT.search(p.name)
        if not m:
            continue
        d = int(m.group(1))
        s0 = int(m.group(2))
        mid = int(m.group(3))
        er = infer_er(d, s0)
        # keep same (d, er) filtering as your linear runner for consistency
        if d in {10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100} and er in allowed_ers_for_d(d):
            items.append((d, s0, er, mid, p))
    items.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return items


# =============================================================================
# Metrics aggregation
# =============================================================================
def _stack_metrics(metrics_list: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    if len(metrics_list) == 0:
        return [], {}
    keys = sorted(metrics_list[0].keys())
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        out[k] = np.array([float(m[k]) for m in metrics_list], dtype=np.float64)
    return keys, out


def _mean_std(per_key: Dict[str, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float]]:
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for k, v in per_key.items():
        mean[k] = float(np.mean(v))
        std[k] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return mean, std


def _print_one(header: str, m_raw: Dict[str, Any], m_topk: Dict[str, Any]) -> None:
    print(header)
    print(
        f"  RAW : pair_shd={m_raw['shd_structural']:.0f} f1={m_raw['f1']:.4g} "
        f"dir_shd={m_raw['shd_directed_edgewise']:.0f} f1_dir={m_raw['f1_dir']:.4g} pred_dir={m_raw['pred_size_dir']:.0f}"
    )
    print(
        f"  TOPK: pair_shd={m_topk['shd_structural']:.0f} f1={m_topk['f1']:.4g} "
        f"dir_shd={m_topk['shd_directed_edgewise']:.0f} f1_dir={m_topk['f1_dir']:.4g} pred_dir={m_topk['pred_size_dir']:.0f}"
    )


def _print_mean_std(title: str, mean: Dict[str, float], std: Dict[str, float]) -> None:
    print(f"\n{title}")
    for k in sorted(mean.keys()):
        print(f"  {k:24s} mean={mean[k]:.6g} std={std[k]:.6g}")


# =============================================================================
# Core runner
# =============================================================================
def _parse_hidden_dims(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return [10]
    parts = [p.strip() for p in s.split(",") if p.strip()]
    dims = [int(p) for p in parts]
    if len(dims) == 0:
        dims = [10]
    return dims


@torch.no_grad()
def _to_numpy_bool(x: np.ndarray) -> np.ndarray:
    return (x != 0)


def run_one_dataset(
    d: int,
    s0: int,
    er: int,
    mid: int,
    dataset_path: Path,
    cfg: dict,
    base_seed: int,
    device: torch.device,
):
    # deterministic + per-m distinct seed (same pattern as your linear script)
    seed = int(base_seed + 1000 * mid + 10 * d + s0)
    set_all_seeds(seed)

    # load
    dataset = torch.load(dataset_path, map_location="cpu")
    X = dataset["X"].detach()
    W_true = dataset["W_true"].detach()
    G_true_struct = (W_true.cpu().numpy() != 0)

    # move to device
    X = X.to(device=device, dtype=torch.float64)

    # build model
    hidden_dims = list(cfg["hidden_dims"])
    dims = [int(d)] + [int(h) for h in hidden_dims] + [1]
    eq_model = DagmaMLP(dims=dims, bias=bool(cfg["bias"]), dtype=torch.double).to(device)

    dagma = DagmaNonlinear(eq_model, verbose=bool(cfg["verbose"]), dtype=torch.double)

    # fit
    t0 = time.time()
    W_thr = dagma.fit(
        X,
        lambda1=float(cfg["lambda1"]),
        lambda2=float(cfg["lambda2"]),
        T=int(cfg["T"]),
        mu_init=float(cfg["mu_init"]),
        mu_factor=float(cfg["mu_factor"]),
        s=list(cfg["s"]),
        warm_iter=int(cfg["warm_iter"]),
        max_iter=int(cfg["max_iter"]),
        lr=float(cfg["lr"]),
        w_threshold=float(cfg["w_threshold"]),
        checkpoint=int(cfg["checkpoint"]),
    )
    dt = time.time() - t0

    # full weighted adjacency (unthresholded), for topk selection / saving
    W_full = dagma.model.fc1_to_adj()

    # metrics
    G_hat = (np.abs(W_thr) > 0)
    m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)

    # topk: use W_full so it always has enough ranking signal
    W_full_t = torch.from_numpy(W_full).to(torch.float64)
    A_topk = hard_adj_topk_global_t(W_full_t, k=int(s0))
    G_hat_topk = (A_topk.detach().cpu().numpy() != 0)
    m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)

    # some extra scalar diagnostics (optional)
    try:
        s_last = float(cfg["s"][-1]) if isinstance(cfg["s"], (list, tuple)) and len(cfg["s"]) > 0 else float(cfg["s"])
        h_final = float(dagma.model.h_func(s_last).detach().cpu().item())
    except Exception:
        h_final = None

    return {
        "seed": seed,
        "time_sec": float(dt),
        "W_thr": W_thr,
        "W_full": W_full,
        "A_topk": A_topk.detach().cpu().numpy(),
        "G_hat": G_hat,
        "m_raw": m_raw,
        "m_topk": m_topk,
        "W_true": W_true.cpu().numpy(),
        "G_true_struct": G_true_struct,
        "dataset_path": str(dataset_path),
        "cfg": cfg,
        "h_final": h_final,
        "dims": dims,
        "model_state_dict": {k: v.detach().cpu() for k, v in dagma.model.state_dict().items()},
    }


def run_all_experiments_over_m(
    data_dir: Path,
    out_dir: Path,
    cfg: dict,
    *,
    base_seed: int = 0,
    no_log: bool = False,
    device: Optional[torch.device] = None,
    only_d: Optional[int] = None,
    only_s0: Optional[int] = None,
    only_m: Optional[List[int]] = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items_all = find_datasets(data_dir)
    print(f"Found {len(items_all)} datasets under: {data_dir}")

    # apply filters
    items: List[Tuple[int, int, int, int, Path]] = []
    only_m_set = set(map(int, only_m)) if only_m is not None else None
    for d, s0, er, mid, p in items_all:
        if (only_d is not None) and (int(d) != int(only_d)):
            continue
        if (only_s0 is not None) and (int(s0) != int(only_s0)):
            continue
        if (only_m_set is not None) and (int(mid) not in only_m_set):
            continue
        items.append((d, s0, er, mid, p))

    if len(items) == 0:
        print("[WARN] No dataset files matched filters. Check DATA_DIR / filename pattern / filters.")
        return

    # group by (d, s0, er)
    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    for d, s0, er, mid, p in items:
        groups.setdefault((d, s0, er), []).append((mid, p))
    for k in groups:
        groups[k].sort(key=lambda x: x[0])

    mode = "noorder"
    mode_dir = out_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"MODE = {mode}  |  output -> {mode_dir}")
    print("=" * 80)

    for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        group_dir = mode_dir / f"d{d}_s{s0:03d}_er{er}_result"
        group_dir.mkdir(parents=True, exist_ok=True)
        group_log = group_dir / "run.log"

        # tee logging (same behavior as linear runner)
        ctx = (contextmanager(lambda: (yield))()) if no_log else tee_to(group_log)

        with ctx:
            print("\n" + "-" * 80)
            print(f"[GROUP] d={d}  s0={s0}  er={er}  (#datasets m={len(m_list)})")
            if not no_log:
                print(f"[GROUP_LOG] -> {group_log}")
            print(f"[DEVICE] {device}")
            print(f"[CFG] {cfg}")
            print("-" * 80)

            m_metrics_raw: List[Dict[str, Any]] = []
            m_metrics_topk: List[Dict[str, Any]] = []

            for idx, (mid, dataset_path) in enumerate(m_list, start=1):
                out = run_one_dataset(d, s0, er, mid, dataset_path, cfg, base_seed, device)

                m_raw = out["m_raw"]
                m_topk = out["m_topk"]
                m_metrics_raw.append(m_raw)
                m_metrics_topk.append(m_topk)

                # per-m directory
                m_dir = group_dir / f"m={mid}"
                m_dir.mkdir(parents=True, exist_ok=True)

                # metrics.json (human-friendly)
                metrics_payload = {
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "m": int(mid),
                    "seed": int(out["seed"]),
                    "dataset_path": out["dataset_path"],
                    "time_sec": float(out["time_sec"]),
                    "device": str(device),
                    "dims": list(map(int, out["dims"])),
                    "h_final": out["h_final"],
                    "nnz_thr": int((np.abs(out["W_thr"]) > 0).sum()),
                    "nnz_topk": int((out["A_topk"] != 0).sum()),
                    "cfg": {
                        k: (list(v) if isinstance(v, (tuple, list)) else v)
                        for k, v in out["cfg"].items()
                    },
                    "raw": {k: float(m_raw[k]) for k in m_raw.keys()},
                    "topk": {k: float(m_topk[k]) for k in m_topk.keys()},
                }
                with open(m_dir / "metrics.json", "w", encoding="utf-8") as f:
                    json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

                # result.pt (tensors + arrays, easy to reload)
                torch.save(
                    {
                        "d": int(d),
                        "s0": int(s0),
                        "er": int(er),
                        "m": int(mid),
                        "seed": int(out["seed"]),
                        "dataset_path": out["dataset_path"],
                        "time_sec": float(out["time_sec"]),
                        "device": str(device),
                        "dims": list(map(int, out["dims"])),
                        "h_final": out["h_final"],
                        "cfg": out["cfg"],
                        "metrics_raw": out["m_raw"],
                        "metrics_topk": out["m_topk"],
                        "A_est_thr": torch.from_numpy(out["W_thr"]).float(),
                        "A_est_full": torch.from_numpy(out["W_full"]).float(),
                        "A_topk": torch.from_numpy(out["A_topk"]).float(),
                        "G_est_thr": torch.from_numpy(out["G_hat"].astype(np.uint8)),
                        "W_true": torch.from_numpy(out["W_true"]).float(),
                        "model_state_dict": out["model_state_dict"],
                    },
                    m_dir / "result.pt",
                )

                _print_one(
                    f"[m={mid}/{len(m_list)}] nnz_thr={metrics_payload['nnz_thr']}  time={out['time_sec']:.2f}s",
                    m_raw,
                    m_topk,
                )

            # ---- aggregate over m, save summary.json ----
            keys_raw, per_key_raw = _stack_metrics(m_metrics_raw)
            keys_topk, per_key_topk = _stack_metrics(m_metrics_topk)

            mean_raw, std_raw = _mean_std(per_key_raw)
            mean_topk, std_topk = _mean_std(per_key_topk)

            summary = {
                "d": int(d),
                "s0": int(s0),
                "er": int(er),
                "num_m": int(len(m_list)),
                "mode": mode,
                "device": str(device),
                "cfg": {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in cfg.items()},
                "raw_mean": mean_raw,
                "raw_std": std_raw,
                "topk_mean": mean_topk,
                "topk_std": std_topk,
            }
            with open(group_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

            _print_mean_std("[RAW] mean/std over m", mean_raw, std_raw)
            _print_mean_std("[TOPK] mean/std over m", mean_topk, std_topk)

            print(f"\nSaved group dir: {group_dir}")
            print(f"  log     -> {group_log}")
            print(f"  per-m   -> {group_dir}/m=*/(metrics.json,result.pt)")
            print(f"  summary -> {group_dir}/summary.json")


def main():
    global DATA_DIR, OUT_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--no-log", action="store_true", help="disable Tee logging to file")

    # device
    parser.add_argument("--device", type=str, default=None, help="cpu / cuda / cuda:0 ... (default: auto)")

    # filters (like your differentiable runner)
    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='comma list like "1,2,3,4,5"')

    # model arch
    parser.add_argument("--hidden-dims", type=str, default="10", help='comma list, e.g. "10" or "10,10"')
    parser.add_argument("--no-bias", action="store_true", help="disable bias in MLP layers")

    # DAGMA nonlinear hyperparams (defaults from your DagmaNonlinear.fit signature)
    parser.add_argument("--lambda1", type=float, default=0.02)
    parser.add_argument("--lambda2", type=float, default=0.005)
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--mu-init", type=float, default=0.1)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=float, nargs="+", default=[1.0])
    parser.add_argument("--warm-iter", type=int, default=int(1e4))
    parser.add_argument("--max-iter", type=int, default=int(1e4))
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--w-threshold", type=float, default=0.3)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--verbose", action="store_true", help="print DAGMA inner logs")

    args = parser.parse_args()

    # resolve paths
    DATA_DIR = args.data_dir.resolve()
    OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"DATA_DIR not found: {DATA_DIR}")

    # device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # only_m parse
    only_m = None
    if args.only_m:
        only_m = [int(x) for x in args.only_m.split(",") if x.strip()]

    hidden_dims = _parse_hidden_dims(args.hidden_dims)

    cfg = dict(
        hidden_dims=hidden_dims,
        bias=(not bool(args.no_bias)),
        lambda1=float(args.lambda1),
        lambda2=float(args.lambda2),
        T=int(args.T),
        mu_init=float(args.mu_init),
        mu_factor=float(args.mu_factor),
        s=list(map(float, args.s)),
        warm_iter=int(args.warm_iter),
        max_iter=int(args.max_iter),
        lr=float(args.lr),
        w_threshold=float(args.w_threshold),
        checkpoint=int(args.checkpoint),
        verbose=bool(args.verbose),
    )

    print(f"[INFO] cwd      = {Path.cwd()}")
    print(f"[INFO] script   = {SCRIPT_DIR}")
    print(f"[INFO] DATA_DIR = {DATA_DIR}")
    print(f"[INFO] OUT_DIR  = {OUT_DIR}")
    print(f"[INFO] device   = {device}")
    print(f"[INFO] cfg      = {cfg}")
    print(f"[INFO] filters  = only_d={args.only_d} only_s0={args.only_s0} only_m={only_m}")

    if args.no_log:
        run_all_experiments_over_m(
            DATA_DIR,
            OUT_DIR,
            cfg,
            base_seed=int(args.base_seed),
            no_log=True,
            device=device,
            only_d=args.only_d,
            only_s0=args.only_s0,
            only_m=only_m,
        )
        return

    full_log = OUT_DIR / "full_run.log"
    with tee_to(full_log):
        print(f"[INFO] cwd      = {Path.cwd()}")
        print(f"[INFO] script   = {SCRIPT_DIR}")
        print(f"[INFO] DATA_DIR = {DATA_DIR}")
        print(f"[INFO] OUT_DIR  = {OUT_DIR}")
        print(f"[INFO] device   = {device}")
        print(f"[INFO] cfg      = {cfg}")
        print(f"[INFO] filters  = only_d={args.only_d} only_s0={args.only_s0} only_m={only_m}")
        run_all_experiments_over_m(
            DATA_DIR,
            OUT_DIR,
            cfg,
            base_seed=int(args.base_seed),
            no_log=False,
            device=device,
            only_d=args.only_d,
            only_s0=args.only_s0,
            only_m=only_m,
        )

    print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()
