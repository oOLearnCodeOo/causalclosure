#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


_RE_D = re.compile(r"d=(\d+)")
_RE_S0 = re.compile(r"s0=(\d+)")
_RE_ER = re.compile(r"er=(\d+)")
_RE_M = re.compile(r"m=(\d+)")


class _Tee:
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


@contextmanager
def tee_to(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = _Tee(old_stdout, log_file)  # type: ignore[assignment]
        sys.stderr = _Tee(old_stderr, log_file)  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


@contextmanager
def limit_threads(num_threads: int):
    """Use threadpoolctl when available; otherwise rely on shell environment variables."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    with threadpool_limits(limits=int(num_threads)):
        yield


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the official linear NOTEARS implementation on the Gaussian-linear "
            ".pt datasets used by run_differentiable_order_wg_newv2_debug.py."
        )
    )
    parser.add_argument(
        "--notears-root",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/benchmark/notears"),
        help="Root of the cloned xunzheng/notears repository.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            "/scratch/sfeng51/uncertainty_proj/"
            "Reachability_Continuous/data_experiment/gauss_linear"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/benchmark/notears_linear_output"),
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--default-er",
        type=int,
        default=None,
        help="ER value used only when it cannot be parsed or inferred from the filename.",
    )

    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='Comma list, e.g. "1,2,3".')

    parser.add_argument("--lambda1", type=float, default=0.1)
    parser.add_argument(
        "--loss-type",
        type=str,
        default="l2",
        choices=["l2", "logistic", "poisson"],
    )
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--h-tol", type=float, default=1e-8)
    parser.add_argument("--rho-max", type=float, default=1e16)
    parser.add_argument(
        "--w-threshold",
        type=float,
        default=0.3,
        help=(
            "Post-estimation edge threshold. The official optimizer is called with "
            "w_threshold=0 so that the unthresholded W_raw can also be saved."
        ),
    )

    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--save-csv", action="store_true")
    return parser.parse_args()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def safe_torch_load(path: Path, map_location: Any = "cpu") -> Dict[str, Any]:
    try:
        obj = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location=map_location)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected a dict in {path}, got {type(obj).__name__}.")
    return obj


def to_numpy_float64(value: Any, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got shape={array.shape}.")
    return array


def parse_int(pattern: re.Pattern[str], text: str) -> Optional[int]:
    match = pattern.search(text)
    return int(match.group(1)) if match else None


def infer_er(d: int, s0: int, default_er: Optional[int]) -> int:
    if d > 0:
        return int(round(float(s0) / float(d)))
    if default_er is not None:
        return int(default_er)
    raise ValueError(f"Cannot infer ER from d={d}, s0={s0}.")


def find_datasets(
    data_dir: Path,
    recursive: bool,
    default_er: Optional[int],
) -> List[Tuple[int, int, int, int, Path]]:
    paths = sorted(data_dir.rglob("*.pt")) if recursive else sorted(data_dir.glob("*.pt"))
    datasets: List[Tuple[int, int, int, int, Path]] = []
    for path in paths:
        name = path.name
        d = parse_int(_RE_D, name)
        s0 = parse_int(_RE_S0, name)
        mid = parse_int(_RE_M, name)
        er = parse_int(_RE_ER, name)
        if d is None or s0 is None or mid is None:
            continue
        if er is None:
            er = infer_er(d, s0, default_er)
        datasets.append((d, s0, er, mid, path))
    return datasets


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=True)


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as file:
            obj = json.load(file)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def git_commit(repo_root: Path) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def load_official_notears(notears_root: Path):
    root = notears_root.resolve()
    linear_file = root / "notears" / "linear.py"
    if not linear_file.exists():
        raise FileNotFoundError(
            f"Cannot find {linear_file}. Check --notears-root and the git clone."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from notears.linear import notears_linear  # type: ignore

    return notears_linear


def compute_cov_cond(X: np.ndarray, eps: float = 1e-12) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    covariance = (Xc.T @ Xc) / float(Xc.shape[0])
    singular_values = np.linalg.svd(covariance, compute_uv=False)
    return float(singular_values.max() / max(float(singular_values.min()), eps))


def is_dag(adjacency: np.ndarray) -> bool:
    graph = np.asarray(adjacency) != 0
    graph = graph.copy()
    np.fill_diagonal(graph, False)
    indegree = graph.sum(axis=0).astype(np.int64)
    stack = np.flatnonzero(indegree == 0).tolist()
    visited = 0
    while stack:
        node = stack.pop()
        visited += 1
        for child in np.flatnonzero(graph[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                stack.append(int(child))
    return visited == graph.shape[0]


def acyclicity_value(W: np.ndarray) -> float:
    import scipy.linalg as slin

    d = int(W.shape[0])
    return float(np.trace(slin.expm(W * W)) - d)


def hard_adj_topk_global(W: np.ndarray, k: int) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    d = int(W.shape[0])
    output = np.zeros_like(W)
    if k <= 0:
        return output

    offdiag = ~np.eye(d, dtype=bool)
    flat_indices = np.flatnonzero(offdiag.ravel())
    flat_values = np.abs(W).ravel()[flat_indices]
    k = min(int(k), int(flat_indices.size))
    if k == 0:
        return output

    selected_local = np.argpartition(flat_values, -k)[-k:]
    selected_global = flat_indices[selected_local]
    output.ravel()[selected_global] = W.ravel()[selected_global]
    return output


def eval_dag_metrics_whole(
    true_adj: np.ndarray,
    pred_adj: np.ndarray,
) -> Dict[str, float]:
    true_adj = np.asarray(true_adj, dtype=bool).copy()
    pred_adj = np.asarray(pred_adj, dtype=bool).copy()
    if true_adj.shape != pred_adj.shape:
        raise ValueError(
            f"Shape mismatch: true_adj={true_adj.shape}, pred_adj={pred_adj.shape}."
        )
    np.fill_diagonal(true_adj, False)
    np.fill_diagonal(pred_adj, False)

    d = int(true_adj.shape[0])
    true_skeleton = np.logical_or(true_adj, true_adj.T)
    pred_skeleton = np.logical_or(pred_adj, pred_adj.T)
    upper = np.triu(np.ones((d, d), dtype=bool), k=1)

    true_upper = true_skeleton[upper]
    pred_upper = pred_skeleton[upper]
    tp = int(np.logical_and(true_upper, pred_upper).sum())
    fp = int(np.logical_and(~true_upper, pred_upper).sum())
    fn = int(np.logical_and(true_upper, ~pred_upper).sum())

    reversed_edges = 0
    for i in range(d):
        for j in range(i + 1, d):
            true_ij = bool(true_adj[i, j])
            true_ji = bool(true_adj[j, i])
            pred_ij = bool(pred_adj[i, j])
            pred_ji = bool(pred_adj[j, i])
            if true_ij and pred_ji and not pred_ij:
                reversed_edges += 1
            elif true_ji and pred_ij and not pred_ji:
                reversed_edges += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        0.0
        if precision + recall == 0.0
        else 2.0 * precision * recall / (precision + recall)
    )

    tp_dir = int(np.logical_and(true_adj, pred_adj).sum())
    fp_dir = int(np.logical_and(~true_adj, pred_adj).sum())
    fn_dir = int(np.logical_and(true_adj, ~pred_adj).sum())
    total_dir = d * (d - 1)
    tn_dir = int(total_dir - tp_dir - fp_dir - fn_dir)

    prec_dir = tp_dir / max(tp_dir + fp_dir, 1)
    rec_dir = tp_dir / max(tp_dir + fn_dir, 1)
    f1_dir = (
        0.0
        if prec_dir + rec_dir == 0.0
        else 2.0 * prec_dir * rec_dir / (prec_dir + rec_dir)
    )

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "pred_size_und": float(int(pred_upper.sum())),
        "reversed": float(reversed_edges),
        "shd_structural": float(fp + fn + reversed_edges),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp_dir": float(tp_dir),
        "fp_dir": float(fp_dir),
        "fn_dir": float(fn_dir),
        "tn_dir": float(tn_dir),
        "pred_size_dir": float(int(pred_adj.sum())),
        "prec_dir": float(prec_dir),
        "rec_dir": float(rec_dir),
        "f1_dir": float(f1_dir),
        "fdr_dir": float(fp_dir / max(tp_dir + fp_dir, 1)),
        "tpr_dir": float(rec_dir),
        "fpr_dir": float(fp_dir / max(fp_dir + tn_dir, 1)),
        "shd_directed_edgewise": float(fp_dir + fn_dir),
    }


def aggregate_metrics(
    metrics_list: Sequence[Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    if not metrics_list:
        return {}, {}
    keys = sorted(metrics_list[0].keys())
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for key in keys:
        values = np.asarray([float(item[key]) for item in metrics_list], dtype=np.float64)
        mean[key] = float(np.mean(values))
        std[key] = float(np.std(values))
    return mean, std


def main() -> None:
    args = parse_args()

    if args.num_threads < 1:
        raise ValueError("--num-threads must be at least 1.")
    if args.w_threshold < 0:
        raise ValueError("--w-threshold must be nonnegative.")

    notears_root = args.notears_root.resolve()
    data_dir = args.data_dir.resolve()
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    notears_linear = load_official_notears(notears_root)
    commit = git_commit(notears_root)

    only_m_set: Optional[set[int]] = None
    if args.only_m:
        only_m_set = {
            int(token.strip())
            for token in str(args.only_m).split(",")
            if token.strip()
        }

    all_items = find_datasets(
        data_dir=data_dir,
        recursive=bool(args.recursive),
        default_er=args.default_er,
    )
    selected: List[Tuple[int, int, int, int, Path]] = []
    for d, s0, er, mid, path in all_items:
        if args.only_d is not None and d != int(args.only_d):
            continue
        if args.only_s0 is not None and s0 != int(args.only_s0):
            continue
        if args.only_er is not None and er != int(args.only_er):
            continue
        if only_m_set is not None and mid not in only_m_set:
            continue
        selected.append((d, s0, er, mid, path))

    if not selected:
        raise RuntimeError(
            "No matching datasets were found. Check --data-dir and the --only-* filters."
        )

    exp_name = (
        f"notears_linear__loss={args.loss_type}__lambda1={args.lambda1:g}"
        f"__thr={args.w_threshold:g}__maxiter={args.max_iter}"
        f"__htol={args.h_tol:g}__rhomax={args.rho_max:g}"
    )
    exp_dir = out_root / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    for d, s0, er, mid, path in selected:
        groups.setdefault((d, s0, er), []).append((mid, path))
    for entries in groups.values():
        entries.sort(key=lambda item: item[0])

    for (d, s0, er), entries in sorted(groups.items()):
        group_dir = exp_dir / f"d{d}_s0{s0}_er{er}_result"
        group_dir.mkdir(parents=True, exist_ok=True)
        group_log = group_dir / "run.log"

        raw_metrics_list: List[Dict[str, float]] = []
        topk_metrics_list: List[Dict[str, float]] = []
        runtimes: List[float] = []

        with tee_to(group_log):
            print("=" * 88)
            print(f"[METHOD] Official linear NOTEARS")
            print(f"[COMMIT] {commit}")
            print(f"[GROUP] d={d} s0={s0} er={er} datasets={len(entries)}")
            print(f"[DATA_DIR] {data_dir}")
            print(f"[OUT_DIR] {group_dir}")
            print(
                "[CONFIG] "
                f"loss={args.loss_type} lambda1={args.lambda1:g} "
                f"max_iter={args.max_iter} h_tol={args.h_tol:g} "
                f"rho_max={args.rho_max:g} w_threshold={args.w_threshold:g}"
            )
            print("=" * 88)

            for index, (mid, dataset_path) in enumerate(entries, start=1):
                m_dir = group_dir / f"m={mid}"
                metrics_path = m_dir / "metrics.json"
                result_path = m_dir / "result.pt"

                if args.skip_existing and metrics_path.exists() and result_path.exists():
                    existing = load_json(metrics_path)
                    if existing is not None:
                        raw = existing.get("raw")
                        topk = existing.get("topk")
                        if isinstance(raw, dict):
                            raw_metrics_list.append(
                                {str(k): float(v) for k, v in raw.items()}
                            )
                        if isinstance(topk, dict):
                            topk_metrics_list.append(
                                {str(k): float(v) for k, v in topk.items()}
                            )
                        if "runtime_fit_sec" in existing:
                            runtimes.append(float(existing["runtime_fit_sec"]))
                    print(f"[SKIP] m={mid} -> {dataset_path.name}")
                    continue

                seed = int(args.base_seed + 1000 * mid + 10 * d + s0)
                set_all_seeds(seed)
                print("-" * 88)
                print(
                    f"[DATA] {index}/{len(entries)} m={mid} seed={seed} "
                    f"path={dataset_path.name}"
                )

                dataset = safe_torch_load(dataset_path, map_location="cpu")
                if "X" not in dataset or "W_true" not in dataset:
                    raise KeyError(
                        f"{dataset_path} must contain keys 'X' and 'W_true'; "
                        f"found {sorted(dataset.keys())}."
                    )

                X = to_numpy_float64(dataset["X"], "X")
                W_true = to_numpy_float64(dataset["W_true"], "W_true")
                if X.shape[1] != d:
                    raise ValueError(
                        f"Filename says d={d}, but X has shape {X.shape}."
                    )
                if W_true.shape != (d, d):
                    raise ValueError(
                        f"W_true must have shape {(d, d)}; got {W_true.shape}."
                    )

                dataset_seed = int(dataset.get("seed", seed))
                cov_cond = compute_cov_cond(X)
                true_graph = W_true != 0
                np.fill_diagonal(true_graph, False)
                true_edge_count = int(true_graph.sum())

                start = time.perf_counter()
                with limit_threads(args.num_threads):
                    # Preserve the continuous optimizer output, then threshold here.
                    W_raw = notears_linear(
                        X=X,
                        lambda1=float(args.lambda1),
                        loss_type=str(args.loss_type),
                        max_iter=int(args.max_iter),
                        h_tol=float(args.h_tol),
                        rho_max=float(args.rho_max),
                        w_threshold=0.0,
                    )
                runtime_fit_sec = float(time.perf_counter() - start)

                W_raw = np.asarray(W_raw, dtype=np.float64)
                np.fill_diagonal(W_raw, 0.0)

                W_est = W_raw.copy()
                W_est[np.abs(W_est) < float(args.w_threshold)] = 0.0
                np.fill_diagonal(W_est, 0.0)

                pred_graph = W_est != 0
                raw_metrics = eval_dag_metrics_whole(true_graph, pred_graph)

                W_topk = hard_adj_topk_global(W_raw, true_edge_count)
                pred_graph_topk = W_topk != 0
                topk_metrics = eval_dag_metrics_whole(
                    true_graph,
                    pred_graph_topk,
                )

                raw_is_dag = is_dag(pred_graph)
                topk_is_dag = is_dag(pred_graph_topk)
                h_raw = acyclicity_value(W_raw)
                h_thresholded = acyclicity_value(W_est)

                raw_metrics_list.append(raw_metrics)
                topk_metrics_list.append(topk_metrics)
                runtimes.append(runtime_fit_sec)

                config = {
                    "notears_root": str(notears_root),
                    "notears_commit": commit,
                    "loss_type": str(args.loss_type),
                    "lambda1": float(args.lambda1),
                    "max_iter": int(args.max_iter),
                    "h_tol": float(args.h_tol),
                    "rho_max": float(args.rho_max),
                    "w_threshold": float(args.w_threshold),
                    "num_threads": int(args.num_threads),
                }
                payload: Dict[str, Any] = {
                    "method": "NOTEARS-linear-official",
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "m": int(mid),
                    "seed": int(seed),
                    "dataset_seed": int(dataset_seed),
                    "dataset_path": str(dataset_path),
                    "n": int(X.shape[0]),
                    "cov_cond": float(cov_cond),
                    "true_edge_count": int(true_edge_count),
                    "runtime_fit_sec": float(runtime_fit_sec),
                    "raw_is_dag": bool(raw_is_dag),
                    "topk_is_dag": bool(topk_is_dag),
                    "h_W_raw": float(h_raw),
                    "h_W_est": float(h_thresholded),
                    "config": config,
                    "raw": {key: float(value) for key, value in raw_metrics.items()},
                    "topk": {key: float(value) for key, value in topk_metrics.items()},
                    "topk_note": (
                        "Oracle edge-count projection of W_raw; diagnostic only, "
                        "not the standard NOTEARS baseline output."
                    ),
                }

                m_dir.mkdir(parents=True, exist_ok=True)
                save_json(metrics_path, payload)
                torch.save(
                    {
                        **payload,
                        "metrics_raw": raw_metrics,
                        "metrics_topk": topk_metrics,
                        "X_shape": tuple(X.shape),
                        "W_true": torch.from_numpy(W_true),
                        "W_raw": torch.from_numpy(W_raw),
                        "W_est": torch.from_numpy(W_est),
                        "W_topk": torch.from_numpy(W_topk),
                    },
                    result_path,
                )

                if args.save_csv:
                    np.savetxt(m_dir / "W_raw.csv", W_raw, delimiter=",")
                    np.savetxt(m_dir / "W_est.csv", W_est, delimiter=",")
                    np.savetxt(m_dir / "W_topk.csv", W_topk, delimiter=",")

                print(
                    f"[RESULT] m={mid} runtime={runtime_fit_sec:.3f}s "
                    f"nnz={int(pred_graph.sum())} dag={int(raw_is_dag)} "
                    f"raw_pair_shd={raw_metrics['shd_structural']:.0f} "
                    f"raw_dir_shd={raw_metrics['shd_directed_edgewise']:.0f} "
                    f"raw_f1_dir={raw_metrics['f1_dir']:.4f} "
                    f"topk_pair_shd={topk_metrics['shd_structural']:.0f}"
                )

            raw_mean, raw_std = aggregate_metrics(raw_metrics_list)
            topk_mean, topk_std = aggregate_metrics(topk_metrics_list)
            summary = {
                "method": "NOTEARS-linear-official",
                "d": int(d),
                "s0": int(s0),
                "er": int(er),
                "num_m_found": int(len(raw_metrics_list)),
                "notears_commit": commit,
                "config": {
                    "loss_type": str(args.loss_type),
                    "lambda1": float(args.lambda1),
                    "max_iter": int(args.max_iter),
                    "h_tol": float(args.h_tol),
                    "rho_max": float(args.rho_max),
                    "w_threshold": float(args.w_threshold),
                    "num_threads": int(args.num_threads),
                },
                "runtime_fit_sec_mean": (
                    float(np.mean(runtimes)) if runtimes else float("nan")
                ),
                "runtime_fit_sec_std": (
                    float(np.std(runtimes)) if runtimes else float("nan")
                ),
                "raw_mean": raw_mean,
                "raw_std": raw_std,
                "topk_mean": topk_mean,
                "topk_std": topk_std,
                "topk_note": (
                    "Oracle edge-count projection of W_raw; diagnostic only, "
                    "not the standard NOTEARS baseline output."
                ),
            }
            save_json(group_dir / "summary.json", summary)
            print("-" * 88)
            print(
                f"[SUMMARY] found={len(raw_metrics_list)} "
                f"runtime_mean={summary['runtime_fit_sec_mean']:.3f}s"
            )


if __name__ == "__main__":
    main()
