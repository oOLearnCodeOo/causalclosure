#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official nonlinear NOTEARS on the Sachs 17-edge benchmark.

This runner:
1. reads the same Sachs CSV pool as run_sachs_nonlinear_new.py;
2. excludes Ground_Truth*.csv from the data files;
3. parses Ground_Truth_17edge.csv as a from/to edge list;
4. pools all conditions when --dataset all;
5. standardizes each Sachs variable;
6. constructs NotearsMLP(dims=[11, hidden, 1]);
7. calls the official notears_nonlinear(model, X, ...);
8. saves raw-threshold and oracle-top-k metrics.

The official nonlinear NOTEARS implementation uses SciPy L-BFGS-B on CPU.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


torch.set_default_dtype(torch.float64)
np.set_printoptions(precision=6, suppress=True)


class Tee:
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
def tee_to(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", buffering=1) as handle:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = Tee(old_stdout, handle)  # type: ignore[assignment]
        sys.stderr = Tee(old_stderr, handle)  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run official nonlinear NOTEARS on pooled Sachs CSV data."
    )
    parser.add_argument(
        "--notears-root",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/benchmark/notears"),
    )
    parser.add_argument(
        "--sachs-root",
        type=Path,
        default=Path(
            "/scratch/sfeng51/uncertainty_proj/"
            "Reachability_Continuous/data_experiment/sachs"
        ),
    )
    parser.add_argument("--data-files-dir", type=Path, default=None)
    parser.add_argument("--gt-path", type=Path, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "/scratch/sfeng51/uncertainty_proj/benchmark/notears/"
            "sachs_notears_nonlinear_output"
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        help="all/concat/pooled, or one Sachs CSV filename/stem.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional smoke-test subsample. Zero uses all pooled rows.",
    )
    parser.add_argument("--no-standardize", action="store_true")

    parser.add_argument("--hidden", type=int, default=10)
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--lambda1", type=float, default=0.02)
    parser.add_argument("--lambda2", type=float, default=0.005)
    parser.add_argument("--w-threshold", type=float, default=0.3)
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="Augmented-Lagrangian outer-iteration cap.",
    )
    parser.add_argument("--h-tol", type=float, default=1e-8)
    parser.add_argument("--rho-max", type=float, default=1e16)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--no-log", action="store_true")
    return parser.parse_args()


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_name(value: Any) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
    )


def read_csv_robust(path: Path) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for separator in [",", ";", "\t", r"\s+"]:
        try:
            frame = pd.read_csv(path, sep=separator, engine="python")
            if frame.shape[1] >= 2:
                return frame
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not read {path}: {last_error}")


def is_ground_truth_like(path: Path) -> bool:
    name = path.name.lower().replace("-", "_")
    return "ground_truth" in name or "groundtruth" in name


def locate_files(
    sachs_root: Path,
    data_files_dir: Optional[Path],
    gt_path: Optional[Path],
) -> Tuple[Path, List[Path], Path]:
    root = sachs_root.expanduser().resolve()
    data_dir = (
        data_files_dir.expanduser().resolve()
        if data_files_dir is not None
        else (root / "Data Files").resolve()
    )
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Sachs data directory does not exist: {data_dir}")

    ground_truth = (
        gt_path.expanduser().resolve()
        if gt_path is not None
        else (data_dir / "Ground_Truth_17edge.csv").resolve()
    )
    if not ground_truth.is_file():
        raise FileNotFoundError(f"Ground-truth CSV does not exist: {ground_truth}")

    data_files = []
    for path in sorted(data_dir.glob("*.csv")):
        resolved = path.resolve()
        if resolved == ground_truth:
            continue
        if path.name.startswith(".") or is_ground_truth_like(path):
            continue
        data_files.append(resolved)

    if not data_files:
        raise FileNotFoundError(
            f"No Sachs condition CSVs found after excluding ground truth in {data_dir}"
        )
    return data_dir, data_files, ground_truth


def select_numeric_sachs_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    for column in list(frame.columns):
        if str(column).lower().startswith("unnamed"):
            frame = frame.drop(columns=[column])

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    numeric = numeric[
        [column for column in numeric.columns if numeric[column].notna().all()]
    ]

    if numeric.shape[1] == 12:
        first = numeric.iloc[:, 0].to_numpy(dtype=np.float64)
        if np.allclose(first, np.arange(first.size)) or np.allclose(
            first, np.arange(1, first.size + 1)
        ):
            numeric = numeric.iloc[:, 1:]

    if numeric.shape[1] != 11:
        raise ValueError(
            f"Expected 11 Sachs variables, found {numeric.shape[1]}. "
            f"Columns={list(numeric.columns)}"
        )
    return numeric


def load_sachs_data(
    files: Sequence[Path],
    dataset: str,
    max_rows: int,
    seed: int,
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    by_name = {path.name.lower(): path for path in files}
    by_stem = {path.stem.lower(): path for path in files}
    key = dataset.strip().lower()

    if key in {"all", "concat", "pooled"}:
        selected = list(files)
    elif key in by_name:
        selected = [by_name[key]]
    elif key in by_stem:
        selected = [by_stem[key]]
    else:
        available = ", ".join(path.name for path in files)
        raise ValueError(
            f"Unknown --dataset {dataset!r}. Available: all, {available}"
        )

    frames: List[pd.DataFrame] = []
    variable_names: Optional[List[str]] = None
    per_file_rows: Dict[str, int] = {}

    for path in selected:
        frame = select_numeric_sachs_columns(read_csv_robust(path))

        if variable_names is None:
            variable_names = [str(column) for column in frame.columns]
        else:
            base = [normalize_name(column) for column in variable_names]
            current = [normalize_name(column) for column in frame.columns]

            if set(current) != set(base):
                raise ValueError(
                    f"Variable mismatch in {path.name}: "
                    f"{list(frame.columns)} versus {variable_names}"
                )

            rename = {
                column: variable_names[base.index(normalize_name(column))]
                for column in frame.columns
            }
            frame = frame.rename(columns=rename)[variable_names]

        frames.append(frame)
        per_file_rows[path.name] = int(frame.shape[0])

    assert variable_names is not None
    X = pd.concat(frames, axis=0, ignore_index=True).to_numpy(dtype=np.float64)
    n_before = int(X.shape[0])

    if max_rows > 0 and X.shape[0] > max_rows:
        rng = np.random.default_rng(seed)
        indices = np.sort(
            rng.choice(X.shape[0], size=int(max_rows), replace=False)
        )
        X = X[indices]

    info = {
        "dataset": dataset,
        "files": [path.name for path in selected],
        "per_file_rows": per_file_rows,
        "n_before_max_rows": n_before,
        "n_used": int(X.shape[0]),
    }
    return X, variable_names, info


def parse_ground_truth_edge_list(
    path: Path,
    variable_names: Sequence[str],
) -> np.ndarray:
    frame = read_csv_robust(path)
    columns = {str(column).strip().lower(): column for column in frame.columns}

    source_column = next(
        (
            columns[name]
            for name in ("from", "source", "src", "cause", "parent")
            if name in columns
        ),
        None,
    )
    target_column = next(
        (
            columns[name]
            for name in ("to", "target", "dst", "effect", "child")
            if name in columns
        ),
        None,
    )

    if source_column is None or target_column is None:
        if frame.shape[1] < 2:
            raise ValueError(
                f"Ground truth must contain at least two edge-list columns: {path}"
            )
        source_column, target_column = frame.columns[:2]

    name_to_index = {
        normalize_name(name): index
        for index, name in enumerate(variable_names)
    }
    adjacency = np.zeros(
        (len(variable_names), len(variable_names)),
        dtype=bool,
    )
    unknown: List[Tuple[str, str]] = []

    for _, row in frame.iterrows():
        source_raw = str(row[source_column]).strip()
        target_raw = str(row[target_column]).strip()
        source = normalize_name(source_raw)
        target = normalize_name(target_raw)

        if source not in name_to_index or target not in name_to_index:
            unknown.append((source_raw, target_raw))
            continue

        adjacency[name_to_index[source], name_to_index[target]] = True

    np.fill_diagonal(adjacency, False)

    if unknown:
        raise ValueError(
            "Ground-truth node names do not match Sachs data columns. "
            f"Unknown edges={unknown[:10]}, variables={list(variable_names)}"
        )
    if int(adjacency.sum()) != 17:
        raise ValueError(
            f"Expected 17 Sachs edges, parsed {int(adjacency.sum())} from {path}"
        )
    return adjacency


def standardize(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return (X - mean) / std


def covariance_condition_number(X: np.ndarray) -> float:
    covariance = np.cov(X, rowvar=False)
    return float(np.linalg.cond(covariance))


def is_dag(adjacency: np.ndarray) -> bool:
    graph = np.asarray(adjacency, dtype=bool).copy()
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


def hard_topk(W: np.ndarray, k: int) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    d = W.shape[0]
    output = np.zeros_like(W)

    off_diagonal = ~np.eye(d, dtype=bool)
    indices = np.flatnonzero(off_diagonal.ravel())
    scores = np.abs(W).ravel()[indices]
    k = min(int(k), int(indices.size))

    chosen_local = np.argpartition(scores, -k)[-k:]
    chosen_global = indices[chosen_local]
    output.ravel()[chosen_global] = W.ravel()[chosen_global]
    return output


def evaluate(
    true_graph: np.ndarray,
    estimated_graph: np.ndarray,
) -> Dict[str, float]:
    true_graph = np.asarray(true_graph, dtype=bool).copy()
    estimated_graph = np.asarray(estimated_graph, dtype=bool).copy()
    np.fill_diagonal(true_graph, False)
    np.fill_diagonal(estimated_graph, False)

    d = true_graph.shape[0]

    tp = int(np.logical_and(true_graph, estimated_graph).sum())
    fp = int(np.logical_and(~true_graph, estimated_graph).sum())
    fn = int(np.logical_and(true_graph, ~estimated_graph).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        0.0
        if precision + recall == 0.0
        else 2.0 * precision * recall / (precision + recall)
    )

    pair_shd = 0
    reversed_pairs = 0
    for i in range(d):
        for j in range(i + 1, d):
            true_ij = bool(true_graph[i, j])
            true_ji = bool(true_graph[j, i])
            pred_ij = bool(estimated_graph[i, j])
            pred_ji = bool(estimated_graph[j, i])

            true_any = true_ij or true_ji
            pred_any = pred_ij or pred_ji

            if true_any != pred_any:
                pair_shd += 1
            elif true_any and pred_any and (
                true_ij != pred_ij or true_ji != pred_ji
            ):
                pair_shd += 1
                reversed_pairs += 1

    return {
        "tp_dir": float(tp),
        "fp_dir": float(fp),
        "fn_dir": float(fn),
        "pred_size_dir": float(int(estimated_graph.sum())),
        "prec_dir": float(precision),
        "rec_dir": float(recall),
        "f1_dir": float(f1),
        "shd_directed_edgewise": float(fp + fn),
        "shd_structural": float(pair_shd),
        "reversed_pairs": float(reversed_pairs),
    }


def top_edges(
    W: np.ndarray,
    true_graph: np.ndarray,
    variable_names: Sequence[str],
    top_n: int,
) -> List[Dict[str, Any]]:
    matrix = np.asarray(W, dtype=np.float64).copy()
    np.fill_diagonal(matrix, 0.0)
    d = matrix.shape[0]

    scores = np.abs(matrix).ravel()
    scores[np.eye(d, dtype=bool).ravel()] = -np.inf
    order = np.argsort(scores)[::-1][: min(top_n, d * (d - 1))]

    rows: List[Dict[str, Any]] = []
    for rank, flat_index in enumerate(order, start=1):
        source, target = divmod(int(flat_index), d)
        rows.append(
            {
                "rank": rank,
                "from": str(variable_names[source]),
                "to": str(variable_names[target]),
                "weight": float(matrix[source, target]),
                "abs_weight": float(abs(matrix[source, target])),
                "is_true": bool(true_graph[source, target]),
                "is_reversed_true": bool(true_graph[target, source]),
            }
        )
    return rows


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=True)


def main() -> None:
    args = parse_args()
    set_seeds(int(args.seed))

    notears_root = args.notears_root.expanduser().resolve()
    nonlinear_path = notears_root / "notears" / "nonlinear.py"
    if not nonlinear_path.is_file():
        raise FileNotFoundError(
            f"Official nonlinear NOTEARS file not found: {nonlinear_path}"
        )

    if str(notears_root) not in sys.path:
        sys.path.insert(0, str(notears_root))

    from notears.nonlinear import NotearsMLP, notears_nonlinear

    data_dir, data_files, gt_path = locate_files(
        args.sachs_root,
        args.data_files_dir,
        args.gt_path,
    )
    X, variable_names, data_info = load_sachs_data(
        files=data_files,
        dataset=str(args.dataset),
        max_rows=int(args.max_rows),
        seed=int(args.seed),
    )
    true_graph = parse_ground_truth_edge_list(gt_path, variable_names)

    if not args.no_standardize:
        X = standardize(X)

    if X.shape[1] != 11 or true_graph.shape != (11, 11):
        raise RuntimeError(
            f"Unexpected Sachs shapes: X={X.shape}, W_true={true_graph.shape}"
        )

    output_dir = (
        args.out_dir.expanduser().resolve()
        / f"dataset={args.dataset}_seed={int(args.seed)}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    def run() -> None:
        print("=" * 92)
        print("[OFFICIAL NONLINEAR NOTEARS — SACHS]")
        print(f"script       : {Path(__file__).resolve()}")
        print(f"notears_root : {notears_root}")
        print(f"data_dir     : {data_dir}")
        print(f"ground_truth : {gt_path}")
        print(f"data_files   : {data_info['files']}")
        print(f"X shape      : {X.shape}")
        print(f"variables    : {variable_names}")
        print(f"true edges   : {int(true_graph.sum())}")
        print(f"standardized : {not args.no_standardize}")
        print(f"cov_cond     : {covariance_condition_number(X):.6g}")
        print("device       : CPU / SciPy L-BFGS-B")
        print(f"output_dir   : {output_dir}")
        print(
            "configuration: "
            f"dims={[11, int(args.hidden), 1]}, "
            f"bias={not args.no_bias}, "
            f"lambda1={args.lambda1:g}, "
            f"lambda2={args.lambda2:g}, "
            f"threshold={args.w_threshold:g}, "
            f"max_iter={args.max_iter}, "
            f"h_tol={args.h_tol:g}, "
            f"rho_max={args.rho_max:g}"
        )
        print("=" * 92, flush=True)

        model = NotearsMLP(
            dims=[11, int(args.hidden), 1],
            bias=not args.no_bias,
        )

        start = time.perf_counter()
        W_raw = notears_nonlinear(
            model=model,
            X=np.asarray(X, dtype=np.float64),
            lambda1=float(args.lambda1),
            lambda2=float(args.lambda2),
            max_iter=int(args.max_iter),
            h_tol=float(args.h_tol),
            rho_max=float(args.rho_max),
            w_threshold=0.0,
        )
        runtime_sec = float(time.perf_counter() - start)

        W_raw = np.asarray(W_raw, dtype=np.float64)
        np.fill_diagonal(W_raw, 0.0)

        W_est = W_raw.copy()
        W_est[np.abs(W_est) < float(args.w_threshold)] = 0.0
        np.fill_diagonal(W_est, 0.0)

        raw_graph = W_est != 0
        raw_metrics = evaluate(true_graph, raw_graph)

        W_topk = hard_topk(W_raw, int(true_graph.sum()))
        topk_graph = W_topk != 0
        topk_metrics = evaluate(true_graph, topk_graph)

        payload: Dict[str, Any] = {
            "method": "NOTEARS-nonlinear-official",
            "implementation_note": (
                "Official xunzheng/notears nonlinear implementation with "
                "NotearsMLP and SciPy L-BFGS-B."
            ),
            "data_info": data_info,
            "variable_names": variable_names,
            "ground_truth_path": str(gt_path),
            "seed": int(args.seed),
            "standardized": not args.no_standardize,
            "runtime_sec": runtime_sec,
            "raw_is_dag": bool(is_dag(raw_graph)),
            "topk_is_dag": bool(is_dag(topk_graph)),
            "config": {
                "dims": [11, int(args.hidden), 1],
                "bias": not args.no_bias,
                "lambda1": float(args.lambda1),
                "lambda2": float(args.lambda2),
                "w_threshold": float(args.w_threshold),
                "max_iter": int(args.max_iter),
                "h_tol": float(args.h_tol),
                "rho_max": float(args.rho_max),
                "device": "cpu",
            },
            "raw": raw_metrics,
            "topk": topk_metrics,
            "topk_note": (
                "Oracle true-edge-count projection of W_raw; diagnostic only."
            ),
            "top_edges_by_weight": top_edges(
                W_raw,
                true_graph,
                variable_names,
                int(args.top_n),
            ),
        }

        save_json(output_dir / "metrics.json", payload)
        torch.save(
            {
                **payload,
                "W_true": torch.from_numpy(true_graph.astype(np.float64)),
                "W_raw": torch.from_numpy(W_raw),
                "W_est": torch.from_numpy(W_est),
                "W_topk": torch.from_numpy(W_topk),
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
            },
            output_dir / "result.pt",
        )
        np.savetxt(output_dir / "W_raw.csv", W_raw, delimiter=",")
        np.savetxt(output_dir / "W_est.csv", W_est, delimiter=",")
        np.savetxt(output_dir / "W_topk.csv", W_topk, delimiter=",")

        print("\n[RAW THRESHOLD RESULT]")
        print(json.dumps(raw_metrics, indent=2))
        print("\n[ORACLE TOP-17 DIAGNOSTIC]")
        print(json.dumps(topk_metrics, indent=2))
        print(f"\nruntime_sec : {runtime_sec:.3f}")
        print(f"raw_is_dag  : {is_dag(raw_graph)}")
        print(f"saved       : {output_dir / 'metrics.json'}")
        print(f"saved       : {output_dir / 'result.pt'}", flush=True)

    if args.no_log:
        run()
    else:
        with tee_to(output_dir / "run.log"):
            run()
        print(f"log saved to: {output_dir / 'run.log'}")


if __name__ == "__main__":
    main()
