#!/usr/bin/env python3
"""Run nonlinear NOTEARS (DAGrad, Adam) on the Sachs data.

The primary evaluation is performed on the raw graph returned by DAGrad after
applying ``w_threshold``.  No oracle top-k projection is used.
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise SystemExit(
        f"Missing Python dependency {exc.name!r}. Install numpy, pandas, torch, and "
        "DAGrad before running this script."
    ) from exc


EXPECTED_VARIABLES = 11
EXPECTED_TRUE_EDGES = 17


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run DAGrad nonlinear NOTEARS on concatenated, standardized Sachs "
            "CSV files and evaluate its raw thresholded graph."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example background run:
  nohup python -u run_sachs_notears_dagrad.py \\
    --dagrad-root /path/to/dagrad/repository \\
    --sachs-root /path/to/sachs \\
    --data-files-dir "/path/to/sachs/Data Files" \\
    --gt-path "/path/to/sachs/Data Files/Ground_Truth_17edge.csv" \\
    --out-dir results/sachs_notears_dagrad --dataset all \\
    --device cuda:0 --activation sigmoid \\
    --lambda1 0.01 --lambda2 0.01 --w-threshold 0.3 --seed 1 \\
    > results/sachs_notears_dagrad.log 2>&1 &
""",
    )
    parser.add_argument(
        "--sachs-root",
        type=Path,
        default=None,
        help="Optional Sachs root; used to locate 'Data Files' when no explicit data directory is given.",
    )
    parser.add_argument(
        "--data-dir",
        "--data-files-dir",
        dest="data_dir",
        type=Path,
        default=None,
        help="Directory containing the Sachs observational/interventional CSV files.",
    )
    parser.add_argument(
        "--ground-truth",
        "--gt-path",
        dest="ground_truth",
        type=Path,
        default=None,
        help="CSV containing the 17-edge DAG, as an adjacency matrix or edge list.",
    )
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        default=Path("sachs_notears_dagrad_output"),
        help="Output directory (default: %(default)s).",
    )
    parser.add_argument(
        "--data-pattern",
        default="*.csv",
        help="Glob used inside --data-dir (default: %(default)s).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search recursively for data CSV files.",
    )
    parser.add_argument(
        "--dagrad-source",
        "--dagrad-root",
        dest="dagrad_source",
        type=Path,
        default=None,
        help="Optional repository/package parent to prepend to Python's import path.",
    )
    parser.add_argument(
        "--dataset",
        default="all",
        help="all/concat/pooled, or one Sachs CSV filename/stem (default: %(default)s).",
    )
    parser.add_argument("--activation", default="sigmoid")
    parser.add_argument("--device", default="cpu", help="For example: cpu, cuda, cuda:0, or mps.")
    parser.add_argument("--lambda1", type=float, default=0.01)
    parser.add_argument("--lambda2", type=float, default=0.01)
    parser.add_argument("--w-threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--main-iter", type=int, default=100)
    parser.add_argument("--hidden-dim", "--hidden", dest="hidden_dim", type=int, default=10)
    parser.add_argument(
        "--learning-rate",
        "--lr",
        dest="learning_rate",
        type=float,
        default=None,
        help="Optional DAGrad Adam learning rate; omit to use DAGrad's default.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Optional Adam steps per augmented-Lagrangian solve; omit for DAGrad's default.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.data_dir is None:
        if args.sachs_root is None:
            parser.error("provide --data-files-dir/--data-dir, or provide --sachs-root")
        root = args.sachs_root.expanduser().resolve()
        candidates = (root / "Data Files", root / "sachs" / "Data Files", root)
        args.data_dir = next((p for p in candidates if p.is_dir()), None)
        if args.data_dir is None:
            parser.error(f"could not locate a Sachs data directory under {root}")

    if args.ground_truth is None:
        search_roots = [args.data_dir]
        if args.sachs_root is not None:
            search_roots.append(args.sachs_root)
        candidates = sorted(
            path
            for root in search_roots
            for path in root.expanduser().rglob("*.csv")
            if is_ground_truth_like_csv(path)
        )
        if not candidates:
            parser.error("provide --gt-path/--ground-truth; no ground-truth-like CSV was found")
        args.ground_truth = candidates[0]

    return args


def _clean_label(value: object) -> str:
    return "".join(ch for ch in str(value).strip().lower() if ch.isalnum())


def is_ground_truth_like_csv(path: Path) -> bool:
    """Recognize Sachs reference files so none are accidentally pooled as samples."""
    stem = _clean_label(path.stem)
    return (
        "groundtruth" in stem
        or stem in {"gt", "gt17", "sachs17", "sachs17edge"}
    )


def _read_csv_robust(path: Path, *, header: int | None = 0) -> pd.DataFrame:
    last_error: Exception | None = None
    for separator in (",", ";", "\t", r"\s+"):
        try:
            frame = pd.read_csv(path, sep=separator, engine="python", header=header)
            if frame.shape[1] >= 2:
                return frame
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not parse CSV {path}: {last_error}")


def _drop_exported_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop a conventional CSV index column, but never an arbitrary data column."""
    if frame.empty:
        return frame
    first_name = str(frame.columns[0]).strip().lower()
    if first_name.startswith("unnamed:"):
        return frame.iloc[:, 1:]
    if frame.shape[1] == EXPECTED_VARIABLES + 1:
        values = pd.to_numeric(frame.iloc[:, 0], errors="coerce").to_numpy()
        if np.isfinite(values).all() and (
            np.array_equal(values, np.arange(len(values)))
            or np.array_equal(values, np.arange(1, len(values) + 1))
        ):
            return frame.iloc[:, 1:]
    return frame


def load_sachs_data(
    data_dir: Path,
    pattern: str,
    recursive: bool,
    ground_truth: Path,
    dataset: str,
) -> tuple[np.ndarray, list[str], list[Path], np.ndarray, np.ndarray]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Sachs data directory does not exist: {data_dir}")

    iterator: Iterable[Path]
    iterator = data_dir.rglob(pattern) if recursive else data_dir.glob(pattern)
    gt_resolved = ground_truth.expanduser().resolve()
    files = sorted(
        path
        for path in iterator
        if path.is_file()
        and path.resolve() != gt_resolved
        and not is_ground_truth_like_csv(path)
    )
    if not files:
        raise FileNotFoundError(
            f"No data files matching {pattern!r} were found in {data_dir}."
        )

    dataset_key = dataset.strip().lower()
    if dataset_key not in {"all", "concat", "pooled"}:
        selected = [
            path
            for path in files
            if path.name.lower() == dataset_key or path.stem.lower() == dataset_key
        ]
        if not selected:
            available = ", ".join(path.name for path in files)
            raise ValueError(f"Unknown --dataset {dataset!r}. Available: all, {available}")
        files = selected

    frames: list[pd.DataFrame] = []
    canonical_columns: list[str] | None = None
    canonical_keys: list[str] | None = None
    for path in files:
        try:
            frame = _drop_exported_index(_read_csv_robust(path))
        except Exception as exc:
            raise ValueError(f"Could not read Sachs data CSV {path}: {exc}") from exc
        if frame.empty:
            raise ValueError(f"Sachs data CSV is empty: {path}")
        columns = [str(c).strip() for c in frame.columns]
        keys = [_clean_label(c) for c in columns]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate variable labels after normalization in {path}: {columns}")
        if canonical_columns is None:
            canonical_columns, canonical_keys = columns, keys
        else:
            assert canonical_keys is not None
            if set(keys) != set(canonical_keys):
                missing = sorted(set(canonical_keys) - set(keys))
                extra = sorted(set(keys) - set(canonical_keys))
                raise ValueError(
                    f"Column mismatch in {path}; missing normalized labels={missing}, extra={extra}."
                )
            key_to_column = dict(zip(keys, frame.columns))
            frame = frame[[key_to_column[key] for key in canonical_keys]]
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            bad = list(numeric.columns[numeric.isna().any()])
            raise ValueError(f"Non-numeric or missing values in {path}, columns: {bad}")
        # Prevent pandas from splitting equivalent columns that differ only in case/style.
        numeric.columns = canonical_columns
        frames.append(numeric)

    assert canonical_columns is not None
    if len(canonical_columns) != EXPECTED_VARIABLES:
        raise ValueError(
            f"Expected {EXPECTED_VARIABLES} Sachs variables, found {len(canonical_columns)}: "
            f"{canonical_columns}"
        )
    raw = pd.concat(frames, axis=0, ignore_index=True).to_numpy(dtype=np.float64)
    means = raw.mean(axis=0)
    scales = raw.std(axis=0, ddof=0)
    zero_variance = [canonical_columns[i] for i in np.flatnonzero(scales <= 0)]
    if zero_variance:
        raise ValueError(f"Cannot standardize zero-variance variables: {zero_variance}")
    standardized = (raw - means) / scales
    if not np.isfinite(standardized).all():
        raise ValueError("Standardized Sachs matrix contains NaN or infinite values.")
    return standardized, canonical_columns, files, means, scales


def _label_lookup(labels: list[str]) -> dict[str, int]:
    lookup = {_clean_label(label): i for i, label in enumerate(labels)}
    if len(lookup) != len(labels):
        raise ValueError(f"Ambiguous variable labels after normalization: {labels}")
    return lookup


def _edges_to_adjacency(edges: Iterable[tuple[object, object]], labels: list[str]) -> np.ndarray:
    lookup = _label_lookup(labels)
    adjacency = np.zeros((len(labels), len(labels)), dtype=np.int8)
    unknown: set[str] = set()
    for source, target in edges:
        source_key, target_key = _clean_label(source), _clean_label(target)
        if source_key not in lookup:
            unknown.add(str(source))
            continue
        if target_key not in lookup:
            unknown.add(str(target))
            continue
        i, j = lookup[source_key], lookup[target_key]
        if i == j:
            raise ValueError(f"Ground truth contains a self-loop: {source!r} -> {target!r}")
        adjacency[i, j] = 1
    if unknown:
        raise ValueError(
            "Ground-truth labels not present in Sachs data columns: " + ", ".join(sorted(unknown))
        )
    return adjacency


def _numeric_matrix(frame: pd.DataFrame) -> np.ndarray | None:
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        return None
    return numeric.to_numpy(dtype=float)


def load_ground_truth(path: Path, labels: list[str]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth CSV does not exist: {path}")
    try:
        frame = _read_csv_robust(path)
        raw = _read_csv_robust(path, header=None)
    except Exception as exc:
        raise ValueError(f"Could not read ground-truth CSV {path}: {exc}") from exc

    n = len(labels)
    column_keys = {_clean_label(c): c for c in frame.columns}
    source_names = ("source", "src", "from", "parent", "cause")
    target_names = ("target", "dst", "to", "child", "effect")
    source_col = next((column_keys[x] for x in source_names if x in column_keys), None)
    target_col = next((column_keys[x] for x in target_names if x in column_keys), None)
    if source_col is not None and target_col is not None:
        adjacency = _edges_to_adjacency(zip(frame[source_col], frame[target_col]), labels)
    elif frame.shape[0] == EXPECTED_TRUE_EDGES and frame.shape[1] >= 2:
        adjacency = _edges_to_adjacency(zip(frame.iloc[:, 0], frame.iloc[:, 1]), labels)
    elif raw.shape == (EXPECTED_TRUE_EDGES, 2):
        adjacency = _edges_to_adjacency(zip(raw.iloc[:, 0], raw.iloc[:, 1]), labels)
    else:
        label_keys = [_clean_label(label) for label in labels]
        frame_col_keys = [_clean_label(c) for c in frame.columns]
        matrix: np.ndarray | None = None
        row_order: list[str] | None = None

        if frame.shape == (n, n) and set(frame_col_keys) == set(label_keys):
            permutation = [frame_col_keys.index(key) for key in label_keys]
            ordered = frame.iloc[permutation, permutation]
            matrix = _numeric_matrix(ordered)
        elif frame.shape == (n, n + 1) and set(frame_col_keys[1:]) == set(label_keys):
            row_order = [_clean_label(v) for v in frame.iloc[:, 0]]
            ordered = frame[[frame.columns[frame_col_keys.index(key)] for key in label_keys]]
            matrix = _numeric_matrix(ordered)
        elif raw.shape == (n, n):
            matrix = _numeric_matrix(raw)

        if matrix is None:
            raise ValueError(
                "Could not recognize the ground-truth CSV. Use either a 17-row edge list "
                "(source,target) or an 11x11 adjacency matrix with data-variable labels."
            )
        if row_order is not None:
            if set(row_order) != set(label_keys):
                raise ValueError("Ground-truth adjacency row labels do not match data columns.")
            matrix = matrix[[row_order.index(key) for key in label_keys], :]
        adjacency = (np.abs(matrix) > 0).astype(np.int8)
        np.fill_diagonal(adjacency, 0)

    edge_count = int(adjacency.sum())
    if edge_count != EXPECTED_TRUE_EDGES:
        raise ValueError(
            f"The ground-truth CSV must contain exactly {EXPECTED_TRUE_EDGES} directed "
            f"edges; parsed {edge_count}. Check its format and variable ordering."
        )
    if not is_dag(adjacency):
        raise ValueError("The parsed 17-edge ground truth is cyclic; expected an acyclic Sachs DAG.")
    return adjacency


def import_notears_nonlinear(dagrad_source: Path | None) -> Callable[..., np.ndarray]:
    if dagrad_source is not None:
        source = dagrad_source.expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"--dagrad-source does not exist: {source}")
        sys.path.insert(0, str(source))

    candidates = (
        ("dagrad.method", "notears_nonlinear"),
        ("dagrad.method.notears", "notears_nonlinear"),
        ("dagrad.methods", "notears_nonlinear"),
        ("dagrad.methods.notears", "notears_nonlinear"),
        ("dagrad", "notears_nonlinear"),
    )
    errors: list[str] = []
    for module_name, attribute in candidates:
        try:
            module = importlib.import_module(module_name)
            function = getattr(module, attribute)
            return function
        except (ImportError, AttributeError) as exc:
            errors.append(f"{module_name}.{attribute}: {exc}")
    raise ImportError(
        "Could not import DAGrad's notears_nonlinear. Install DAGrad or pass "
        "--dagrad-source /path/to/the/repository. Tried:\n  - " + "\n  - ".join(errors)
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required by DAGrad nonlinear NOTEARS.") from exc
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Prefer reproducibility when the selected backend supports deterministic kernels.
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):
        pass


def is_dag(adjacency: np.ndarray) -> bool:
    graph = np.asarray(adjacency, dtype=bool).copy()
    np.fill_diagonal(graph, False)
    indegree = graph.sum(axis=0).astype(int)
    stack = list(np.flatnonzero(indegree == 0))
    visited = 0
    while stack:
        node = stack.pop()
        visited += 1
        for child in np.flatnonzero(graph[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                stack.append(int(child))
    return visited == graph.shape[0]


def graph_metrics(estimate: np.ndarray, truth: np.ndarray) -> dict[str, object]:
    predicted = np.asarray(estimate, dtype=bool).copy()
    actual = np.asarray(truth, dtype=bool).copy()
    np.fill_diagonal(predicted, False)
    np.fill_diagonal(actual, False)

    tp = int(np.logical_and(predicted, actual).sum())
    fp = int(np.logical_and(predicted, ~actual).sum())
    fn = int(np.logical_and(~predicted, actual).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    # A reversal is a missing true direction whose opposite direction is predicted.
    reversed_mask = np.logical_and.reduce((actual, ~predicted, predicted.T))
    reversed_pairs = int(reversed_mask.sum())
    directed_edgewise_dshd = fp + fn  # a pure reversal contributes two
    structural_shd = directed_edgewise_dshd - reversed_pairs  # reversal contributes one
    return {
        "predicted_edges": int(predicted.sum()),
        "true_edges": int(actual.sum()),
        "directed_tp": tp,
        "directed_fp": fp,
        "directed_fn": fn,
        "precision": precision,
        "recall": recall,
        "f1_dir": f1,
        "directed_edgewise_dshd": directed_edgewise_dshd,
        "structural_shd": structural_shd,
        "reversed_pairs": reversed_pairs,
        "is_dag": is_dag(predicted),
    }


def main() -> int:
    args = parse_args()
    if args.lambda1 < 0 or args.lambda2 < 0:
        raise ValueError("--lambda1 and --lambda2 must be nonnegative.")
    if args.w_threshold < 0:
        raise ValueError("--w-threshold must be nonnegative.")
    if args.main_iter <= 0:
        raise ValueError("--main-iter must be positive.")
    if args.hidden_dim <= 0:
        raise ValueError("--hidden-dim/--hidden must be positive.")

    X, labels, data_files, means, scales = load_sachs_data(
        args.data_dir.expanduser(),
        args.data_pattern,
        args.recursive,
        args.ground_truth,
        args.dataset,
    )
    truth = load_ground_truth(args.ground_truth.expanduser(), labels)
    notears_nonlinear = import_notears_nonlinear(args.dagrad_source)
    seed_everything(args.seed)

    dagrad_options: dict[str, object] = {
        "device": args.device,
        "lambda1": args.lambda1,
        "lambda2": args.lambda2,
        "w_threshold": args.w_threshold,
    }
    if args.learning_rate is not None:
        dagrad_options["lr"] = args.learning_rate
    if args.num_steps is not None:
        dagrad_options["num_steps"] = args.num_steps

    print(
        f"Loaded {X.shape[0]} samples from {len(data_files)} CSV files; "
        f"variables={labels}",
        flush=True,
    )
    print(
        f"Running nonlinear NOTEARS via DAGrad with dims=[11, {args.hidden_dim}, 1], "
        "optimizer=adam, h_fn=h_exp_sq, reg=l1 (no oracle top-k).",
        flush=True,
    )
    start = time.perf_counter()
    try:
        weights = notears_nonlinear(
            X,
            loss_fn="l2",
            h_fn="h_exp_sq",
            reg="l1",
            optimizer="adam",
            bias=True,
            activation=args.activation,
            main_iter=args.main_iter,
            rho_max=1e16,
            h_tol=1e-8,
            dims=[11, args.hidden_dim, 1],
            verbose=args.verbose,
            **dagrad_options,
        )
    except TypeError as exc:
        raise RuntimeError(
            "DAGrad rejected one or more options. This script expects the "
            "user-provided notears_nonlinear interface, including lambda1, lambda2, "
            "w_threshold, device, and Adam options passed via **options. Original "
            f"error: {exc}"
        ) from exc
    runtime_seconds = time.perf_counter() - start

    weights = np.asarray(weights, dtype=float)
    expected_shape = (EXPECTED_VARIABLES, EXPECTED_VARIABLES)
    if weights.shape != expected_shape:
        raise ValueError(f"DAGrad returned shape {weights.shape}; expected {expected_shape}.")
    if not np.isfinite(weights).all():
        raise ValueError("DAGrad returned NaN or infinite adjacency weights.")
    np.fill_diagonal(weights, 0.0)
    # Reapply the requested threshold defensively, even though DAGrad does this internally.
    weights[np.abs(weights) < args.w_threshold] = 0.0
    adjacency = (np.abs(weights) > 0).astype(np.int8)

    metrics = graph_metrics(adjacency, truth)
    metrics["runtime_seconds"] = runtime_seconds
    metrics["evaluation_graph"] = "raw_thresholded"
    metrics["oracle_top_k_used"] = False
    metrics["data"] = {
        "data_dir": str(args.data_dir.expanduser().resolve()),
        "files": [str(path.resolve()) for path in data_files],
        "num_files": len(data_files),
        "num_samples": int(X.shape[0]),
        "variables": labels,
        "standardization": "columnwise population mean/std after concatenation",
        "column_means_before_standardization": dict(zip(labels, means.tolist())),
        "column_stds_before_standardization": dict(zip(labels, scales.tolist())),
        "ground_truth": str(args.ground_truth.expanduser().resolve()),
    }
    metrics["configuration"] = {
        "method": "DAGrad nonlinear NOTEARS",
        "dims": [11, args.hidden_dim, 1],
        "optimizer": "adam",
        "h_fn": "h_exp_sq",
        "reg": "l1",
        "main_iter": args.main_iter,
        "h_tol": 1e-8,
        "rho_max": 1e16,
        "bias": True,
        "activation": args.activation,
        "device": args.device,
        "lambda1": args.lambda1,
        "lambda2": args.lambda2,
        "w_threshold": args.w_threshold,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "num_steps": args.num_steps,
    }

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    adjacency_path = output_dir / "estimated_adjacency.csv"
    weights_path = output_dir / "estimated_weights.csv"
    pd.DataFrame(adjacency, index=labels, columns=labels).to_csv(adjacency_path)
    pd.DataFrame(weights, index=labels, columns=labels).to_csv(weights_path)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        key: metrics[key]
        for key in (
            "directed_tp",
            "directed_fp",
            "directed_fn",
            "precision",
            "recall",
            "f1_dir",
            "directed_edgewise_dshd",
            "structural_shd",
            "reversed_pairs",
            "is_dag",
            "runtime_seconds",
        )
    }
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved metrics: {metrics_path.resolve()}", flush=True)
    print(f"Saved binary adjacency: {adjacency_path.resolve()}", flush=True)
    print(f"Saved thresholded weights: {weights_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc