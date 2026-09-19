#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import pandas as pd
except Exception as exc:
    raise RuntimeError("This runner requires pandas: pip install pandas") from exc


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=True)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def load_colide_modules(colide_root: Path):
    root = colide_root.expanduser().resolve()
    model_path = root / "model.py"
    utils_path = root / "utils.py"
    if not model_path.exists():
        raise FileNotFoundError(f"CoLiDE model.py not found: {model_path}")
    if not utils_path.exists():
        raise FileNotFoundError(f"CoLiDE utils.py not found: {utils_path}")

    model_spec = importlib.util.spec_from_file_location("_official_colide_model", model_path)
    utils_spec = importlib.util.spec_from_file_location("_official_colide_utils", utils_path)
    if model_spec is None or model_spec.loader is None:
        raise ImportError(f"Could not load {model_path}")
    if utils_spec is None or utils_spec.loader is None:
        raise ImportError(f"Could not load {utils_path}")

    model_module = importlib.util.module_from_spec(model_spec)
    utils_module = importlib.util.module_from_spec(utils_spec)
    model_spec.loader.exec_module(model_module)
    utils_spec.loader.exec_module(utils_module)

    for name in ["colide_ev", "colide_nv"]:
        if not hasattr(model_module, name):
            raise AttributeError(f"Official CoLiDE model.py is missing {name}")
    for name in ["to_dag", "is_dag"]:
        if not hasattr(utils_module, name):
            raise AttributeError(f"Official CoLiDE utils.py is missing {name}")
    return model_module, utils_module


def is_ground_truth_like_csv(path: Path) -> bool:
    name = path.name.lower()
    stem = path.stem.lower()
    return (
        name in {"ground_truth.csv", "groundtruth.csv"}
        or "ground_truth" in stem
        or "groundtruth" in stem
        or stem in {"gt", "gt17", "sachs17", "sachs_17edge", "ground_truth_17edge"}
    )


def find_data_files(
    root: Path,
    data_files_dir: Optional[Path],
    gt_path_arg: Optional[Path] = None,
) -> Tuple[Path, List[Path], Path]:
    root = root.expanduser().resolve()
    if data_files_dir is not None:
        data_dir = data_files_dir.expanduser().resolve()
        if not data_dir.exists():
            raise FileNotFoundError(f"--data-files-dir does not exist: {data_dir}")
    else:
        candidates = [p for p in root.rglob("*") if p.is_dir() and p.name.lower() == "data files"]
        data_dir = candidates[0] if candidates else root

    all_csv = sorted(data_dir.glob("*.csv"))
    if not all_csv:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")

    if gt_path_arg is not None:
        gt_path = gt_path_arg.expanduser().resolve()
        if not gt_path.exists():
            raise FileNotFoundError(f"--gt-path does not exist: {gt_path}")
    else:
        gt_candidates = [p for p in all_csv if p.name.lower() == "ground_truth.csv"]
        if not gt_candidates:
            gt_candidates = sorted(root.rglob("Ground_Truth.csv"))
        if not gt_candidates:
            raise FileNotFoundError(f"Could not find Ground_Truth.csv under {root}")
        gt_path = gt_candidates[0].expanduser().resolve()

    data_files: List[Path] = []
    for path in all_csv:
        resolved = path.expanduser().resolve()
        if resolved == gt_path or is_ground_truth_like_csv(path) or path.name.startswith("."):
            continue
        data_files.append(path)

    if not data_files:
        raise FileNotFoundError(f"No Sachs data CSV files remained under {data_dir}")
    return data_dir, data_files, gt_path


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


def normalize_name(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def select_numeric_columns(frame: pd.DataFrame, *, drop_obvious_index: bool = True) -> pd.DataFrame:
    frame = frame.copy()
    for column in list(frame.columns):
        if str(column).lower().startswith("unnamed"):
            frame = frame.drop(columns=[column])

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    keep = [column for column in numeric.columns if numeric[column].notna().all()]
    numeric = numeric[keep]

    if drop_obvious_index and numeric.shape[1] == 12:
        first = numeric.iloc[:, 0].to_numpy()
        if np.allclose(first, np.arange(first.size)) or np.allclose(first, np.arange(1, first.size + 1)):
            numeric = numeric.iloc[:, 1:]

    if numeric.shape[1] != 11:
        raise ValueError(
            f"Expected 11 numeric Sachs columns after parsing, got {numeric.shape[1]}; "
            f"columns={list(numeric.columns)}"
        )
    return numeric


def load_sachs_data(
    data_files: Sequence[Path],
    dataset: str,
    max_rows: Optional[int],
    seed: int,
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, Any]]:
    by_name = {p.name.lower(): p for p in data_files}
    by_stem = {p.stem.lower(): p for p in data_files}
    key = dataset.lower().strip()

    if key in {"all", "concat", "pooled"}:
        chosen = list(data_files)
    elif key in by_name:
        chosen = [by_name[key]]
    elif key in by_stem:
        chosen = [by_stem[key]]
    else:
        available = ", ".join(p.name for p in data_files)
        raise ValueError(f"Unknown --dataset {dataset!r}. Available: all, {available}")

    frames: List[pd.DataFrame] = []
    per_file_rows: Dict[str, int] = {}
    column_names: Optional[List[str]] = None
    for path in chosen:
        frame = select_numeric_columns(read_csv_robust(path))
        if column_names is None:
            column_names = [str(c) for c in frame.columns]
        else:
            current_norm = [normalize_name(c) for c in frame.columns]
            base_norm = [normalize_name(c) for c in column_names]
            if set(current_norm) == set(base_norm):
                rename = {c: column_names[base_norm.index(normalize_name(c))] for c in frame.columns}
                frame = frame.rename(columns=rename)[column_names]
            elif current_norm != base_norm:
                raise ValueError(f"Column mismatch in {path.name}: {list(frame.columns)} vs {column_names}")
        frames.append(frame)
        per_file_rows[path.name] = int(frame.shape[0])

    X = pd.concat(frames, axis=0, ignore_index=True).to_numpy(dtype=np.float64)
    n_before = int(X.shape[0])
    if max_rows is not None and int(max_rows) > 0 and X.shape[0] > int(max_rows):
        rng = np.random.default_rng(seed)
        indices = rng.choice(X.shape[0], size=int(max_rows), replace=False)
        X = X[np.sort(indices)]

    if column_names is None:
        raise RuntimeError("No Sachs columns were loaded.")
    info = {
        "dataset": dataset,
        "files": [p.name for p in chosen],
        "per_file_rows": per_file_rows,
        "n_before_max_rows": n_before,
        "n_used": int(X.shape[0]),
    }
    return X, column_names, [p.name for p in chosen], info


def parse_ground_truth(gt_path: Path, var_names: Sequence[str]) -> np.ndarray:
    frame = read_csv_robust(gt_path)
    d = len(var_names)
    norm_vars = [normalize_name(v) for v in var_names]
    name_to_index = {name: i for i, name in enumerate(norm_vars)}

    numeric_columns = [
        c for c in frame.columns if pd.to_numeric(frame[c], errors="coerce").notna().all()
    ]
    if len(numeric_columns) >= d:
        matched_columns = [c for c in frame.columns if normalize_name(c) in name_to_index]
        if len(matched_columns) == d:
            matrix_columns = matched_columns
            column_order = [name_to_index[normalize_name(c)] for c in matrix_columns]
        else:
            matrix_columns = numeric_columns[-d:]
            column_order = list(range(d))

        matrix = frame[matrix_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if matrix.shape[0] >= d:
            row_order = list(range(d))
            first_column = frame.iloc[:, 0].astype(str).map(normalize_name).tolist()
            if set(norm_vars).issubset(set(first_column)):
                row_order = [first_column.index(v) for v in norm_vars]
            matrix = matrix[row_order, :]
            output = np.zeros((d, d), dtype=bool)
            for source_col, target_col in enumerate(column_order):
                output[:, target_col] = matrix[:, source_col] != 0
            np.fill_diagonal(output, False)
            if output.sum() > 0:
                return output

    lower_columns = {str(c).lower(): c for c in frame.columns}
    source_column = next(
        (lower_columns[c] for c in ["source", "src", "from", "cause", "parent"] if c in lower_columns),
        None,
    )
    target_column = next(
        (lower_columns[c] for c in ["target", "dst", "to", "effect", "child"] if c in lower_columns),
        None,
    )
    if source_column is None or target_column is None:
        source_column, target_column = frame.columns[:2]

    output = np.zeros((d, d), dtype=bool)
    for _, row in frame.iterrows():
        source = normalize_name(row[source_column])
        target = normalize_name(row[target_column])
        if source in name_to_index and target in name_to_index:
            output[name_to_index[source], name_to_index[target]] = True
    np.fill_diagonal(output, False)
    if output.sum() == 0:
        raise ValueError(f"Parsed zero ground-truth edges from {gt_path}")
    return output


def standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return (X - mean) / std


def covariance_condition_number(X: np.ndarray, eps: float = 1e-12) -> float:
    Xc = np.asarray(X, dtype=np.float64) - np.asarray(X, dtype=np.float64).mean(axis=0, keepdims=True)
    covariance = Xc.T @ Xc / float(max(Xc.shape[0], 1))
    singular_values = np.linalg.svd(covariance, compute_uv=False)
    return float(singular_values.max() / max(float(singular_values.min()), eps))


def hard_adj_topk_global(W: np.ndarray, k: int) -> np.ndarray:
    A = np.asarray(W, dtype=np.float64).copy()
    d = A.shape[0]
    np.fill_diagonal(A, 0.0)
    output = np.zeros_like(A)
    if k <= 0:
        return output
    mask = ~np.eye(d, dtype=bool)
    flat_indices = np.flatnonzero(mask.reshape(-1))
    scores = np.abs(A).reshape(-1)[flat_indices]
    k_eff = min(int(k), int(scores.size))
    top_local = np.argpartition(scores, -k_eff)[-k_eff:]
    top_global = flat_indices[top_local]
    output.reshape(-1)[top_global] = A.reshape(-1)[top_global]
    return output


def eval_metrics(G_true: np.ndarray, G_hat: np.ndarray) -> Dict[str, float]:
    G_true = np.asarray(G_true, dtype=bool).copy()
    G_hat = np.asarray(G_hat, dtype=bool).copy()
    np.fill_diagonal(G_true, False)
    np.fill_diagonal(G_hat, False)
    d = G_true.shape[0]

    tp = int(np.logical_and(G_true, G_hat).sum())
    fp = int(np.logical_and(~G_true, G_hat).sum())
    fn = int(np.logical_and(G_true, ~G_hat).sum())
    pred = int(G_hat.sum())
    true = int(G_true.sum())
    directed_shd = int(np.logical_xor(G_true, G_hat).sum())

    pair_shd = 0
    reversed_pairs = 0
    for i in range(d):
        for j in range(i + 1, d):
            t_ij, t_ji = G_true[i, j], G_true[j, i]
            h_ij, h_ji = G_hat[i, j], G_hat[j, i]
            t_any, h_any = bool(t_ij or t_ji), bool(h_ij or h_ji)
            if t_any != h_any:
                pair_shd += 1
            elif t_any and h_any and (t_ij != h_ij or t_ji != h_ji):
                reversed_pairs += 1
                pair_shd += 1

    precision = tp / max(pred, 1)
    recall = tp / max(true, 1)
    f1_dir = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    return {
        "nnz_true": float(true),
        "nnz_pred": float(pred),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "fdr": float(fp / max(pred, 1)),
        "tpr": float(recall),
        "fpr": float(fp / max(d * (d - 1) - true, 1)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_dir": float(f1_dir),
        "shd_directed_edgewise": float(directed_shd),
        "shd_structural": float(pair_shd),
        "reversed_pairs": float(reversed_pairs),
    }


def weight_summary(W: np.ndarray) -> Dict[str, Any]:
    A = np.asarray(W, dtype=np.float64).copy()
    np.fill_diagonal(A, 0.0)
    values = np.abs(A[~np.eye(A.shape[0], dtype=bool)])
    return {
        "abs_max": float(values.max()) if values.size else 0.0,
        "abs_p99": float(np.quantile(values, 0.99)) if values.size else 0.0,
        "abs_p95": float(np.quantile(values, 0.95)) if values.size else 0.0,
        "abs_p90": float(np.quantile(values, 0.90)) if values.size else 0.0,
        "abs_p75": float(np.quantile(values, 0.75)) if values.size else 0.0,
        "num_abs_gt_0.05": int((values > 0.05).sum()),
        "num_abs_gt_0.1": int((values > 0.1).sum()),
        "num_abs_gt_0.2": int((values > 0.2).sum()),
        "num_abs_gt_0.3": int((values > 0.3).sum()),
        "num_abs_gt_0.4": int((values > 0.4).sum()),
        "num_abs_gt_0.6": int((values > 0.6).sum()),
    }


def top_edges_by_weight(
    W: np.ndarray,
    W_true: np.ndarray,
    var_names: Sequence[str],
    top_n: int = 30,
) -> List[Dict[str, Any]]:
    A = np.asarray(W, dtype=np.float64).copy()
    d = A.shape[0]
    np.fill_diagonal(A, 0.0)
    scores = np.abs(A).reshape(-1)
    scores[np.eye(d, dtype=bool).reshape(-1)] = -np.inf
    order = np.argsort(scores)[::-1][: min(int(top_n), d * (d - 1))]
    rows: List[Dict[str, Any]] = []
    for rank, index in enumerate(order, start=1):
        i, j = divmod(int(index), d)
        rows.append(
            {
                "rank": int(rank),
                "from": str(var_names[i]),
                "to": str(var_names[j]),
                "weight": float(A[i, j]),
                "abs_weight": float(abs(A[i, j])),
                "is_true": bool(W_true[i, j]),
                "is_reversed_true": bool(W_true[j, i]),
            }
        )
    return rows


def parse_s_list(value: str) -> List[float]:
    values = [float(x.strip()) for x in str(value).split(",") if x.strip()]
    if not values:
        raise ValueError("--s must contain at least one value.")
    return values


def run_variant(
    *,
    model_module: Any,
    utils_module: Any,
    variant: str,
    X: np.ndarray,
    seed: int,
    lambda1: float,
    T: int,
    mu_init: float,
    mu_factor: float,
    s_values: List[float],
    warm_iter: int,
    max_iter: int,
    lr: float,
    checkpoint: int,
    beta_1: float,
    beta_2: float,
    w_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, Any, float]:
    model_class = model_module.colide_ev if variant == "ev" else model_module.colide_nv
    model = model_class(dtype=np.float64, seed=int(seed))
    start = time.perf_counter()
    W_est, sigma_est = model.fit(
        X.copy(),
        lambda1=float(lambda1),
        T=int(T),
        mu_init=float(mu_init),
        mu_factor=float(mu_factor),
        s=list(s_values),
        warm_iter=int(warm_iter),
        max_iter=int(max_iter),
        lr=float(lr),
        checkpoint=int(checkpoint),
        beta_1=float(beta_1),
        beta_2=float(beta_2),
    )
    runtime_sec = time.perf_counter() - start
    W_est = np.asarray(W_est, dtype=np.float64)
    np.fill_diagonal(W_est, 0.0)
    W_raw = np.asarray(utils_module.to_dag(W_est, thr=float(w_threshold)), dtype=np.float64)
    np.fill_diagonal(W_raw, 0.0)
    return W_est, W_raw, sigma_est, float(runtime_sec)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run official linear CoLiDE-EV/NV on Sachs. "
            "CoLiDE has no nonlinear decoder; this is a linear-SEM fit to Sachs."
        )
    )
    parser.add_argument(
        "--colide-root",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/benchmark/colide"),
    )
    parser.add_argument(
        "--sachs-root",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/sachs"),
    )
    parser.add_argument("--data-files-dir", type=Path, default=None)
    parser.add_argument(
        "--gt-path",
        type=Path,
        default=None,
        help="Explicit 17-edge acyclic Sachs ground-truth CSV is strongly recommended.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/benchmark/colide_results/sachs"),
    )
    parser.add_argument("--dataset", type=str, default="all")
    parser.add_argument("--variant", choices=["ev", "nv", "both"], default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument(
        "--standardize",
        type=int,
        choices=[0, 1],
        default=1,
        help="Match the existing Sachs runner by z-scoring each variable before fitting.",
    )
    parser.add_argument("--skip-existing", action="store_true")

    # Official repository demo configuration.
    parser.add_argument("--lambda1", type=float, default=0.05)
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--mu-init", type=float, default=1.0)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=str, default="1.0,0.9,0.8,0.7")
    parser.add_argument("--warm-iter", type=int, default=20000)
    parser.add_argument("--max-iter", type=int, default=70000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--beta1", type=float, default=0.99)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--w-threshold", type=float, default=0.3)

    args = parser.parse_args()
    set_all_seeds(int(args.seed))
    model_module, utils_module = load_colide_modules(args.colide_root)
    s_values = parse_s_list(args.s)
    variants = ["ev", "nv"] if args.variant == "both" else [str(args.variant)]

    data_dir, data_files, gt_path = find_data_files(
        args.sachs_root,
        args.data_files_dir,
        args.gt_path,
    )
    X, var_names, chosen_files, data_info = load_sachs_data(
        data_files,
        dataset=str(args.dataset),
        max_rows=None if int(args.max_rows) <= 0 else int(args.max_rows),
        seed=int(args.seed),
    )
    W_true = parse_ground_truth(gt_path, var_names)
    if bool(args.standardize):
        X = standardize(X)
    cov_cond = covariance_condition_number(X)

    if X.shape[1] != 11 or W_true.shape != (11, 11):
        raise RuntimeError(f"Unexpected Sachs dimensions: X={X.shape}, W_true={W_true.shape}")

    print("=" * 88)
    print("[COLIDE ON SACHS — LINEAR SEM FIT]")
    print(f"data_dir: {data_dir}")
    print(f"ground_truth: {gt_path}")
    print(f"files: {chosen_files}")
    print(f"X shape: {X.shape}")
    print(f"variables: {var_names}")
    print(f"true edges: {int(W_true.sum())}")
    print(f"standardized: {bool(args.standardize)}")
    print(f"cov_cond: {cov_cond:.6g}")
    print("=" * 88)

    out_root = args.out_dir.expanduser().resolve()
    combined: Dict[str, Any] = {}

    for variant in variants:
        run_dir = out_root / f"variant={variant}" / f"dataset={args.dataset}_seed={int(args.seed)}"
        metrics_path = run_dir / "metrics.json"
        result_path = run_dir / "result.pt"

        if args.skip_existing and metrics_path.exists() and result_path.exists():
            print(f"[SKIP] CoLiDE-{variant.upper()}: {metrics_path}")
            with metrics_path.open("r", encoding="utf-8") as handle:
                combined[variant] = json.load(handle)
            continue

        print(f"\n[RUN] CoLiDE-{variant.upper()}")
        W_est, W_raw, sigma_est, runtime_sec = run_variant(
            model_module=model_module,
            utils_module=utils_module,
            variant=variant,
            X=X,
            seed=int(args.seed),
            lambda1=args.lambda1,
            T=args.T,
            mu_init=args.mu_init,
            mu_factor=args.mu_factor,
            s_values=s_values,
            warm_iter=args.warm_iter,
            max_iter=args.max_iter,
            lr=args.lr,
            checkpoint=args.checkpoint,
            beta_1=args.beta1,
            beta_2=args.beta2,
            w_threshold=args.w_threshold,
        )

        G_raw = W_raw != 0
        np.fill_diagonal(G_raw, False)
        k_true = int(W_true.sum())
        W_topk = hard_adj_topk_global(W_est, k_true)
        G_topk = W_topk != 0
        np.fill_diagonal(G_topk, False)

        raw_metrics = eval_metrics(W_true, G_raw)
        topk_metrics = eval_metrics(W_true, G_topk)
        raw_metrics["is_dag"] = float(bool(utils_module.is_dag(W_raw)))
        topk_metrics["is_dag"] = float(bool(utils_module.is_dag(W_topk)))

        config = {
            "variant": variant,
            "lambda1": float(args.lambda1),
            "T": int(args.T),
            "mu_init": float(args.mu_init),
            "mu_factor": float(args.mu_factor),
            "s": list(s_values),
            "warm_iter": int(args.warm_iter),
            "max_iter": int(args.max_iter),
            "lr": float(args.lr),
            "checkpoint": int(args.checkpoint),
            "beta1": float(args.beta1),
            "beta2": float(args.beta2),
            "w_threshold": float(args.w_threshold),
            "precision": "numpy_float64",
            "execution": "CPU / NumPy-SciPy official implementation",
        }
        payload = {
            "method": f"CoLiDE-{variant.upper()}",
            "method_scope": (
                "CoLiDE is a linear-SEM estimator. It can be applied to Sachs, "
                "but this run is not a nonlinear CoLiDE model."
            ),
            "official_repository": "SAMiatto/colide",
            "data_info": data_info,
            "var_names": list(var_names),
            "ground_truth_path": str(gt_path),
            "seed": int(args.seed),
            "standardized": bool(args.standardize),
            "cov_cond": float(cov_cond),
            "runtime_sec": float(runtime_sec),
            "estimated_sigma": to_jsonable(np.asarray(sigma_est)),
            "cfg_used": config,
            "postprocessing": {
                "raw": "official to_dag(W_est, thr=w_threshold)",
                "topk": "exact global top-k by |W_est| with k=17; no extra DAG projection",
            },
            "weight_summary": weight_summary(W_est),
            "top_edges_by_weight": top_edges_by_weight(W_est, W_true, var_names, top_n=30),
            "raw": raw_metrics,
            "topk": topk_metrics,
        }

        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(metrics_path, payload)
        torch.save(
            {
                **payload,
                "W_true": torch.as_tensor(W_true.astype(np.float64)),
                "W_est": torch.as_tensor(W_est, dtype=torch.float64),
                "A_est": torch.as_tensor(W_raw, dtype=torch.float64),
                "A_topk": torch.as_tensor(W_topk, dtype=torch.float64),
                "sigma_est": torch.as_tensor(np.asarray(sigma_est), dtype=torch.float64),
            },
            result_path,
        )
        combined[variant] = payload

        print("[RAW]")
        print(json.dumps(raw_metrics, indent=2))
        print("[TOPK-17]")
        print(json.dumps(topk_metrics, indent=2))
        print(f"runtime_sec: {runtime_sec:.2f}")
        print(f"saved: {metrics_path}")
        print(f"saved: {result_path}")

    save_json(
        out_root / f"dataset={args.dataset}_seed={int(args.seed)}_comparison.json",
        {"variants": combined},
    )


if __name__ == "__main__":
    main()
