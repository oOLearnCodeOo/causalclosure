#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


_RE_D = re.compile(r"d=(\d+)")
_RE_S0 = re.compile(r"s0=(\d+)")
_RE_ER = re.compile(r"er=(\d+)")
_RE_M = re.compile(r"m=(\d+)")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_torch_load(path: Path, map_location: Any = "cpu") -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _parse_int(pattern: re.Pattern[str], text: str, default: Optional[int] = None) -> Optional[int]:
    match = pattern.search(text)
    return int(match.group(1)) if match else default


def infer_er_from_d_s0(d: int, s0: int) -> int:
    return 0 if d <= 0 else int(round(float(s0) / float(d)))


def find_datasets(
    data_dir: Path,
    *,
    recursive: bool = False,
    default_er: Optional[int] = None,
) -> List[Tuple[int, int, int, int, Path]]:
    files = sorted(data_dir.rglob("*.pt")) if recursive else sorted(data_dir.glob("*.pt"))
    found: List[Tuple[int, int, int, int, Path]] = []
    for path in files:
        d = _parse_int(_RE_D, path.name)
        s0 = _parse_int(_RE_S0, path.name)
        m = _parse_int(_RE_M, path.name)
        er_raw = _parse_int(_RE_ER, path.name)
        if d is None or s0 is None or m is None:
            continue
        if er_raw is not None:
            er = int(er_raw)
        elif default_er is not None:
            er = int(default_er)
        else:
            er = infer_er_from_d_s0(int(d), int(s0))
        found.append((int(d), int(s0), int(er), int(m), path))
    return found


def parse_csv_ints(value: Optional[str]) -> Optional[set[int]]:
    if value is None or not str(value).strip():
        return None
    return {int(x.strip()) for x in str(value).split(",") if x.strip()}


def parse_s_list(value: str) -> List[float]:
    values = [float(x.strip()) for x in str(value).split(",") if x.strip()]
    if not values:
        raise ValueError("--s must contain at least one value.")
    return values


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

    required_model = ["colide_ev", "colide_nv"]
    required_utils = ["to_dag", "is_dag"]
    for name in required_model:
        if not hasattr(model_module, name):
            raise AttributeError(f"Official CoLiDE model.py is missing {name}")
    for name in required_utils:
        if not hasattr(utils_module, name):
            raise AttributeError(f"Official CoLiDE utils.py is missing {name}")
    return model_module, utils_module


def normalize_dataset_arrays(dataset: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, bool]:
    if "X" not in dataset or "W_true" not in dataset:
        raise KeyError("Each .pt dataset must contain keys 'X' and 'W_true'.")

    X = dataset["X"]
    W_true = dataset["W_true"]
    if torch.is_tensor(X):
        X = X.detach().cpu().numpy()
    if torch.is_tensor(W_true):
        W_true = W_true.detach().cpu().numpy()

    X_np = np.asarray(X, dtype=np.float64)
    W_np = np.asarray(W_true, dtype=np.float64)
    if X_np.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got {X_np.shape}")
    if W_np.ndim != 2 or W_np.shape[0] != W_np.shape[1]:
        raise ValueError(f"W_true must be square, got {W_np.shape}")

    d = int(W_np.shape[0])
    transposed = False
    if X_np.shape[1] != d:
        if X_np.shape[0] == d:
            X_np = X_np.T
            transposed = True
        else:
            raise ValueError(f"X shape {X_np.shape} is incompatible with W_true shape {W_np.shape}")

    if not np.isfinite(X_np).all():
        raise ValueError("X contains NaN or infinite values.")
    if not np.isfinite(W_np).all():
        raise ValueError("W_true contains NaN or infinite values.")

    np.fill_diagonal(W_np, 0.0)
    return np.ascontiguousarray(X_np), np.ascontiguousarray(W_np), transposed


def covariance_condition_number(X: np.ndarray, eps: float = 1e-12) -> float:
    Xc = np.asarray(X, dtype=np.float64) - np.asarray(X, dtype=np.float64).mean(axis=0, keepdims=True)
    cov = Xc.T @ Xc / float(max(Xc.shape[0], 1))
    singular_values = np.linalg.svd(cov, compute_uv=False)
    if singular_values.size == 0:
        return float("nan")
    return float(singular_values.max() / max(float(singular_values.min()), eps))


def hard_adj_topk_global(W: np.ndarray, k: int) -> np.ndarray:
    A = np.asarray(W, dtype=np.float64).copy()
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"W must be square, got {A.shape}")
    d = A.shape[0]
    np.fill_diagonal(A, 0.0)
    out = np.zeros_like(A)
    if k <= 0:
        return out

    mask = ~np.eye(d, dtype=bool)
    flat_indices = np.flatnonzero(mask.reshape(-1))
    scores = np.abs(A).reshape(-1)[flat_indices]
    k_eff = min(int(k), int(scores.size))
    if k_eff == 0:
        return out
    top_local = np.argpartition(scores, -k_eff)[-k_eff:]
    top_global = flat_indices[top_local]
    out.reshape(-1)[top_global] = A.reshape(-1)[top_global]
    return out


def eval_dag_metrics_whole(true_adj: np.ndarray, pred_adj: np.ndarray) -> Dict[str, float]:
    true_adj = np.asarray(true_adj, dtype=bool).copy()
    pred_adj = np.asarray(pred_adj, dtype=bool).copy()
    if true_adj.shape != pred_adj.shape:
        raise ValueError(f"Shape mismatch: true={true_adj.shape}, pred={pred_adj.shape}")
    np.fill_diagonal(true_adj, False)
    np.fill_diagonal(pred_adj, False)

    d = true_adj.shape[0]
    true_skel = np.logical_or(true_adj, true_adj.T)
    pred_skel = np.logical_or(pred_adj, pred_adj.T)
    triu = np.triu(np.ones((d, d), dtype=bool), k=1)
    true_skel_u = true_skel[triu]
    pred_skel_u = pred_skel[triu]

    tp = int(np.logical_and(true_skel_u, pred_skel_u).sum())
    fp = int(np.logical_and(~true_skel_u, pred_skel_u).sum())
    fn = int(np.logical_and(true_skel_u, ~pred_skel_u).sum())

    reversed_edges = 0
    for i in range(d):
        for j in range(i + 1, d):
            t_ij, t_ji = bool(true_adj[i, j]), bool(true_adj[j, i])
            p_ij, p_ji = bool(pred_adj[i, j]), bool(pred_adj[j, i])
            if t_ij and p_ji and not p_ij:
                reversed_edges += 1
            elif t_ji and p_ij and not p_ji:
                reversed_edges += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)

    tp_dir = int(np.logical_and(true_adj, pred_adj).sum())
    fp_dir = int(np.logical_and(~true_adj, pred_adj).sum())
    fn_dir = int(np.logical_and(true_adj, ~pred_adj).sum())
    total_dir = d * (d - 1)
    tn_dir = int(total_dir - tp_dir - fp_dir - fn_dir)
    prec_dir = tp_dir / max(tp_dir + fp_dir, 1)
    rec_dir = tp_dir / max(tp_dir + fn_dir, 1)
    f1_dir = 0.0 if prec_dir + rec_dir == 0.0 else 2.0 * prec_dir * rec_dir / (prec_dir + rec_dir)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "pred_size_und": float(int(pred_skel_u.sum())),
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


def summarize_metrics(metrics: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not metrics:
        return {}
    common = sorted(set.intersection(*(set(m.keys()) for m in metrics)))
    summary: Dict[str, Dict[str, float]] = {}
    for key in common:
        values = np.asarray([float(m[key]) for m in metrics], dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            summary[key] = {"mean": float("nan"), "std": float("nan"), "n": 0}
        else:
            summary[key] = {
                "mean": float(finite.mean()),
                "std": float(finite.std(ddof=0)),
                "n": int(finite.size),
            }
    return summary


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
    # This is the post-processing used by the official CoLiDE code:
    # threshold first, then remove the smallest remaining edges until acyclic.
    W_raw = np.asarray(utils_module.to_dag(W_est, thr=float(w_threshold)), dtype=np.float64)
    np.fill_diagonal(W_raw, 0.0)
    return W_est, W_raw, sigma_est, float(runtime_sec)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run official CoLiDE-EV/NV on the existing Gaussian-linear .pt datasets."
    )
    parser.add_argument(
        "--colide-root",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/benchmark/colide"),
        help="Official CoLiDE repository containing model.py and utils.py.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/benchmark/colide_results/linear"),
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None)
    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='Comma list, e.g. "1,2,3,4,5".')
    parser.add_argument("--variant", choices=["ev", "nv", "both"], default="ev")
    parser.add_argument("--base-seed", type=int, default=0)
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
    set_all_seeds(int(args.base_seed))
    model_module, utils_module = load_colide_modules(args.colide_root)
    s_values = parse_s_list(args.s)
    variants = ["ev", "nv"] if args.variant == "both" else [str(args.variant)]
    only_m = parse_csv_ints(args.only_m)

    items = find_datasets(
        args.data_dir.expanduser().resolve(),
        recursive=bool(args.recursive),
        default_er=args.default_er,
    )
    filtered: List[Tuple[int, int, int, int, Path]] = []
    for d, s0, er, m, path in items:
        if args.only_d is not None and int(d) != int(args.only_d):
            continue
        if args.only_s0 is not None and int(s0) != int(args.only_s0):
            continue
        if args.only_er is not None and int(er) != int(args.only_er):
            continue
        if only_m is not None and int(m) not in only_m:
            continue
        filtered.append((d, s0, er, m, path))

    if not filtered:
        raise RuntimeError(f"No matching .pt datasets found under {args.data_dir}")

    out_root = args.out_dir.expanduser().resolve()
    leaderboard: Dict[str, Any] = {}

    grouped: Dict[Tuple[str, int, int, int], List[Tuple[int, Path]]] = {}
    for variant in variants:
        for d, s0, er, m, path in filtered:
            grouped.setdefault((variant, d, s0, er), []).append((m, path))

    for (variant, d, s0, er), run_list in sorted(grouped.items()):
        run_list = sorted(run_list, key=lambda x: x[0])
        group_dir = out_root / f"variant={variant}" / f"d={d}_s0={s0}_er={er}"
        raw_rows: List[Dict[str, float]] = []
        topk_rows: List[Dict[str, float]] = []

        print("\n" + "=" * 88)
        print(f"[COLIDE-{variant.upper()}] d={d} s0={s0} er={er} datasets={len(run_list)}")
        print(f"group_dir: {group_dir}")
        print("=" * 88)

        for index, (m, dataset_path) in enumerate(run_list, start=1):
            m_dir = group_dir / f"m={m}"
            metrics_path = m_dir / "metrics.json"
            result_path = m_dir / "result.pt"
            if args.skip_existing and metrics_path.exists() and result_path.exists():
                with metrics_path.open("r", encoding="utf-8") as handle:
                    existing = json.load(handle)
                raw_rows.append({k: float(v) for k, v in existing["raw"].items()})
                topk_rows.append({k: float(v) for k, v in existing["topk"].items()})
                print(f"[SKIP] m={m}: {metrics_path}")
                continue

            dataset = safe_torch_load(dataset_path, map_location="cpu")
            X, W_true, transposed = normalize_dataset_arrays(dataset)
            if X.shape[1] != d or W_true.shape != (d, d):
                raise RuntimeError(
                    f"Filename metadata and tensors disagree for {dataset_path}: "
                    f"filename d={d}, X={X.shape}, W_true={W_true.shape}"
                )

            run_seed = int(args.base_seed + 1000 * m + 10 * d + s0)
            dataset_seed = int(dataset.get("seed", run_seed))
            set_all_seeds(run_seed)
            cov_cond = covariance_condition_number(X)

            print(
                f"[{index}/{len(run_list)}] m={m} seed={run_seed} "
                f"X={X.shape} cov_cond={cov_cond:.6g} file={dataset_path.name}"
            )

            W_est, W_raw, sigma_est, runtime_sec = run_variant(
                model_module=model_module,
                utils_module=utils_module,
                variant=variant,
                X=X,
                seed=run_seed,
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

            G_true = W_true != 0
            np.fill_diagonal(G_true, False)
            G_raw = W_raw != 0
            np.fill_diagonal(G_raw, False)
            k_true = int(G_true.sum())
            W_topk = hard_adj_topk_global(W_est, k_true)
            G_topk = W_topk != 0
            np.fill_diagonal(G_topk, False)

            raw_metrics = eval_dag_metrics_whole(G_true, G_raw)
            topk_metrics = eval_dag_metrics_whole(G_true, G_topk)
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
                "method_scope": "linear SEM",
                "official_repository": "SAMiatto/colide",
                "d": int(d),
                "s0": int(s0),
                "er": int(er),
                "m": int(m),
                "seed": int(run_seed),
                "dataset_seed": int(dataset_seed),
                "dataset_path": str(dataset_path),
                "X_shape": [int(v) for v in X.shape],
                "X_was_transposed": bool(transposed),
                "cov_cond": float(cov_cond),
                "runtime_sec": float(runtime_sec),
                "true_edges": int(k_true),
                "estimated_sigma": to_jsonable(np.asarray(sigma_est)),
                "cfg_used": config,
                "postprocessing": {
                    "raw": "official to_dag(W_est, thr=w_threshold)",
                    "topk": "exact global top-k by |W_est| with k equal to the true edge count; no extra DAG projection",
                },
                "raw": raw_metrics,
                "topk": topk_metrics,
            }

            m_dir.mkdir(parents=True, exist_ok=True)
            save_json(metrics_path, payload)
            torch.save(
                {
                    **payload,
                    "W_true": torch.as_tensor(W_true, dtype=torch.float64),
                    "W_est": torch.as_tensor(W_est, dtype=torch.float64),
                    "A_est": torch.as_tensor(W_raw, dtype=torch.float64),
                    "A_topk": torch.as_tensor(W_topk, dtype=torch.float64),
                    "sigma_est": torch.as_tensor(np.asarray(sigma_est), dtype=torch.float64),
                },
                result_path,
            )

            raw_rows.append(raw_metrics)
            topk_rows.append(topk_metrics)
            print(
                f"  raw dSHD={raw_metrics['shd_directed_edgewise']:.0f} "
                f"F1-dir={raw_metrics['f1_dir']:.4f}; "
                f"topk dSHD={topk_metrics['shd_directed_edgewise']:.0f} "
                f"F1-dir={topk_metrics['f1_dir']:.4f}; "
                f"time={runtime_sec:.2f}s"
            )

        summary = {
            "method": f"CoLiDE-{variant.upper()}",
            "variant": variant,
            "d": int(d),
            "s0": int(s0),
            "er": int(er),
            "n_datasets": int(len(raw_rows)),
            "raw": summarize_metrics(raw_rows),
            "topk": summarize_metrics(topk_rows),
        }
        save_json(group_dir / "summary.json", summary)
        key = f"variant={variant}/d={d}_s0={s0}_er={er}"
        leaderboard[key] = summary

    save_json(out_root / "leaderboard.json", {"groups": leaderboard})
    print(f"\nSaved leaderboard: {out_root / 'leaderboard.json'}")


if __name__ == "__main__":
    main()