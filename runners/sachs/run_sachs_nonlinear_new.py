from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import pandas as pd
except Exception as e:
    raise RuntimeError("This script requires pandas. Install with: pip install pandas") from e

# Match the nonlinear runner's numerical setting as closely as possible.
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: Optional[str]) -> torch.device:
    if device_arg is not None and str(device_arg).strip():
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_ground_truth_like_csv(path: Path) -> bool:
    """Return True for Sachs ground-truth CSV files so they are not pooled as data."""
    name = path.name.lower()
    stem = path.stem.lower()
    return (
        name in {"ground_truth.csv", "groundtruth.csv"}
        or "ground_truth" in stem
        or "groundtruth" in stem
        or stem in {"gt", "gt17", "sachs17", "sachs_17edge", "ground_truth_17edge"}
    )


def find_data_files(root: Path, data_files_dir: Optional[Path], gt_path_arg: Optional[Path] = None) -> Tuple[Path, List[Path], Path]:
    root = root.expanduser().resolve()
    if data_files_dir is not None:
        data_dir = data_files_dir.expanduser().resolve()
    else:
        candidates = [root / "Data Files", root / "sachs" / "Data Files", root]
        data_dir = next((p for p in candidates if p.exists() and p.is_dir()), root)

    all_csv = sorted(data_dir.glob("*.csv"))
    if not all_csv:
        all_csv = sorted(root.rglob("*.csv"))
    if not all_csv:
        raise FileNotFoundError(f"No CSV files found under {root}")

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

    # Exclude every ground-truth-like CSV from data pooling, not only the selected one.
    # This prevents a saved 17-edge ground-truth CSV from being read as a data condition under --dataset all.
    data_files = []
    for p in all_csv:
        pr = p.expanduser().resolve()
        if pr == gt_path:
            continue
        if is_ground_truth_like_csv(p):
            continue
        if p.name.startswith("."):
            continue
        data_files.append(p)

    if not data_files:
        raise FileNotFoundError(f"No Sachs data CSV files found after excluding ground-truth files under {data_dir}")
    return data_dir, data_files, gt_path

def read_csv_robust(path: Path) -> pd.DataFrame:
    last_err: Optional[Exception] = None
    for sep in [",", ";", "\t", r"\s+"]:
        try:
            df = pd.read_csv(path, sep=sep, engine="python")
            if df.shape[1] >= 2:
                return df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not read {path}: {last_err}")


def normalize_name(x: Any) -> str:
    return str(x).strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def select_numeric_columns(df: pd.DataFrame, *, drop_obvious_index: bool = True) -> pd.DataFrame:
    df = df.copy()
    for c in list(df.columns):
        if str(c).lower().startswith("unnamed"):
            df = df.drop(columns=[c])

    num = df.apply(pd.to_numeric, errors="coerce")
    keep = [c for c in num.columns if num[c].notna().all()]
    num = num[keep]

    if drop_obvious_index and num.shape[1] == 12:
        first = num.iloc[:, 0].to_numpy()
        if np.allclose(first, np.arange(first.size)) or np.allclose(first, np.arange(1, first.size + 1)):
            num = num.iloc[:, 1:]

    if num.shape[1] != 11:
        raise ValueError(
            f"Expected 11 numeric Sachs columns after parsing, got {num.shape[1]}. Columns={list(num.columns)}"
        )
    return num


def load_sachs_data(
    data_files: Sequence[Path],
    dataset: str,
    max_rows: Optional[int],
    seed: int,
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, Any]]:
    files_by_name = {p.name.lower(): p for p in data_files}
    files_by_stem = {p.stem.lower(): p for p in data_files}
    dataset_key = dataset.lower().strip()

    if dataset_key in {"all", "concat", "pooled"}:
        chosen = list(data_files)
    elif dataset_key in files_by_name:
        chosen = [files_by_name[dataset_key]]
    elif dataset_key in files_by_stem:
        chosen = [files_by_stem[dataset_key]]
    else:
        available = ", ".join(p.name for p in data_files)
        raise ValueError(f"Unknown --dataset {dataset!r}. Available: all, {available}")

    frames: List[pd.DataFrame] = []
    per_file_rows: Dict[str, int] = {}
    colnames: Optional[List[str]] = None
    for p in chosen:
        df = select_numeric_columns(read_csv_robust(p))
        if colnames is None:
            colnames = [str(c) for c in df.columns]
        else:
            cur_norm = [normalize_name(c) for c in df.columns]
            base_norm = [normalize_name(c) for c in colnames]
            if set(cur_norm) == set(base_norm):
                rename = {c: colnames[base_norm.index(normalize_name(c))] for c in df.columns}
                df = df.rename(columns=rename)[colnames]
            elif cur_norm != base_norm:
                raise ValueError(f"Column mismatch in {p.name}: {list(df.columns)} vs {colnames}")
        frames.append(df)
        per_file_rows[p.name] = int(df.shape[0])

    X = pd.concat(frames, axis=0, ignore_index=True).to_numpy(dtype=np.float64)
    n_before = int(X.shape[0])
    if max_rows is not None and int(max_rows) > 0 and X.shape[0] > int(max_rows):
        rng = np.random.default_rng(seed)
        idx = rng.choice(X.shape[0], size=int(max_rows), replace=False)
        X = X[np.sort(idx)]

    assert colnames is not None
    info = {
        "dataset": dataset,
        "files": [p.name for p in chosen],
        "per_file_rows": per_file_rows,
        "n_before_max_rows": n_before,
        "n_used": int(X.shape[0]),
    }
    return X, colnames, [p.name for p in chosen], info


def parse_ground_truth(gt_path: Path, var_names: Sequence[str]) -> np.ndarray:
    df = read_csv_robust(gt_path)
    d = len(var_names)
    norm_vars = [normalize_name(v) for v in var_names]
    name_to_idx = {v: i for i, v in enumerate(norm_vars)}

    candidate_numeric_cols = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().all()]
    if len(candidate_numeric_cols) >= d:
        matched_cols = [c for c in df.columns if normalize_name(c) in name_to_idx]
        if len(matched_cols) == d:
            mat_cols = matched_cols
            col_order = [name_to_idx[normalize_name(c)] for c in mat_cols]
        else:
            mat_cols = candidate_numeric_cols[-d:]
            col_order = list(range(d))

        mat = df[mat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if mat.shape[0] >= d:
            row_order = list(range(d))
            first_col = df.iloc[:, 0].astype(str).map(normalize_name).tolist()
            if set(norm_vars).issubset(set(first_col)):
                row_order = [first_col.index(v) for v in norm_vars]
            mat = mat[row_order, :]
            out = np.zeros((d, d), dtype=bool)
            for j_src, j_dst in enumerate(col_order):
                out[:, j_dst] = mat[:, j_src] != 0
            np.fill_diagonal(out, False)
            if out.sum() > 0:
                return out

    lower_cols = {str(c).lower(): c for c in df.columns}
    src_col = next((lower_cols[c] for c in ["source", "src", "from", "cause", "parent"] if c in lower_cols), None)
    dst_col = next((lower_cols[c] for c in ["target", "dst", "to", "effect", "child"] if c in lower_cols), None)
    if src_col is None or dst_col is None:
        src_col, dst_col = df.columns[:2]

    out = np.zeros((d, d), dtype=bool)
    for _, row in df.iterrows():
        s = normalize_name(row[src_col])
        t = normalize_name(row[dst_col])
        if s in name_to_idx and t in name_to_idx:
            out[name_to_idx[s], name_to_idx[t]] = True
    np.fill_diagonal(out, False)
    if out.sum() == 0:
        raise ValueError(f"Parsed zero ground-truth edges from {gt_path}. Columns={list(df.columns)}")
    return out


def standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def reachability_from_adj(adj: np.ndarray) -> np.ndarray:
    """Boolean transitive closure of a directed adjacency matrix."""
    reach = (np.asarray(adj) != 0).copy()
    d = reach.shape[0]
    np.fill_diagonal(reach, False)
    for k in range(d):
        reach |= (reach[:, [k]] & reach[[k], :])
    np.fill_diagonal(reach, False)
    return reach


def make_gt_reach_order_tensors(
    W_true: np.ndarray,
    *,
    mode: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Build oracle T supervision from Sachs ground-truth adjacency.

    only_reach: if i leadsto j in the true graph closure, supervise T_ij=1 and T_ji=0.
    direct_edges: same idea but only for direct true edges.
    """
    W = np.asarray(W_true, dtype=bool).copy()
    np.fill_diagonal(W, False)
    if mode == "none":
        return None, None, {"enabled": False, "mode": "none"}
    if mode == "only_reach":
        pos = reachability_from_adj(W)
    elif mode == "direct_edges":
        pos = W.copy()
    else:
        raise ValueError(f"Unknown --gt-order-mode {mode!r}. Use none, only_reach, or direct_edges.")

    O = np.zeros_like(pos, dtype=np.float32)
    M = np.zeros_like(pos, dtype=np.float32)
    rows, cols = np.where(pos)
    for i, j in zip(rows.tolist(), cols.tolist()):
        if i == j:
            continue
        O[i, j] = 1.0
        M[i, j] = 1.0
        if not bool(pos[j, i]):
            O[j, i] = 0.0
            M[j, i] = 1.0
    np.fill_diagonal(O, 0.0)
    np.fill_diagonal(M, 0.0)
    stats = {
        "enabled": True,
        "source": "sachs_ground_truth",
        "mode": mode,
        "true_direct_edges": int(W.sum()),
        "true_reach_edges": int(reachability_from_adj(W).sum()),
        "positive_entries": int(O.sum()),
        "supervised_entries": int(M.sum()),
        "negative_entries": int(M.sum() - O.sum()),
        "meaning": "For each true i leadsto j pair, supervise T_ij=1 and T_ji=0.",
        "note": "Oracle supervision from consensus graph; use only as a diagnostic/ablation, not a fair real-data result.",
    }
    return torch.as_tensor(O, dtype=dtype, device=device), torch.as_tensor(M, dtype=dtype, device=device), stats



def load_order_csv_tensors(
    order_o_csv: Path,
    order_m_csv: Path,
    var_names: Sequence[str],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load external pairwise reachability supervision matrices O and M from CSV.

    The expected format is a square CSV saved from a pandas DataFrame with row index and
    column names equal to Sachs variable names.  Rows/columns are aligned to var_names
    using normalize_name(), so minor formatting differences are tolerated.
    """
    order_o_csv = order_o_csv.expanduser().resolve()
    order_m_csv = order_m_csv.expanduser().resolve()
    if not order_o_csv.exists():
        raise FileNotFoundError(f"--order-o-csv does not exist: {order_o_csv}")
    if not order_m_csv.exists():
        raise FileNotFoundError(f"--order-m-csv does not exist: {order_m_csv}")

    def read_matrix_csv(path: Path) -> pd.DataFrame:
        # First try the standard pandas DataFrame.to_csv format with an index column.
        df = pd.read_csv(path, index_col=0)
        if df.shape[0] == len(var_names) and df.shape[1] == len(var_names):
            return df
        # Fall back to no index column.
        df2 = pd.read_csv(path)
        if df2.shape[0] == len(var_names) and df2.shape[1] == len(var_names):
            df2.index = list(var_names)
            return df2
        raise ValueError(
            f"Expected a {len(var_names)}x{len(var_names)} matrix in {path}, "
            f"got indexed shape {df.shape} or raw shape {df2.shape}."
        )

    O_df = read_matrix_csv(order_o_csv)
    M_df = read_matrix_csv(order_m_csv)

    norm_rows_o = {normalize_name(x): x for x in O_df.index}
    norm_cols_o = {normalize_name(x): x for x in O_df.columns}
    norm_rows_m = {normalize_name(x): x for x in M_df.index}
    norm_cols_m = {normalize_name(x): x for x in M_df.columns}
    norm_vars = [normalize_name(v) for v in var_names]

    missing = []
    for v in norm_vars:
        if v not in norm_rows_o or v not in norm_cols_o or v not in norm_rows_m or v not in norm_cols_m:
            missing.append(v)
    if missing:
        raise ValueError(
            f"Order CSV row/column names do not match Sachs variables. Missing normalized names: {missing}. "
            f"var_names={list(var_names)}, O_rows={list(O_df.index)}, O_cols={list(O_df.columns)}"
        )

    row_order_o = [norm_rows_o[v] for v in norm_vars]
    col_order_o = [norm_cols_o[v] for v in norm_vars]
    row_order_m = [norm_rows_m[v] for v in norm_vars]
    col_order_m = [norm_cols_m[v] for v in norm_vars]

    O_np = O_df.loc[row_order_o, col_order_o].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    M_np = M_df.loc[row_order_m, col_order_m].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)

    if O_np.shape != M_np.shape or O_np.shape != (len(var_names), len(var_names)):
        raise ValueError(f"Order O/M shapes mismatch: O={O_np.shape}, M={M_np.shape}, d={len(var_names)}")

    # Normalize to binary masks/targets and enforce no diagonal supervision.
    M_np = (M_np != 0).astype(np.float32)
    O_np = (O_np != 0).astype(np.float32)
    O_np = O_np * M_np
    np.fill_diagonal(O_np, 0.0)
    np.fill_diagonal(M_np, 0.0)

    stats = {
        "enabled": True,
        "source": "external_order_csv",
        "order_o_csv": str(order_o_csv),
        "order_m_csv": str(order_m_csv),
        "positive_entries": int(O_np.sum()),
        "supervised_entries": int(M_np.sum()),
        "negative_entries": int(M_np.sum() - O_np.sum()),
        "meaning": "External O/M matrices. O_ij=1 with M_ij=1 means i leadsto j; O_ij=0 with M_ij=1 is a zero/reverse-exclusion target.",
    }
    return (
        torch.as_tensor(O_np, dtype=dtype, device=device),
        torch.as_tensor(M_np, dtype=dtype, device=device),
        stats,
    )

def covariance_condition_number(X_std: np.ndarray) -> float:
    cov = np.cov(np.asarray(X_std, dtype=np.float64), rowvar=False)
    return float(np.linalg.cond(cov))


def hard_adj_topk_global(A: torch.Tensor, k: int) -> torch.Tensor:
    A = A.detach().clone()
    d = A.shape[0]
    A.fill_diagonal_(0.0)
    if k <= 0:
        return torch.zeros_like(A)
    flat = A.abs().flatten()
    mask = ~torch.eye(d, dtype=torch.bool, device=A.device).flatten()
    vals = flat[mask]
    k = min(int(k), int(vals.numel()))
    if k == 0:
        return torch.zeros_like(A)
    # Use exact top-k indices, not a threshold, so nnz_pred is exactly k unless all scores are zero.
    vals2 = vals.clone()
    top_local = torch.topk(vals2, k=k, largest=True).indices
    full_idx = torch.nonzero(mask, as_tuple=False).flatten()[top_local]
    out = torch.zeros_like(A).flatten()
    src = A.flatten()
    out[full_idx] = src[full_idx]
    return out.reshape_as(A)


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
    dir_shd = int(np.logical_xor(G_true, G_hat).sum())

    pair_shd = 0
    rev = 0
    for i in range(d):
        for j in range(i + 1, d):
            t_ij, t_ji = G_true[i, j], G_true[j, i]
            h_ij, h_ji = G_hat[i, j], G_hat[j, i]
            t_any, h_any = bool(t_ij or t_ji), bool(h_ij or h_ji)
            if t_any != h_any:
                pair_shd += 1
            elif t_any and h_any and (t_ij != h_ij or t_ji != h_ji):
                rev += 1
                pair_shd += 1

    return {
        "nnz_true": float(true),
        "nnz_pred": float(pred),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "fdr": float(fp / max(pred, 1)),
        "tpr": float(tp / max(true, 1)),
        "fpr": float(fp / max(d * (d - 1) - true, 1)),
        "precision": float(tp / max(pred, 1)),
        "recall": float(tp / max(true, 1)),
        "shd_directed_edgewise": float(dir_shd),
        "shd_structural": float(pair_shd),
        "reversed_pairs": float(rev),
    }


def weight_summary(W: np.ndarray) -> Dict[str, Any]:
    A = np.asarray(W, dtype=np.float64).copy()
    np.fill_diagonal(A, 0.0)
    vals = np.abs(A[~np.eye(A.shape[0], dtype=bool)])
    return {
        "abs_max": float(vals.max()) if vals.size else 0.0,
        "abs_p99": float(np.quantile(vals, 0.99)) if vals.size else 0.0,
        "abs_p95": float(np.quantile(vals, 0.95)) if vals.size else 0.0,
        "abs_p90": float(np.quantile(vals, 0.90)) if vals.size else 0.0,
        "abs_p75": float(np.quantile(vals, 0.75)) if vals.size else 0.0,
        "num_abs_gt_0.05": int((vals > 0.05).sum()),
        "num_abs_gt_0.1": int((vals > 0.1).sum()),
        "num_abs_gt_0.2": int((vals > 0.2).sum()),
        "num_abs_gt_0.3": int((vals > 0.3).sum()),
        "num_abs_gt_0.4": int((vals > 0.4).sum()),
        "num_abs_gt_0.6": int((vals > 0.6).sum()),
    }


def top_edges_by_weight(W: np.ndarray, W_true: np.ndarray, var_names: Sequence[str], top_n: int = 30) -> List[Dict[str, Any]]:
    A = np.asarray(W, dtype=np.float64).copy()
    d = A.shape[0]
    np.fill_diagonal(A, 0.0)
    scores = np.abs(A).reshape(-1)
    diag = np.eye(d, dtype=bool).reshape(-1)
    scores[diag] = -np.inf
    order = np.argsort(scores)[::-1][: min(int(top_n), d * (d - 1))]
    rows: List[Dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        i, j = divmod(int(idx), d)
        rows.append({
            "rank": int(rank),
            "from": str(var_names[i]),
            "to": str(var_names[j]),
            "weight": float(A[i, j]),
            "abs_weight": float(abs(A[i, j])),
            "is_true": bool(W_true[i, j]),
            "is_reversed_true": bool(W_true[j, i]),
        })
    return rows


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def parse_s_list(s: str) -> List[float]:
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run your nonlinear WG-DAGMA-style solver on Sachs.")
    parser.add_argument("--sachs-root", type=Path, default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/sachs"))
    parser.add_argument("--data-files-dir", type=Path, default=None, help="Optional explicit path to Sachs 'Data Files' directory.")
    parser.add_argument("--gt-path", type=Path, default=None, help="Optional explicit ground-truth CSV path. Use this for the bnlearn 17-edge Sachs DAG.")
    parser.add_argument("--algo-dir", type=Path, default=Path(__file__).resolve().parent, help="Directory containing differentiable_nonlinear_newv2.py")
    parser.add_argument("--out-dir", type=Path, default=Path("sachs_nonlinear_newv2_output"))
    parser.add_argument("--dataset", type=str, default="all", help="all/concat/pooled or one condition file, e.g. cd3cd28.csv")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional subsample for smoke test; 0 means use all rows.")

    # CLI-compatibility arguments from your synthetic nonlinear runner.
    parser.add_argument("--only-mode", type=str, default="no_order")
    parser.add_argument("--order-mode", type=str, default="none", choices=["none", "both", "only_back", "only_reach"])
    parser.add_argument("--dataset-order-mode", type=str, default="none", choices=["legacy", "none"])
    parser.add_argument("--policy", type=str, default="standard", choices=["standard", "no_cycle"])

    # Nonlinear config defaults follow run_differentiable_nonlinear_newv2_inter.py.
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--mu-init", type=float, default=1.0)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=str, default="1.0")
    parser.add_argument("--warm-iter", type=int, default=10000)
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--decoder-style", type=str, default="dagma")
    parser.add_argument("--decoder-depth", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--init-decoder-zero", type=int, default=1)
    parser.add_argument("--allow-self-loops", type=int, default=1)
    parser.add_argument("--data-loss", type=str, default="log_mse", choices=["log_mse", "mse"])
    parser.add_argument("--lambda-A-l1", type=float, default=0.01)
    parser.add_argument("--lambda-dec-l2", type=float, default=0.005)
    parser.add_argument("--lambda-G-l1", type=float, default=0.0)
    parser.add_argument("--barrier-on", type=str, default="A", choices=["A", "none"])
    parser.add_argument("--barrier-w-A", type=float, default=1.0)
    parser.add_argument("--mu-order", type=float, default=1.0)
    parser.add_argument("--mu-order-factor", type=float, default=0.5)
    parser.add_argument("--mu-cycle", type=float, default=0.1)
    parser.add_argument("--mu-cycle-factor", type=float, default=0.1)
    parser.add_argument("--a-to-p-mode", type=str, default="ratio", choices=["ratio", "exp", "sigmoid"])
    parser.add_argument("--a-to-p-c", type=float, default=0.1)
    parser.add_argument("--a-to-p-eps", type=float, default=1e-8)
    parser.add_argument("--w-threshold", type=float, default=0.3)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--order-every", type=int, default=1)
    parser.add_argument("--order-loss-mode", type=str, default="bce_logits", choices=["bce_logits", "softplus_logp", "bce_prob"])
    parser.add_argument("--order-eps-bce", type=float, default=1e-4)
    parser.add_argument("--order-balance", type=int, default=1)
    parser.add_argument("--order-dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--cycle-every", type=int, default=1)
    parser.add_argument("--cycle-loss-mode", type=str, default="bce_logits", choices=["bce_logits", "softplus_logp", "bce_prob"])
    parser.add_argument("--cycle-eps-bce", type=float, default=1e-4)
    parser.add_argument("--hard-forbid-direct-from-order", type=int, default=1)
    parser.add_argument("--use-gt-reach-order", type=int, default=0, help="If 1, derive oracle reachability/order labels from Sachs Ground_Truth.csv and pass them to the nonlinear order loss.")
    parser.add_argument("--gt-order-mode", type=str, default="only_reach", choices=["none", "only_reach", "direct_edges"], help="How to build oracle T labels: only_reach uses transitive closure; direct_edges uses direct edges only.")
    parser.add_argument("--order-cue-source", type=str, default="auto", choices=["auto", "none", "gt_reach", "csv"], help="Order cue source. auto preserves legacy --use-gt-reach-order behavior; csv loads --order-o-csv/--order-m-csv.")
    parser.add_argument("--order-o-csv", type=Path, default=None, help="CSV for external order target matrix O.")
    parser.add_argument("--order-m-csv", type=Path, default=None, help="CSV for external order mask matrix M.")
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--smnc-rounds", type=int, default=0)
    parser.add_argument("--smnc-logit-clip", type=float, default=50.0)
    parser.add_argument("--head-dtype", type=str, default="float32", choices=["float32", "float64"])

    args = parser.parse_args()

    algo_dir = args.algo_dir.expanduser().resolve()
    if str(algo_dir) not in sys.path:
        sys.path.insert(0, str(algo_dir))
    from differentiable_nonlinear_newv2 import DagmaNonlinearNewV2Config, DagmaTorchNonlinearWGNewV2

    set_all_seeds(int(args.seed))
    device = choose_device(args.device)

    data_dir, data_files, gt_path = find_data_files(args.sachs_root, args.data_files_dir, args.gt_path)
    X_np, var_names, chosen_files, data_info = load_sachs_data(
        data_files=data_files,
        dataset=args.dataset,
        max_rows=(None if int(args.max_rows) <= 0 else int(args.max_rows)),
        seed=int(args.seed),
    )
    W_true_bool = parse_ground_truth(gt_path, var_names)
    X_np = standardize(X_np)
    cov_cond = covariance_condition_number(X_np)

    d = X_np.shape[1]
    if d != 11 or W_true_bool.shape != (11, 11):
        raise RuntimeError(f"Unexpected Sachs shape: X={X_np.shape}, W_true={W_true_bool.shape}")

    hidden = int(args.hidden) if args.hidden is not None else (10 if d <= 30 else 20)
    mu_cycle_effective = 0.0 if str(args.policy) == "no_cycle" else float(args.mu_cycle)

    order_O = None
    order_M = None
    order_stats: Dict[str, Any] = {"enabled": False, "source": "none"}
    order_dtype_torch = torch.float32 if str(args.order_dtype) == "float32" else torch.float64
    order_cue_source = str(args.order_cue_source)
    if order_cue_source == "auto":
        order_cue_source = "gt_reach" if bool(int(args.use_gt_reach_order)) else "none"

    if order_cue_source == "gt_reach" and str(args.gt_order_mode) != "none":
        order_O, order_M, order_stats = make_gt_reach_order_tensors(
            W_true_bool,
            mode=str(args.gt_order_mode),
            device=device,
            dtype=order_dtype_torch,
        )
        if bool(int(args.use_gt_reach_order)) is False:
            order_stats["legacy_use_gt_reach_order_flag"] = False
    elif order_cue_source == "csv":
        if args.order_o_csv is None or args.order_m_csv is None:
            raise ValueError("--order-cue-source csv requires both --order-o-csv and --order-m-csv")
        order_O, order_M, order_stats = load_order_csv_tensors(
            args.order_o_csv,
            args.order_m_csv,
            var_names,
            device=device,
            dtype=order_dtype_torch,
        )
    elif order_cue_source == "none":
        order_stats = {"enabled": False, "source": "none"}
    else:
        raise ValueError(f"Unsupported order cue source: {order_cue_source}")

    if order_O is not None and float(args.mu_order) == 0.0:
        print("[WARN] Order supervision is enabled but --mu-order=0, so the T_ij/T_ji order loss has zero weight.")

    cfg = DagmaNonlinearNewV2Config(
        T=int(args.T),
        mu_init=float(args.mu_init),
        mu_factor=float(args.mu_factor),
        s=parse_s_list(args.s),
        warm_iter=int(args.warm_iter),
        max_iter=int(args.max_iter),
        lr=float(args.lr),
        checkpoint=int(args.checkpoint),
        tol=float(args.tol),
        decoder_style=str(args.decoder_style),
        decoder_depth=int(args.decoder_depth),
        hidden=hidden,
        bias=True,
        init_decoder_zero=bool(int(args.init_decoder_zero)),
        allow_self_loops=bool(int(args.allow_self_loops)),
        data_loss=str(args.data_loss),
        lambda_A_l1=float(args.lambda_A_l1),
        lambda_dec_l2=float(args.lambda_dec_l2),
        lambda_G_l1=float(args.lambda_G_l1),
        barrier_on=str(args.barrier_on),
        barrier_w_A=float(args.barrier_w_A),
        w_threshold=float(args.w_threshold),
        hard_forbid_direct_from_order=bool(int(args.hard_forbid_direct_from_order)),
        mu_order=float(args.mu_order),
        mu_order_factor=float(args.mu_order_factor),
        order_every=int(args.order_every),
        order_balance=bool(int(args.order_balance)),
        order_dtype=str(args.order_dtype),
        order_loss_mode=str(args.order_loss_mode),
        order_eps_bce=float(args.order_eps_bce),
        mu_cycle=mu_cycle_effective,
        mu_cycle_factor=float(args.mu_cycle_factor),
        cycle_every=int(args.cycle_every),
        cycle_loss_mode=str(args.cycle_loss_mode),
        cycle_eps_bce=float(args.cycle_eps_bce),
        a_to_p_mode=str(args.a_to_p_mode),
        a_to_p_c=float(args.a_to_p_c),
        a_to_p_eps=float(args.a_to_p_eps),
        smnc_tau=float(args.smnc_tau),
        smnc_scale_tau=float(args.smnc_scale_tau),
        smnc_gamma=float(args.smnc_gamma),
        smnc_rounds=int(args.smnc_rounds),
        smnc_logit_clip=float(args.smnc_logit_clip),
        head_dtype=str(args.head_dtype),
        verbose=bool(int(args.verbose)),
    )

    out_dir = args.out_dir.expanduser().resolve() / f"dataset={args.dataset}_seed={int(args.seed)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = torch.as_tensor(X_np, dtype=torch.float64, device=device)

    print("=" * 80)
    print("[SACHS NONLINEAR RUN]")
    print(f"data_dir     : {data_dir}")
    print(f"ground_truth : {gt_path}")
    print(f"files        : {chosen_files}")
    print(f"X shape      : {tuple(X.shape)}")
    print(f"variables    : {var_names}")
    print(f"true edges   : {int(W_true_bool.sum())}")
    print(f"cov_cond     : {cov_cond:.6g}")
    print(f"device       : {device}")
    print(f"out_dir      : {out_dir}")
    print(f"cfg          : {json.dumps(asdict(cfg), ensure_ascii=False)}")
    print(f"order_sup    : {json.dumps(order_stats, ensure_ascii=False)}")
    print("=" * 80)

    model = DagmaTorchNonlinearWGNewV2(d=d, device=device, dtype=torch.float64, verbose=bool(int(args.verbose)))
    A_est = model.fit(X, cfg, order_O=order_O, order_M=order_M)

    A_est_cpu = A_est.detach().cpu()
    W_mag_cpu = model.W_mag_est.detach().cpu() if model.W_mag_est is not None else A_est_cpu
    G_hat_raw = (A_est_cpu.abs().numpy() > 0.0)
    np.fill_diagonal(G_hat_raw, False)
    raw_metrics = eval_metrics(W_true_bool, G_hat_raw)

    k_true = int(W_true_bool.sum())
    A_topk = hard_adj_topk_global(W_mag_cpu, k=k_true)
    G_hat_topk = (A_topk.abs().numpy() > 0.0)
    np.fill_diagonal(G_hat_topk, False)
    topk_metrics = eval_metrics(W_true_bool, G_hat_topk)

    W_mag_np = W_mag_cpu.numpy()
    payload = {
        "data_info": data_info,
        "var_names": list(var_names),
        "ground_truth_path": str(gt_path),
        "device": str(device),
        "seed": int(args.seed),
        "cov_cond": float(cov_cond),
        "policy": str(args.policy),
        "cli_compat": {
            "only_mode": str(args.only_mode),
            "order_mode": str(args.order_mode),
            "dataset_order_mode": str(args.dataset_order_mode),
        },
        "order_supervision": order_stats,
        "run_diagnostics": {
            "cov_cond": float(cov_cond),
            "cov_cond_log10": float(np.log10(cov_cond)) if cov_cond > 0 else None,
            "mu_cycle_input": float(args.mu_cycle),
            "mu_cycle_effective": float(mu_cycle_effective),
            "hidden_effective": int(hidden),
            "warm_iter_effective": int(cfg.warm_iter),
            "max_iter_effective": int(cfg.max_iter),
        },
        "cfg": asdict(cfg),
        "weight_summary": weight_summary(W_mag_np),
        "top_edges_by_weight": top_edges_by_weight(W_mag_np, W_true_bool, var_names, top_n=30),
        "raw": raw_metrics,
        "topk": topk_metrics,
    }
    save_json(out_dir / "metrics.json", payload)
    torch.save(
        {
            **payload,
            "X_shape": tuple(X.shape),
            "W_true": torch.as_tensor(W_true_bool.astype(np.float64)),
            "A_est": A_est_cpu,
            "W_mag_est": W_mag_cpu,
            "A_topk": A_topk.detach().cpu(),
            "G_est": model.G_est.detach().cpu() if model.G_est is not None else None,
            "scale_scores_est": model.scale_scores_est.detach().cpu() if model.scale_scores_est is not None else None,
            "S_all_est": model.S_all_est.detach().cpu() if model.S_all_est is not None else None,
            "R_all_est": model.R_all_est.detach().cpu() if model.R_all_est is not None else None,
        },
        out_dir / "result.pt",
    )

    print("\n[RESULT RAW]")
    print(json.dumps(raw_metrics, indent=2))
    print("\n[RESULT TOPK_TRUE_EDGES]")
    print(json.dumps(topk_metrics, indent=2))
    print("\n[WEIGHT SUMMARY]")
    print(json.dumps(payload["weight_summary"], indent=2))
    print(f"\nSaved: {out_dir / 'metrics.json'}")
    print(f"Saved: {out_dir / 'result.pt'}")


if __name__ == "__main__":
    main()
