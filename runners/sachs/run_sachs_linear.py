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

# Match your existing runner's numerical setting.
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: Optional[str]) -> torch.device:
    if device_arg is not None and device_arg.strip():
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


def find_data_files(root: Path, data_files_dir: Optional[Path]) -> Tuple[Path, List[Path], Path]:
    """Find Sachs data csv files and Ground_Truth.csv under the Zenodo extraction directory."""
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

    gt_candidates = [p for p in all_csv if p.name.lower() == "ground_truth.csv"]
    if not gt_candidates:
        gt_candidates = sorted(root.rglob("Ground_Truth.csv"))
    if not gt_candidates:
        raise FileNotFoundError(f"Could not find Ground_Truth.csv under {root}")
    gt_path = gt_candidates[0]

    # Match the nonlinear runner: reference graphs are not observation tables.
    data_files = [
        p for p in all_csv
        if p.resolve() != gt_path.resolve() and not is_ground_truth_like_csv(p)
    ]
    data_files = [p for p in data_files if not p.name.startswith(".")]
    if not data_files:
        raise FileNotFoundError(f"No Sachs data CSV files found after excluding {gt_path}")
    return data_dir, data_files, gt_path


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read comma/semicolon/tab/space separated csv-like files robustly."""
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
    # Drop unnamed index columns if present.
    for c in list(df.columns):
        cname = str(c).lower()
        if cname.startswith("unnamed"):
            df = df.drop(columns=[c])

    num = df.apply(pd.to_numeric, errors="coerce")
    keep = [c for c in num.columns if num[c].notna().all()]
    num = num[keep]

    # Some CSVs have a first numeric row id column; Sachs should have exactly 11 variables.
    if drop_obvious_index and num.shape[1] == 12:
        first = num.iloc[:, 0].to_numpy()
        if np.allclose(first, np.arange(first.size)) or np.allclose(first, np.arange(1, first.size + 1)):
            num = num.iloc[:, 1:]

    if num.shape[1] != 11:
        raise ValueError(
            f"Expected 11 numeric Sachs columns after parsing, got {num.shape[1]}. "
            f"Columns={list(num.columns)}"
        )
    return num


def load_sachs_data(
    data_files: Sequence[Path],
    dataset: str,
    max_rows: Optional[int],
    seed: int,
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, Any]]:
    """
    dataset='all' concatenates all 14 Sachs condition files.
    dataset can also be one filename stem/name, e.g. cd3cd28 or cd3cd28.csv.
    """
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
            # Align by normalized column names when possible; otherwise keep file order.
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
    if max_rows is not None and int(max_rows) > 0 and X.shape[0] > int(max_rows):
        rng = np.random.default_rng(seed)
        idx = rng.choice(X.shape[0], size=int(max_rows), replace=False)
        X = X[np.sort(idx)]

    assert colnames is not None
    info = {
        "dataset": dataset,
        "files": [p.name for p in chosen],
        "per_file_rows": per_file_rows,
        "n_before_max_rows": int(sum(per_file_rows.values())),
        "n_used": int(X.shape[0]),
    }
    return X, colnames, [p.name for p in chosen], info


def parse_ground_truth(gt_path: Path, var_names: Sequence[str]) -> np.ndarray:
    """Parse Ground_Truth.csv as either an adjacency matrix or an edge list."""
    df = read_csv_robust(gt_path)
    d = len(var_names)
    norm_vars = [normalize_name(v) for v in var_names]
    name_to_idx = {v: i for i, v in enumerate(norm_vars)}

    # Case 1: adjacency matrix with row names in first column and variable columns.
    cols_norm = [normalize_name(c) for c in df.columns]
    numeric = df.apply(pd.to_numeric, errors="coerce")

    candidate_numeric_cols = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().all()]
    if len(candidate_numeric_cols) >= d:
        # Prefer columns whose names match variables; otherwise use the last d numeric columns.
        matched_cols = [c for c in df.columns if normalize_name(c) in name_to_idx]
        if len(matched_cols) == d:
            mat_cols = matched_cols
            col_order = [name_to_idx[normalize_name(c)] for c in mat_cols]
        else:
            mat_cols = candidate_numeric_cols[-d:]
            col_order = list(range(d))

        mat = df[mat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if mat.shape[0] >= d:
            # If first column contains row names, reorder rows to var_names.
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

    # Case 2: edge list. Try to find source/target columns, otherwise use first two string-like columns.
    lower_cols = {str(c).lower(): c for c in df.columns}
    source_candidates = ["source", "src", "from", "cause", "parent"]
    target_candidates = ["target", "dst", "to", "effect", "child"]
    src_col = next((lower_cols[c] for c in source_candidates if c in lower_cols), None)
    dst_col = next((lower_cols[c] for c in target_candidates if c in lower_cols), None)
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
        raise ValueError(
            f"Parsed zero ground-truth edges from {gt_path}. Please inspect file format. "
            f"Columns={list(df.columns)}, vars={list(var_names)}"
        )
    return out


def standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd



def covariance_condition_number(X: np.ndarray, eps: float = 1e-12) -> float:
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(Xc.shape[0])
    s = np.linalg.svd(cov, compute_uv=False)
    return float(s.max() / max(float(s.min()), float(eps)))


def reachability_from_adj(adj: np.ndarray) -> np.ndarray:
    """Transitive closure of a directed adjacency matrix."""
    reach = (np.asarray(adj) != 0).copy()
    d = reach.shape[0]
    np.fill_diagonal(reach, False)
    for k in range(d):
        reach |= (reach[:, [k]] & reach[[k], :])
    np.fill_diagonal(reach, False)
    return reach


def make_gt_reach_order_tensors(
    W_true_bool: np.ndarray,
    *,
    mode: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Build oracle order/reachability supervision from the Sachs consensus graph.

    mode='only_reach': supervise comparable pairs using transitive closure.
        O[i,j]=1 if i reaches j, O[j,i]=0 for the reverse comparable pair.
        M marks both directions for comparable pairs.

    mode='direct_edges': supervise only direct true directed edges as positives and
        their reverses as negatives. This is more edge-specific and less closure-like.
    """
    mode = str(mode).strip().lower()
    if mode in {"none", "off", "false", "0"}:
        return None, None, {"enabled": False, "mode": mode}

    W = (np.asarray(W_true_bool) != 0)
    d = W.shape[0]
    if mode == "only_reach":
        reach = reachability_from_adj(W)
        O = reach.astype(np.float32)
        M = (reach | reach.T).astype(np.float32)
        positive_entries = int(reach.sum())
        supervised_entries = int(M.sum())
    elif mode == "direct_edges":
        O = W.astype(np.float32)
        M = (W | W.T).astype(np.float32)
        positive_entries = int(W.sum())
        supervised_entries = int(M.sum())
    else:
        raise ValueError(f"Unknown --gt-order-mode {mode!r}. Use none, only_reach, or direct_edges.")

    np.fill_diagonal(O, 0.0)
    np.fill_diagonal(M, 0.0)
    stats = {
        "enabled": True,
        "source": "sachs_ground_truth",
        "mode": mode,
        "positive_entries": positive_entries,
        "supervised_entries": supervised_entries,
        "true_direct_edges": int(W.sum()),
        "true_reach_edges": int(reachability_from_adj(W).sum()),
        "note": "Oracle supervision from consensus graph; use only as a diagnostic/ablation, not a fair real-data result.",
    }
    return torch.as_tensor(O, dtype=dtype, device=device), torch.as_tensor(M, dtype=dtype, device=device), stats


def weight_summary(A: np.ndarray) -> Dict[str, Any]:
    A = np.asarray(A, dtype=np.float64).copy()
    np.fill_diagonal(A, 0.0)
    vals = np.abs(A[np.eye(A.shape[0], dtype=bool) == False])
    if vals.size == 0:
        return {}
    return {
        "abs_max": float(np.max(vals)),
        "abs_p99": float(np.percentile(vals, 99)),
        "abs_p95": float(np.percentile(vals, 95)),
        "abs_p90": float(np.percentile(vals, 90)),
        "abs_p75": float(np.percentile(vals, 75)),
        "num_abs_gt_0.05": int(np.sum(vals > 0.05)),
        "num_abs_gt_0.1": int(np.sum(vals > 0.1)),
        "num_abs_gt_0.2": int(np.sum(vals > 0.2)),
        "num_abs_gt_0.3": int(np.sum(vals > 0.3)),
        "num_abs_gt_0.4": int(np.sum(vals > 0.4)),
        "num_abs_gt_0.6": int(np.sum(vals > 0.6)),
    }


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
    thresh = torch.topk(vals, k=k, largest=True).values[-1]
    out = A.clone()
    out[out.abs() < thresh] = 0.0
    out.fill_diagonal_(0.0)
    # In rare ties, trim deterministically.
    nz = torch.nonzero(out.abs().flatten() > 0, as_tuple=False).flatten()
    if int(nz.numel()) > k:
        scores = out.abs().flatten()[nz]
        keep_local = torch.topk(scores, k=k, largest=True).indices
        keep = nz[keep_local]
        trimmed = torch.zeros_like(out).flatten()
        trimmed[keep] = out.flatten()[keep]
        out = trimmed.reshape_as(out)
    return out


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

    # Directed edgewise SHD counts each directed mismatch.
    dir_shd = int(np.logical_xor(G_true, G_hat).sum())

    # Structural pairwise SHD ignores orientation for skeleton presence.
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


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run your linear WG-DAGMA-style solver on Sachs.")
    parser.add_argument("--sachs-root", type=Path, default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/sachs"))
    parser.add_argument("--data-files-dir", type=Path, default=None, help="Optional explicit path to Sachs 'Data Files' directory.")
    parser.add_argument("--algo-dir", type=Path, default=Path(__file__).resolve().parent, help="Directory containing differentiable_order_wg_newv2_debug.py")
    parser.add_argument("--out-dir", type=Path, default=Path("sachs_linear_newv2_output"))
    parser.add_argument("--dataset", type=str, default="all", help="all/concat/pooled or one condition file, e.g. cd3cd28.csv")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional subsample for smoke test; 0 means use all rows.")

    # Compatibility with your synthetic linear runner command line.
    parser.add_argument("--only-mode", type=str, default="no_order")
    parser.add_argument("--order-mode", type=str, default="none")
    parser.add_argument("--dataset-order-mode", type=str, default="none")
    parser.add_argument("--policy", type=str, default="standard", choices=["standard", "cov_03_03"], help="Accepted for CLI compatibility; Sachs cov_cond is recorded.")
    parser.add_argument("--policy-cov-thresh", type=float, default=3.2e8)


    # Core optimizer/config knobs. Defaults are close to your existing runner but lighter for a first real-data run.
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--s", type=str, default="1.0,0.9,0.8,0.7,0.6")
    parser.add_argument("--mu-init", type=float, default=10.0)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument("--mu-cycle-factor", type=float, default=0.1)
    parser.add_argument("--mu-rel", type=float, default=0.0, help="For Sachs no order supervision by default; keep 0 unless adding order cues.")
    parser.add_argument("--mu-rel-factor", type=float, default=0.1)
    parser.add_argument("--use-gt-reach-order", type=int, default=0, help="If 1, use Sachs consensus graph to build oracle reachability/order supervision for Lorder.")
    parser.add_argument("--gt-order-mode", type=str, default="only_reach", choices=["none", "only_reach", "direct_edges"], help="Oracle supervision type derived from Ground_Truth.csv.")
    parser.add_argument("--hard-forbid-direct-from-order", type=int, default=0, help="If 1, forbid direct edges that contradict oracle order mask. For diagnosis only.")
    parser.add_argument("--rel-balance", type=int, default=0, help="If 1, use positive/negative balancing inside relation BCE.")
    parser.add_argument("--rel-every", type=int, default=2)
    parser.add_argument("--warm-iter", type=int, default=20000)
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--lambda1", type=float, default=1e-2)
    parser.add_argument("--lambda-g", type=float, default=0.0)
    parser.add_argument("--lambda-w2", type=float, default=0.0)
    parser.add_argument("--w-threshold", type=float, default=0.1)
    parser.add_argument("--barrier-on", type=str, default="A", choices=["A", "G"])
    parser.add_argument("--cov-scale", action="store_true")
    parser.add_argument("--cov-scale-mode", type=str, default="mean_diag", choices=["mean_diag", "trace"])
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--z-diag", type=float, default=-20.0)
    parser.add_argument("--z-init-offdiag", type=float, default=-5.0)
    parser.add_argument("--w-bound", type=float, default=5.0)
    parser.add_argument("--m-init-scale", type=float, default=0.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-rounds", type=int, default=0)
    parser.add_argument("--smnc-logit-clip", type=float, default=50.0)
    parser.add_argument("--head-dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--smnc-matmul-backend", type=str, default="stable_gemm", choices=["stable_gemm", "exact", "legacy_clamp"])
    parser.add_argument("--cycle-head", type=str, default="smnc_all", choices=["smnc_all", "smnc_final", "unnorm", "unnorm_final", "unnorm_all"])
    parser.add_argument("--cycle-scales", type=str, default="all")
    parser.add_argument("--beta1", type=float, default=0.99)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--s-increase", type=float, default=0.1)
    parser.add_argument("--lr-shrink", type=float, default=0.5)
    parser.add_argument("--max-retry", type=int, default=30)
    parser.add_argument("--inv-neg-tol", type=float, default=0.0)
    parser.add_argument("--lr-min", type=float, default=1e-16)
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()

    algo_dir = args.algo_dir.expanduser().resolve()
    if str(algo_dir) not in sys.path:
        sys.path.insert(0, str(algo_dir))
    from differentiable_order_wg_newv2_debug import DagmaTorchLinearWGNewV2, DagmaWGNewV2Config

    set_all_seeds(int(args.seed))
    device = choose_device(args.device)

    data_dir, data_files, gt_path = find_data_files(args.sachs_root, args.data_files_dir)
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

    X = torch.as_tensor(X_np, dtype=torch.float64, device=device)
    s_list = [float(x.strip()) for x in str(args.s).split(",") if x.strip()]

    cfg = DagmaWGNewV2Config(
        T=int(args.T),
        mu_init=float(args.mu_init),
        mu_factor=float(args.mu_factor),
        s=s_list,
        barrier_on=str(args.barrier_on),
        cov_scale=bool(args.cov_scale),
        cov_scale_mode=str(args.cov_scale_mode),
        warm_iter=int(args.warm_iter),
        max_iter=int(args.max_iter),
        lr=float(args.lr),
        checkpoint=int(args.checkpoint),
        tol=float(args.tol),
        lambda1=float(args.lambda1),
        w_threshold=float(args.w_threshold),
        lambda_g=float(args.lambda_g),
        lambda_w2=float(args.lambda_w2),
        beta_1=float(args.beta1),
        beta_2=float(args.beta2),
        adam_eps=float(args.adam_eps),
        s_increase=float(args.s_increase),
        lr_shrink=float(args.lr_shrink),
        max_retry=int(args.max_retry),
        inv_neg_tol=float(args.inv_neg_tol),
        lr_min=float(args.lr_min),
        tau_g=float(args.tau_g),
        z_diag=float(args.z_diag),
        z_init_offdiag=float(args.z_init_offdiag),
        w_bound=float(args.w_bound),
        m_init_scale=float(args.m_init_scale),
        hard_forbid_direct_from_order=bool(args.hard_forbid_direct_from_order),
        smnc_tau=float(args.smnc_tau),
        smnc_scale_tau=float(args.smnc_scale_tau),
        smnc_gamma=float(args.smnc_gamma),
        smnc_rounds=int(args.smnc_rounds),
        smnc_logit_clip=float(args.smnc_logit_clip),
        head_dtype=str(args.head_dtype),
        smnc_matmul_backend=str(args.smnc_matmul_backend),
        cycle_head=str(args.cycle_head),
        cycle_scales=str(args.cycle_scales),
        debug_head_stats=False,
        mu_rel=float(args.mu_rel),
        mu_rel_factor=float(args.mu_rel_factor),
        rel_every=int(args.rel_every),
        rel_balance=bool(args.rel_balance),
        rel_loss_mode="bce_logits",
        mu_cycle=float(args.mu_cycle),
        mu_cycle_factor=float(args.mu_cycle_factor),
        cycle_every=2,
        cycle_loss_mode="bce_logits",
        log_rel_in_checkpoint=True,
        verbose=bool(args.verbose),
    )

    out_dir = args.out_dir.expanduser().resolve() / f"dataset={args.dataset}_seed={int(args.seed)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if int(args.use_gt_reach_order) != 0:
        order_O, order_M, order_stats = make_gt_reach_order_tensors(
            W_true_bool, mode=str(args.gt_order_mode), device=device, dtype=torch.float32
        )
        if float(cfg.mu_rel) == 0.0:
            print("[WARN] --use-gt-reach-order=1 but --mu-rel=0, so Lorder has zero weight.")
    else:
        order_O, order_M, order_stats = None, None, {"enabled": False, "mode": "none"}

    print("=" * 80)
    print("[SACHS LINEAR RUN]")
    print(f"data_dir     : {data_dir}")
    print(f"ground_truth : {gt_path}")
    print(f"files        : {chosen_files}")
    print(f"X shape      : {tuple(X.shape)}")
    print(f"variables    : {var_names}")
    print(f"true edges   : {int(W_true_bool.sum())}")
    print(f"true reach   : {int(reachability_from_adj(W_true_bool).sum())}")
    print(f"cov_cond     : {cov_cond:.6g}")
    print(f"order_stats  : {json.dumps(order_stats, ensure_ascii=False)}")
    print(f"device       : {device}")
    print(f"out_dir      : {out_dir}")
    print(f"cfg          : {json.dumps(asdict(cfg), ensure_ascii=False)}")
    print("=" * 80)

    model = DagmaTorchLinearWGNewV2(d=d, work_device=device, dtype=torch.float64, verbose=bool(args.verbose))
    A_est = model.fit(X, cfg, return_device=torch.device("cpu"), order_O=order_O, order_M=order_M, extra_relations=None)

    A_abs = A_est.detach().abs().cpu().numpy()
    G_hat_raw = A_abs > 0.0
    np.fill_diagonal(G_hat_raw, False)
    raw_metrics = eval_metrics(W_true_bool, G_hat_raw)

    k_true = int(W_true_bool.sum())
    A_topk = hard_adj_topk_global(A_est.cpu(), k=k_true)
    A_topk_abs = A_topk.detach().abs().cpu().numpy()
    G_hat_topk = A_topk_abs > 0.0
    np.fill_diagonal(G_hat_topk, False)
    topk_metrics = eval_metrics(W_true_bool, G_hat_topk)

    payload = {
        "data_info": data_info,
        "var_names": list(var_names),
        "ground_truth_path": str(gt_path),
        "device": str(device),
        "seed": int(args.seed),
        "cov_cond": float(cov_cond),
        "policy": str(args.policy),
        "policy_info": {
            "name": str(args.policy),
            "cov_cond": float(cov_cond),
            "cov_thresh": float(args.policy_cov_thresh),
            "bucket": "policy_cov_03_03_cov_high" if (str(args.policy) == "cov_03_03" and float(cov_cond) >= float(args.policy_cov_thresh)) else "policy_cov_03_03_cov_low" if str(args.policy) == "cov_03_03" else "standard",
        },
        "cli_compat": {
            "only_mode": str(args.only_mode),
            "order_mode": str(args.order_mode),
            "dataset_order_mode": str(args.dataset_order_mode),
        },
        "order_supervision": order_stats,
        "cfg": asdict(cfg),
        "weight_summary": weight_summary(A_abs),
        "raw": raw_metrics,
        "topk": topk_metrics,
    }
    save_json(out_dir / "metrics.json", payload)
    torch.save(
        {
            **payload,
            "X_shape": tuple(X.shape),
            "W_true": torch.as_tensor(W_true_bool.astype(np.float64)),
            "A_est": A_est.detach().cpu(),
            "A_raw_est": model.A_raw_est.detach().cpu() if model.A_raw_est is not None else A_est.detach().cpu(),
            "A_topk": A_topk.detach().cpu(),
            "order_O": order_O.detach().cpu() if order_O is not None else None,
            "order_M": order_M.detach().cpu() if order_M is not None else None,
            "Wf_est": model.Wf_est.detach().cpu() if model.Wf_est is not None else None,
            "G_est": model.G_est.detach().cpu() if model.G_est is not None else None,
            "M_est": model.M_est.detach().cpu() if model.M_est is not None else None,
            "Z_est": model.Z_est.detach().cpu() if model.Z_est is not None else None,
            "S_all_est": model.S_all_est.detach().cpu() if model.S_all_est is not None else None,
            "R_all_est": model.R_all_est.detach().cpu() if model.R_all_est is not None else None,
        },
        out_dir / "result.pt",
    )

    print("\n[RESULT RAW]")
    print(json.dumps(raw_metrics, indent=2))
    print("\n[RESULT TOPK_TRUE_EDGES]")
    print(json.dumps(topk_metrics, indent=2))
    print(f"\nSaved: {out_dir / 'metrics.json'}")
    print(f"Saved: {out_dir / 'result.pt'}")


if __name__ == "__main__":
    main()
