from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _load_algo_module() -> tuple[type, type]:
    here = Path(__file__).resolve().parent
    algo_path = here / "differentiable_order_wg_3.1.py"
    if not algo_path.exists():
        raise FileNotFoundError(f"Algorithm file not found: {algo_path}")

    spec = importlib.util.spec_from_file_location("differentiable_order_wg_3_1", algo_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create a module spec for: {algo_path}")

    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.DagmaLinearWG31, module.DagmaWG31Config


DagmaLinearWG31, DagmaWG31Config = _load_algo_module()


# -----------------------------------------------------------------------------
# Utils / metrics imports
# -----------------------------------------------------------------------------
try:
    from utils import hard_adj_topk_global, eval_dag_metrics_whole  # type: ignore
except Exception:
    try:
        from dag_utils import hard_adj_topk_global, eval_dag_metrics_whole  # type: ignore
    except Exception:
        def hard_adj_topk_global(A: torch.Tensor, k: int) -> torch.Tensor:
            if k <= 0:
                return torch.zeros_like(A)

            A = A.clone()
            d = A.shape[0]
            mask = ~torch.eye(d, device=A.device, dtype=torch.bool)
            vals = A.abs()[mask]
            nnz = vals.numel()
            if k >= nnz:
                return A

            topk_vals, _ = torch.topk(vals, k=k, largest=True, sorted=False)
            thresh = topk_vals.min()
            keep = (A.abs() >= thresh) & mask

            if int(keep.sum().item()) > k:
                flat_abs = A.abs().masked_fill(~mask, -1.0).flatten()
                _, top_idx = torch.topk(flat_abs, k=k, largest=True, sorted=False)
                keep = torch.zeros_like(flat_abs, dtype=torch.bool)
                keep[top_idx] = True
                keep = keep.view_as(A)

            out = torch.zeros_like(A)
            out[keep] = A[keep]
            return out

        def eval_dag_metrics_whole(true_adj: np.ndarray, pred_adj: np.ndarray) -> Dict[str, float]:
            true_adj = np.asarray(true_adj, dtype=bool).copy()
            pred_adj = np.asarray(pred_adj, dtype=bool).copy()
            np.fill_diagonal(true_adj, False)
            np.fill_diagonal(pred_adj, False)

            tp = int(np.logical_and(true_adj, pred_adj).sum())
            fp = int(np.logical_and(~true_adj, pred_adj).sum())
            fn = int(np.logical_and(true_adj, ~pred_adj).sum())
            reversed_edges = int(np.logical_and(true_adj, pred_adj.T).sum())

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 0.0 if (precision + recall) == 0.0 else 2.0 * precision * recall / (precision + recall)

            return {
                "shd_structural": float(fp + fn),
                "f1": float(f1),
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "pred_size_und": float(pred_adj.sum()),
                "reversed": float(reversed_edges),
            }


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: Optional[str]) -> torch.device:
    if device_arg is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def infer_topk_from_true(W_true: torch.Tensor) -> int:
    W_true = W_true.detach().cpu()
    mask = ~torch.eye(W_true.shape[0], dtype=torch.bool)
    return int((W_true[mask] != 0).sum().item())


def dataset_tag_from_path(path: Path) -> str:
    return path.stem


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def parse_num_list(s: str, *, as_int: bool = False) -> List[float] | List[int]:
    parts = [x.strip() for x in str(s).split(",") if x.strip()]
    if not parts:
        raise ValueError("Empty list.")
    if as_int:
        return [int(x) for x in parts]
    return [float(x) for x in parts]


def maybe_scalar_or_schedule(s: str) -> float | Tuple[float, ...]:
    parts = [x.strip() for x in str(s).split(",") if x.strip()]
    if len(parts) == 1:
        return float(parts[0])
    return tuple(float(x) for x in parts)


def format_float(x: float) -> str:
    return f"{float(x):g}".replace("-", "m").replace(".", "p")


def format_trial_name(trial_id: int, barrier_on: str, warm_iter: int, max_iter: int, lr: float, mu_init: float, w_bound: float, z_init: float) -> str:
    return (
        f"trial_{trial_id:04d}"
        f"__barrier_{barrier_on}"
        f"__wi_{warm_iter}"
        f"__mi_{max_iter}"
        f"__lr_{format_float(lr)}"
        f"__mu_{format_float(mu_init)}"
        f"__wb_{format_float(w_bound)}"
        f"__z_{format_float(z_init)}"
    )


def ranking_key(row: Dict[str, Any], sort_by: str) -> Tuple[float, float, float, int]:
    if sort_by == "raw_shd":
        return (
            float(row["raw_shd"]),
            -float(row["raw_f1"]),
            float(row["topk_shd"]),
            int(row["trial_id"]),
        )
    if sort_by == "topk_shd":
        return (
            float(row["topk_shd"]),
            -float(row["topk_f1"]),
            float(row["raw_shd"]),
            int(row["trial_id"]),
        )
    if sort_by == "raw_f1":
        return (
            -float(row["raw_f1"]),
            float(row["raw_shd"]),
            -float(row["topk_f1"]),
            int(row["trial_id"]),
        )
    if sort_by == "topk_f1":
        return (
            -float(row["topk_f1"]),
            float(row["topk_shd"]),
            -float(row["raw_f1"]),
            int(row["trial_id"]),
        )
    raise ValueError(f"Unknown sort_by={sort_by}")


def build_config(
    *,
    barrier_on: str,
    T: int,
    mu_init: float,
    mu_factor: float,
    s: float | Tuple[float, ...],
    cov_scale: bool,
    cov_scale_mode: str,
    warm_iter: int,
    max_iter: int,
    lr: float,
    checkpoint: int,
    tol: float,
    lambda1: float,
    w_threshold: float,
    beta1: float,
    beta2: float,
    adam_eps: float,
    s_increase: float,
    lr_shrink: float,
    max_retry: int,
    inv_neg_tol: float,
    lr_min: float,
    tau_g: float,
    z_diag: float,
    z_init_offdiag: float,
    w_bound: float,
    m_init_scale: float,
    verbose: bool,
) -> Any:
    return DagmaWG31Config(
        T=int(T),
        mu_init=float(mu_init),
        mu_factor=float(mu_factor),
        s=s,
        barrier_on=str(barrier_on),
        cov_scale=bool(cov_scale),
        cov_scale_mode=str(cov_scale_mode),
        warm_iter=int(warm_iter),
        max_iter=int(max_iter),
        lr=float(lr),
        checkpoint=int(checkpoint),
        tol=float(tol),
        lambda1=float(lambda1),
        w_threshold=float(w_threshold),
        beta_1=float(beta1),
        beta_2=float(beta2),
        adam_eps=float(adam_eps),
        s_increase=float(s_increase),
        lr_shrink=float(lr_shrink),
        max_retry=int(max_retry),
        inv_neg_tol=float(inv_neg_tol),
        lr_min=float(lr_min),
        tau_g=float(tau_g),
        z_diag=float(z_diag),
        z_init_offdiag=float(z_init_offdiag),
        w_bound=float(w_bound),
        m_init_scale=float(m_init_scale),
        verbose=bool(verbose),
    )


def evaluate_trial(
    *,
    data_path: Path,
    out_dir: Path,
    device: torch.device,
    seed: int,
    cfg: Any,
    topk: int,
    topk_source: str,
    trial_id: int,
    tag: str,
    W_true: torch.Tensor,
    X: torch.Tensor,
) -> Dict[str, Any]:
    set_all_seeds(seed)
    model = DagmaLinearWG31(d=int(W_true.shape[0]), work_device=device, dtype=torch.float64, verbose=cfg.verbose)
    A_thr = model.fit(X.to(device), cfg, return_device=torch.device("cpu"))
    A_raw = model.A_raw_est.detach().cpu() if model.A_raw_est is not None else A_thr.detach().cpu()

    if topk_source == "thresholded":
        A_for_topk = A_thr
    elif topk_source == "raw":
        A_for_topk = A_raw
    else:
        raise ValueError(f"Unknown topk_source={topk_source}")

    A_topk = hard_adj_topk_global(A_for_topk, k=int(topk))

    G_true = (W_true.detach().cpu().numpy() != 0)
    np.fill_diagonal(G_true, False)

    G_raw = (A_thr.detach().cpu().numpy() != 0)
    np.fill_diagonal(G_raw, False)

    G_topk = (A_topk.detach().cpu().numpy() != 0)
    np.fill_diagonal(G_topk, False)

    m_raw = eval_dag_metrics_whole(G_true, G_raw)
    m_topk = eval_dag_metrics_whole(G_true, G_topk)

    trial_name = format_trial_name(
        trial_id=trial_id,
        barrier_on=str(cfg.barrier_on),
        warm_iter=int(cfg.warm_iter),
        max_iter=int(cfg.max_iter),
        lr=float(cfg.lr),
        mu_init=float(cfg.mu_init),
        w_bound=float(cfg.w_bound),
        z_init=float(cfg.z_init_offdiag),
    )
    trial_dir = out_dir / tag / trial_name
    trial_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "dataset_path": str(data_path),
        "seed": int(seed),
        "topk": int(topk),
        "topk_source": str(topk_source),
        "cfg": asdict(cfg),
        "raw": {k: float(v) for k, v in m_raw.items()},
        "topk_metrics": {k: float(v) for k, v in m_topk.items()},
    }
    save_json(trial_dir / "metrics.json", payload)
    torch.save(
        {
            "dataset_path": str(data_path),
            "seed": int(seed),
            "topk": int(topk),
            "topk_source": str(topk_source),
            "cfg": asdict(cfg),
            "A_est": A_thr.detach().cpu(),
            "A_raw_est": A_raw.detach().cpu(),
            "A_topk": A_topk.detach().cpu(),
            "Wf_est": model.Wf_est.detach().cpu() if model.Wf_est is not None else None,
            "G_est": model.G_est.detach().cpu() if model.G_est is not None else None,
            "M_est": model.M_est.detach().cpu() if model.M_est is not None else None,
            "Z_est": model.Z_est.detach().cpu() if model.Z_est is not None else None,
            "metrics_raw": m_raw,
            "metrics_topk": m_topk,
        },
        trial_dir / "result.pt",
    )

    row = {
        "trial_id": int(trial_id),
        "trial_name": trial_name,
        "barrier_on": str(cfg.barrier_on),
        "warm_iter": int(cfg.warm_iter),
        "max_iter": int(cfg.max_iter),
        "lr": float(cfg.lr),
        "mu_init": float(cfg.mu_init),
        "mu_factor": float(cfg.mu_factor),
        "w_bound": float(cfg.w_bound),
        "z_init_offdiag": float(cfg.z_init_offdiag),
        "tau_g": float(cfg.tau_g),
        "lambda1": float(cfg.lambda1),
        "topk_source": str(topk_source),
        "raw_shd": float(m_raw.get("shd_structural", math.inf)),
        "raw_f1": float(m_raw.get("f1", 0.0)),
        "raw_tp": float(m_raw.get("tp", 0.0)),
        "raw_fp": float(m_raw.get("fp", 0.0)),
        "raw_fn": float(m_raw.get("fn", 0.0)),
        "topk_shd": float(m_topk.get("shd_structural", math.inf)),
        "topk_f1": float(m_topk.get("f1", 0.0)),
        "topk_tp": float(m_topk.get("tp", 0.0)),
        "topk_fp": float(m_topk.get("fp", 0.0)),
        "topk_fn": float(m_topk.get("fn", 0.0)),
        "run_dir": str(trial_dir),
    }
    return row


def write_leaderboard(out_path_json: Path, out_path_csv: Path, rows: Sequence[Dict[str, Any]]) -> None:
    out_path_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path_json, "w", encoding="utf-8") as f:
        json.dump(list(rows), f, ensure_ascii=False, indent=2)

    if not rows:
        return

    keys = list(rows[0].keys())
    with open(out_path_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Grid sweep for the Section-3.1 bounded-WG backbone. This is useful "
            "for isolating whether the observed gap comes from solver settings or "
            "from the model change itself."
        )
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path(
            "/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear/"
            "dag_data_d=20_s0=100_m=1_without_standardization_gauss_linear.pt"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("wg31_sweep_output"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--topk-source", type=str, default="thresholded", choices=["thresholded", "raw"])
    parser.add_argument("--barrier-on", type=str, default="A", choices=["A", "G", "both"])
    parser.add_argument("--sort-by", type=str, default="raw_shd", choices=["raw_shd", "topk_shd", "raw_f1", "topk_f1"])

    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=str, default="1.0,0.9,0.8,0.7,0.6")
    parser.add_argument("--cov-scale", action="store_true")
    parser.add_argument("--cov-scale-mode", type=str, default="mean_diag", choices=["mean_diag", "trace"])
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--lambda1", type=float, default=1e-2)
    parser.add_argument("--w-threshold", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.99)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--s-increase", type=float, default=0.1)
    parser.add_argument("--lr-shrink", type=float, default=0.5)
    parser.add_argument("--max-retry", type=int, default=30)
    parser.add_argument("--inv-neg-tol", type=float, default=0.0)
    parser.add_argument("--lr-min", type=float, default=1e-16)
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--z-diag", type=float, default=-20.0)
    parser.add_argument("--m-init-scale", type=float, default=0.0)

    parser.add_argument("--warm-iter-list", type=str, default="10000")
    parser.add_argument("--max-iter-list", type=str, default="10000")
    parser.add_argument("--lr-list", type=str, default="0.01")
    parser.add_argument("--mu-init-list", type=str, default="10.0")
    parser.add_argument("--w-bound-list", type=str, default="5.0,10.0,20.0")
    parser.add_argument("--z-init-list", type=str, default="-5.0,-4.0,-3.0")

    parser.add_argument("--quiet", dest="verbose", action="store_false")
    parser.set_defaults(verbose=True)

    args = parser.parse_args()

    if not args.data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data_path}")

    device = choose_device(args.device)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = torch.load(args.data_path, map_location="cpu")
    if "X" not in dataset or "W_true" not in dataset:
        raise KeyError("Dataset must contain 'X' and 'W_true'.")
    X = dataset["X"]
    W_true = dataset["W_true"]
    if not isinstance(X, torch.Tensor) or not isinstance(W_true, torch.Tensor):
        raise TypeError("Dataset entries 'X' and 'W_true' must be torch.Tensor objects.")

    d = int(W_true.shape[0])
    if X.shape[1] != d:
        raise ValueError(f"Dimension mismatch: X has {X.shape[1]} columns but W_true is {d}x{d}.")

    topk = int(args.topk) if args.topk is not None else infer_topk_from_true(W_true)
    tag = dataset_tag_from_path(args.data_path)

    barrier_list: Sequence[str]
    if args.barrier_on == "both":
        barrier_list = ("A", "G")
    else:
        barrier_list = (str(args.barrier_on),)

    warm_iter_list = [int(x) for x in parse_num_list(args.warm_iter_list, as_int=True)]
    max_iter_list = [int(x) for x in parse_num_list(args.max_iter_list, as_int=True)]
    lr_list = [float(x) for x in parse_num_list(args.lr_list)]
    mu_init_list = [float(x) for x in parse_num_list(args.mu_init_list)]
    w_bound_list = [float(x) for x in parse_num_list(args.w_bound_list)]
    z_init_list = [float(x) for x in parse_num_list(args.z_init_list)]
    s_sched = maybe_scalar_or_schedule(args.s)

    grid = list(itertools.product(barrier_list, warm_iter_list, max_iter_list, lr_list, mu_init_list, w_bound_list, z_init_list))
    print(f"[info] data_path={args.data_path}")
    print(f"[info] out_dir={out_dir}")
    print(f"[info] device={device}")
    print(f"[info] topk={topk} topk_source={args.topk_source}")
    print(f"[info] num_trials={len(grid)}")

    rows: List[Dict[str, Any]] = []
    for trial_id, (barrier_on, warm_iter, max_iter, lr, mu_init, w_bound, z_init) in enumerate(grid, start=1):
        print(
            f"\n[trial {trial_id}/{len(grid)}] barrier={barrier_on} warm_iter={warm_iter} max_iter={max_iter} "
            f"lr={lr:g} mu_init={mu_init:g} w_bound={w_bound:g} z_init={z_init:g}"
        )

        cfg = build_config(
            barrier_on=str(barrier_on),
            T=int(args.T),
            mu_init=float(mu_init),
            mu_factor=float(args.mu_factor),
            s=s_sched,
            cov_scale=bool(args.cov_scale),
            cov_scale_mode=str(args.cov_scale_mode),
            warm_iter=int(warm_iter),
            max_iter=int(max_iter),
            lr=float(lr),
            checkpoint=int(args.checkpoint),
            tol=float(args.tol),
            lambda1=float(args.lambda1),
            w_threshold=float(args.w_threshold),
            beta1=float(args.beta1),
            beta2=float(args.beta2),
            adam_eps=float(args.adam_eps),
            s_increase=float(args.s_increase),
            lr_shrink=float(args.lr_shrink),
            max_retry=int(args.max_retry),
            inv_neg_tol=float(args.inv_neg_tol),
            lr_min=float(args.lr_min),
            tau_g=float(args.tau_g),
            z_diag=float(args.z_diag),
            z_init_offdiag=float(z_init),
            w_bound=float(w_bound),
            m_init_scale=float(args.m_init_scale),
            verbose=bool(args.verbose),
        )

        row = evaluate_trial(
            data_path=args.data_path,
            out_dir=out_dir,
            device=device,
            seed=int(args.seed),
            cfg=cfg,
            topk=int(topk),
            topk_source=str(args.topk_source),
            trial_id=int(trial_id),
            tag=tag,
            W_true=W_true,
            X=X,
        )
        rows.append(row)
        print(
            f"  RAW : shd={row['raw_shd']:.4g} f1={row['raw_f1']:.4g} "
            f"tp={row['raw_tp']:.4g} fp={row['raw_fp']:.4g} fn={row['raw_fn']:.4g}"
        )
        print(
            f"  TOPK: shd={row['topk_shd']:.4g} f1={row['topk_f1']:.4g} "
            f"tp={row['topk_tp']:.4g} fp={row['topk_fp']:.4g} fn={row['topk_fn']:.4g}"
        )

    rows_sorted = sorted(rows, key=lambda r: ranking_key(r, args.sort_by))
    leaderboard_dir = out_dir / tag
    write_leaderboard(
        leaderboard_dir / f"leaderboard_sorted_by_{args.sort_by}.json",
        leaderboard_dir / f"leaderboard_sorted_by_{args.sort_by}.csv",
        rows_sorted,
    )

    print("\n[leaderboard]")
    for i, row in enumerate(rows_sorted[: min(10, len(rows_sorted))], start=1):
        print(
            f"  #{i}: {row['trial_name']} | raw_shd={row['raw_shd']:.4g} raw_f1={row['raw_f1']:.4g} "
            f"| topk_shd={row['topk_shd']:.4g} topk_f1={row['topk_f1']:.4g}"
        )


if __name__ == "__main__":
    main()
