#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from runtime_benchmark_common import (
    default_summary_fields,
    eval_dag_metrics_whole,
    flatten_metrics,
    git_commit,
    hard_adj_topk_global,
    hardware_info,
    is_dag_numpy,
    load_json,
    parse_int_list,
    save_json,
    stable_config_hash,
    summarize_rows,
    sync_device,
    to_jsonable,
    utc_now_iso,
    warm_up_torch,
    write_csv,
)

# Match the original runner's numerical settings.
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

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


def _parse_int(pattern: re.Pattern[str], text: str, default: Optional[int] = None) -> Optional[int]:
    match = pattern.search(text)
    return int(match.group(1)) if match else default


def infer_er(d: int, s0: int) -> int:
    return int(round(float(s0) / float(d)))


def find_datasets(data_dir: Path) -> List[Tuple[int, int, int, int, Path]]:
    items: List[Tuple[int, int, int, int, Path]] = []
    for path in sorted(data_dir.glob("*.pt")):
        name = path.name
        d = _parse_int(_RE_D, name)
        s0 = _parse_int(_RE_S0, name)
        mid = _parse_int(_RE_M, name)
        er_raw = _parse_int(_RE_ER, name)
        if d is None or s0 is None or mid is None:
            continue
        er = infer_er(d, s0) if er_raw is None else int(er_raw)
        items.append((int(d), int(s0), int(er), int(mid), path))
    return sorted(items, key=lambda x: (x[0], x[1], x[2], x[3]))


def safe_torch_load(path: Path, map_location: Any) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def compute_cov_cond(X: torch.Tensor, eps: float = 1e-12) -> float:
    Xc = X - X.mean(0, keepdim=True)
    cov = (Xc.T @ Xc) / float(Xc.shape[0])
    singular_values = torch.linalg.svdvals(cov)
    return float(singular_values.max().item() / singular_values.min().clamp_min(eps).item())


def resolve_warm_iter(args: argparse.Namespace, d: int, er: int) -> int:
    if args.warm_iter is not None:
        return int(args.warm_iter)
    if d >= int(args.warm_iter_d_thresh) and er >= int(args.warm_iter_er_thresh):
        return int(args.warm_iter_large)
    return int(args.warm_iter_small)


def resolve_policy_pair(args: argparse.Namespace, cov_cond: float) -> Tuple[float, float, str]:
    if args.policy != "cov_03_03":
        return float(args.mu_init), float(args.mu_cycle), "policy_disabled"
    if cov_cond >= float(args.policy_cov_thresh):
        return 0.3, 0.3, "policy_cov_03_03_cov_high"
    return float(args.mu_init), float(args.mu_cycle), "policy_cov_03_03_cov_low"


def load_smnc_classes(code_dir: Path):
    code_dir = code_dir.resolve()
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from differentiable_order_wg_newv2_debug import DagmaTorchLinearWGNewV2, DagmaWGNewV2Config  # type: ignore
    return DagmaTorchLinearWGNewV2, DagmaWGNewV2Config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce and time the confirmed bounded-WG + SMNC linear configuration.")
    parser.add_argument("--code-dir", type=Path, required=True, help="Directory containing differentiable_order_wg_newv2_debug.py.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--only-d", type=int, default=50)
    parser.add_argument("--ers", type=str, default="2,4,5,6,7,8")
    parser.add_argument("--only-m", type=str, default="1,2,3,4,5")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--num-threads", type=int, default=1)

    # Confirmed command-line choices.
    parser.add_argument("--policy", type=str, default="cov_03_03", choices=["cov_03_03", "none"])
    parser.add_argument("--policy-cov-thresh", type=float, default=3.2e8)
    parser.add_argument("--mu-init", type=float, default=10.0)
    parser.add_argument("--mu-cycle", type=float, default=0.1)
    parser.add_argument("--mu-cycle-factor", type=float, default=0.1)
    parser.add_argument("--smnc-matmul-backend", type=str, default="stable_gemm")
    parser.add_argument("--cycle-head", type=str, default="smnc_final")

    # Defaults inherited from the confirmed original runner.
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=str, default="1.0,0.9,0.8,0.7,0.6")
    parser.add_argument("--barrier-on", type=str, default="A")
    parser.add_argument("--warm-iter", type=int, default=None)
    parser.add_argument("--warm-iter-d-thresh", type=int, default=40)
    parser.add_argument("--warm-iter-er-thresh", type=int, default=5)
    parser.add_argument("--warm-iter-large", type=int, default=20000)
    parser.add_argument("--warm-iter-small", type=int, default=10000)
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--lambda1", type=float, default=1e-2)
    parser.add_argument("--w-threshold", type=float, default=0.1)
    parser.add_argument("--lambda-g", type=float, default=0.0)
    parser.add_argument("--lambda-w2", type=float, default=0.0)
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
    parser.add_argument("--z-init-offdiag", type=float, default=-5.0)
    parser.add_argument("--w-bound", type=float, default=5.0)
    parser.add_argument("--m-init-scale", type=float, default=0.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-rounds", type=int, default=0)
    parser.add_argument("--smnc-logit-clip", type=float, default=50.0)
    parser.add_argument("--head-dtype", type=str, default="float32")
    parser.add_argument("--cycle-scales", type=str, default="all")
    parser.add_argument("--cycle-every", type=int, default=2)
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, int(args.num_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    code_dir = args.code_dir.resolve()
    data_dir = args.data_dir.resolve()
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
    DagmaTorchLinearWGNewV2, DagmaWGNewV2Config = load_smnc_classes(code_dir)
    requested_ers = set(parse_int_list(args.ers) or [])
    requested_m = set(parse_int_list(args.only_m) or [])

    common_config: Dict[str, Any] = {
        "method": "bounded_wg_smnc",
        "order_mode": "none",
        "dataset_order_mode": "none",
        "policy": args.policy,
        "policy_cov_thresh": float(args.policy_cov_thresh),
        "base_mu_init": float(args.mu_init),
        "base_mu_cycle": float(args.mu_cycle),
        "mu_cycle_factor": float(args.mu_cycle_factor),
        "smnc_matmul_backend": args.smnc_matmul_backend,
        "cycle_head": args.cycle_head,
        "device": str(device),
        "solver_dtype": "float64",
        "head_dtype": args.head_dtype,
    }
    metadata = {
        "method": "bounded_wg_smnc",
        "created_utc": utc_now_iso(),
        "command": " ".join(sys.argv),
        "code_dir": str(code_dir),
        "code_git_commit": git_commit(code_dir),
        "data_dir": str(data_dir),
        "out_dir": str(out_root),
        "filters": {"only_d": args.only_d, "ers": sorted(requested_ers), "m": sorted(requested_m)},
        "confirmed_command_level_config": common_config,
        "hardware": hardware_info(device),
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
    }
    save_json(out_root / "run_metadata.json", metadata)

    items = find_datasets(data_dir)
    selected = [
        item
        for item in items
        if (args.only_d is None or item[0] == int(args.only_d))
        and (not requested_ers or item[2] in requested_ers)
        and (not requested_m or item[3] in requested_m)
    ]
    if not selected:
        raise RuntimeError("No datasets matched the requested d/ER/m filters.")

    available_pairs = {(d, er) for d, _, er, _, _ in selected}
    missing_ers = sorted(er for er in requested_ers if (int(args.only_d), er) not in available_pairs) if args.only_d is not None else []
    save_json(out_root / "selection.json", {
        "num_selected": len(selected),
        "selected_files": [str(item[4]) for item in selected],
        "missing_requested_ers": missing_ers,
    })

    warm_up_torch(device, dtype=torch.float64)
    rows: List[Dict[str, Any]] = []
    for d, s0, er, mid, dataset_path in selected:
        run_dir = out_root / "runs" / f"d{d:03d}_s{s0:04d}_er{er}" / f"m{mid:03d}"
        metrics_path = run_dir / "metrics.json"
        result_path = run_dir / "result.pt"
        if args.skip_existing and metrics_path.exists() and result_path.exists():
            payload = load_json(metrics_path)
            rows.append(dict(payload["csv_row"]))
            print(f"[SKIP] d={d} er={er} m={mid}: existing result")
            continue

        total_t0 = time.perf_counter()
        dataset = safe_torch_load(dataset_path, map_location=device)
        W_true = dataset["W_true"].to(device=device, dtype=torch.float64)
        X = dataset["X"].to(device=device, dtype=torch.float64)
        true_struct = W_true.detach().cpu().numpy() != 0
        np.fill_diagonal(true_struct, False)
        true_edges = int(true_struct.sum())
        cov_cond = compute_cov_cond(X)
        mu_init_eff, mu_cycle_eff, policy_bucket = resolve_policy_pair(args, cov_cond)
        warm_iter = resolve_warm_iter(args, d, er)

        cfg = DagmaWGNewV2Config(
            T=int(args.T),
            mu_init=float(mu_init_eff),
            mu_factor=float(args.mu_factor),
            s=tuple(float(x.strip()) for x in str(args.s).split(",") if x.strip()),
            barrier_on=str(args.barrier_on).upper(),
            cov_scale=False,
            cov_scale_mode="mean_diag",
            warm_iter=int(warm_iter),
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
            hard_forbid_direct_from_order=False,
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
            debug_head_stats_every=1000,
            mu_rel=0.0,
            mu_rel_factor=0.1,
            rel_every=2,
            rel_balance=False,
            rel_loss_mode="bce_logits",
            mu_cycle=float(mu_cycle_eff),
            mu_cycle_factor=float(args.mu_cycle_factor),
            cycle_every=int(args.cycle_every),
            cycle_loss_mode="bce_logits",
            log_rel_in_checkpoint=False,
            verbose=bool(args.verbose),
        )
        cfg_dict = to_jsonable(asdict(cfg))
        cfg_dict.update({
            "policy": args.policy,
            "policy_cov_thresh": float(args.policy_cov_thresh),
            "policy_bucket": policy_bucket,
            "order_mode": "none",
            "dataset_order_mode": "none",
            "nominal_max_steps": int((int(args.T) - 1) * int(warm_iter) + int(args.max_iter)),
        })
        # Hash only the effective algorithm configuration.  The observed
        # covariance condition number is run-specific metadata, not a hyperparameter.
        config_hash = stable_config_hash(cfg_dict)
        cfg_dict["cov_cond"] = cov_cond
        seed = int(args.base_seed + 1000 * mid + 10 * d + s0)
        set_all_seeds(seed)
        model = DagmaTorchLinearWGNewV2(d=int(d), work_device=device, dtype=torch.float64, verbose=bool(cfg.verbose))

        sync_device(device)
        fit_t0 = time.perf_counter()
        A_est = model.fit(
            X,
            cfg,
            return_device=torch.device("cpu"),
            order_O=None,
            order_M=None,
            extra_relations=None,
        )
        sync_device(device)
        runtime_fit_sec = time.perf_counter() - fit_t0

        eval_t0 = time.perf_counter()
        A_est = A_est.detach().cpu()
        raw_abs = A_est.abs().numpy()
        raw_graph = raw_abs > 0.0
        np.fill_diagonal(raw_graph, False)
        raw_metrics = eval_dag_metrics_whole(true_struct, raw_graph)
        A_topk = hard_adj_topk_global(A_est.contiguous(), k=true_edges)
        topk_graph = A_topk.abs().numpy() > 0.0
        np.fill_diagonal(topk_graph, False)
        topk_metrics = eval_dag_metrics_whole(true_struct, topk_graph)
        runtime_eval_sec = time.perf_counter() - eval_t0
        runtime_total_sec = time.perf_counter() - total_t0

        row: Dict[str, Any] = {
            "method": "bounded_wg_smnc",
            "d": d,
            "s0": s0,
            "er": er,
            "m": mid,
            "seed": seed,
            "dataset_path": str(dataset_path),
            "device": str(device),
            "dtype": "float64",
            "head_dtype": args.head_dtype,
            "config_hash": config_hash,
            "policy_bucket": policy_bucket,
            "cov_cond": cov_cond,
            "runtime_fit_sec": runtime_fit_sec,
            "runtime_eval_sec": runtime_eval_sec,
            "runtime_total_sec": runtime_total_sec,
            "nominal_max_steps": cfg_dict["nominal_max_steps"],
            "warm_iter": warm_iter,
            "max_iter": int(args.max_iter),
            "resolved_mu_init": mu_init_eff,
            "resolved_mu_cycle": mu_cycle_eff,
            "true_edges": true_edges,
            "estimated_edges_raw": int(raw_graph.sum()),
            "estimated_edges_topk": int(topk_graph.sum()),
            "is_dag_raw": int(is_dag_numpy(raw_graph)),
            "is_dag_topk": int(is_dag_numpy(topk_graph)),
            "status": "ok",
            **flatten_metrics("raw", raw_metrics),
            **flatten_metrics("topk", topk_metrics),
        }
        payload = {
            "method": "bounded_wg_smnc",
            "d": d,
            "s0": s0,
            "er": er,
            "m": mid,
            "seed": seed,
            "dataset_path": str(dataset_path),
            "runtime_fit_sec": runtime_fit_sec,
            "runtime_eval_sec": runtime_eval_sec,
            "runtime_total_sec": runtime_total_sec,
            "config": cfg_dict,
            "config_hash": config_hash,
            "raw": raw_metrics,
            "topk": topk_metrics,
            "is_dag_raw": bool(row["is_dag_raw"]),
            "is_dag_topk": bool(row["is_dag_topk"]),
            "csv_row": row,
        }
        save_json(metrics_path, payload)
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                **to_jsonable(payload),
                "A_est": A_est,
                "A_raw_est": getattr(model, "A_raw_est", None).detach().cpu() if isinstance(getattr(model, "A_raw_est", None), torch.Tensor) else None,
                "A_topk": A_topk.detach().cpu(),
                "W_true": W_true.detach().cpu(),
                "Wf_est": getattr(model, "Wf_est", None).detach().cpu() if isinstance(getattr(model, "Wf_est", None), torch.Tensor) else None,
                "G_est": getattr(model, "G_est", None).detach().cpu() if isinstance(getattr(model, "G_est", None), torch.Tensor) else None,
                "M_est": getattr(model, "M_est", None).detach().cpu() if isinstance(getattr(model, "M_est", None), torch.Tensor) else None,
                "Z_est": getattr(model, "Z_est", None).detach().cpu() if isinstance(getattr(model, "Z_est", None), torch.Tensor) else None,
            },
            result_path,
        )
        rows.append(row)
        print(
            f"[DONE] SMNC d={d} er={er} m={mid} time={runtime_fit_sec:.3f}s "
            f"warm={warm_iter} mu={mu_init_eff:g}/{mu_cycle_eff:g} "
            f"raw_dSHD={raw_metrics['shd_directed_edgewise']:.0f} raw_F1dir={raw_metrics['f1_dir']:.4f}"
        )

    write_csv(out_root / "per_run.csv", rows)
    summary = summarize_rows(
        rows,
        group_keys=("method", "d", "s0", "er", "device", "dtype", "config_hash"),
        numeric_fields=default_summary_fields() + ["nominal_max_steps", "warm_iter", "resolved_mu_init", "resolved_mu_cycle", "cov_cond"],
    )
    write_csv(out_root / "summary.csv", summary)
    save_json(out_root / "summary.json", {"rows": summary})
    print(f"Saved {len(rows)} runs to {out_root}")


if __name__ == "__main__":
    main()
