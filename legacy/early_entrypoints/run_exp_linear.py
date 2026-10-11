import argparse
import re
from pathlib import Path
import sys
import torch
import numpy as np
from dataclasses import asdict
from contextlib import contextmanager
from typing import Optional, Dict, List, Tuple

import differentiable_linear
from differentiable_linear import DagmaWGConfig, DagmaTorchLinearWGFaithfulFast
import utils
from utils import hard_adj_topk_global, eval_dag_metrics_whole


# =============================================================================
# Paths: based on the script's own directory, to avoid relative paths breaking under Slurm / a different cwd
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent           # .../uncertainty_proj/differentiable_framework
PROJECT_DIR = SCRIPT_DIR.parent                        # .../uncertainty_proj

# Default exp_linear data path:
# prefer the scratch absolute path you gave; if it doesn't exist, fall back to the project-relative path
SCRATCH_DATA_DIR = Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/exp_linear")
REL_DATA_DIR = PROJECT_DIR / "Reachability_Continuous" / "data_experiment" / "exp_linear"
DATA_DIR = (SCRATCH_DATA_DIR if SCRATCH_DATA_DIR.exists() else REL_DATA_DIR).resolve()

# Default output path: .../uncertainty_proj/differentiable_framework/exp_linear_output
OUT_DIR = (SCRIPT_DIR / "exp_linear_output").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Config: kept consistent with your gaussian linear (edit directly here if a tweak is needed)
# =============================================================================
cfg_noorder = DagmaWGConfig(
    T=5,
    mu_init=1.0,
    mu_factor=0.1,
    s=(1.0, 0.9, 0.8, 0.7, 0.6),

    cov_scale=False,
    cov_scale_mode="mean_diag",

    use_gate=True,
    tau_g=1.0,
    z_diag=-20.0,

    lambda1=0.001,
    w_threshold=0.1,

    mu_cycle=10.0,
    mu_cycle_factor=0.5,
    cycle_every=2,
    order_dtype="float32",
    tc_backend="auto",
    tc_auto_threshold=64,

    warm_iter=10000,
    max_iter=10000,
    lr=1e-2,
    verbose=True,
)

cfg_order = DagmaWGConfig(
    T=5,
    mu_init=1.0,
    mu_factor=0.1,
    s=(1.0, 0.9, 0.8, 0.7, 0.6),

    cov_scale=False,
    cov_scale_mode="mean_diag",

    use_gate=True,
    tau_g=1.0,
    z_diag=-20.0,

    lambda1=0.0005,
    w_threshold=0.1,

    mu_order=10.0,
    mu_order_factor=0.2,
    order_every=2,
    order_edge_source="G",
    order_or_tau=0.1,

    mu_cycle=10.0,
    mu_cycle_factor=0.5,
    cycle_every=2,

    order_dtype="float32",
    tc_backend="auto",
    tc_auto_threshold=64,

    checkpoint=2000,
    log_order_in_checkpoint=True,

    warm_iter=5000,
    max_iter=10000,
    lr=1e-2,
    verbose=True,

    order_cache=True,
    order_cache_drop_raw=True,
)


# =============================================================================
# Dataset file name pattern (exp_linear)
# =============================================================================
PAT_STRICT = re.compile(
    r"dag_data_d=(\d+)_s0=(\d+)_m=(\d+)_without_standardization_exp_linear\.pt$"
)
PAT_LOOSE = re.compile(
    r"dag_data_d=(\d+)_s0=(\d+)_m=(\d+).*exp_linear.*\.pt$"
)


# =============================================================================
# Tee logging
# =============================================================================
class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


@contextmanager
def tee_to(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w", buffering=1)  # line-buffered
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = Tee(old_out, logf)
    sys.stderr = Tee(old_err, logf)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        logf.close()


def set_all_seeds(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def allowed_ers_for_d(d: int):
    if d == 10:
        return {2, 4}
    if d == 15:
        return {2, 4, 5, 6, 7}
    return {2, 4, 5, 6, 7, 8}


def infer_er(d: int, s0: int) -> int:
    # infer by rounding s0/d
    return int(np.round(float(s0) / float(d)))


def find_datasets(data_dir: Path) -> List[Tuple[int, int, int, int, Path]]:
    """
    Returns list of tuples: (d, s0, er, m, path)
    """
    # prefer the strict glob first (fast)
    strict_files = sorted(data_dir.rglob("dag_data_d=*_s0=*_without_standardization_exp_linear.pt"))

    items: List[Tuple[int, int, int, int, Path]] = []

    if len(strict_files) > 0:
        files = strict_files
    else:
        # fallback: scan the whole directory for .pt and filter out non-exp_linear ones
        files = sorted(data_dir.rglob("*.pt"))

    for p in files:
        name = p.name
        if "exp_linear" not in name:
            continue

        m = PAT_STRICT.search(name) or PAT_LOOSE.search(name)
        if not m:
            continue

        d = int(m.group(1))
        s0 = int(m.group(2))
        mid = int(m.group(3))
        er = infer_er(d, s0)

        if d in {10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100} and er in allowed_ers_for_d(d):
            items.append((d, s0, er, mid, p))

    items.sort(key=lambda x: (x[0], x[1], x[2], x[3]))  # (d, s0, er, m)
    return items


def _stack_metrics(list_of_dicts: List[Dict]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    keys = sorted(list_of_dicts[0].keys())
    per_key = {k: np.array([float(d[k]) for d in list_of_dicts], dtype=float) for k in keys}
    return keys, per_key


def _mean_std(per_key: Dict[str, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float]]:
    mean = {k: float(np.mean(v)) for k, v in per_key.items()}
    std = {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in per_key.items()}
    return mean, std


def _print_one(tag: str, m_raw: Dict, m_topk: Dict):
    print(tag)
    print(
        f"  raw : pair_shd={m_raw['shd_structural']:.0f} f1={m_raw['f1']:.4g} "
        f"dir_shd={m_raw['shd_directed_edgewise']:.0f} f1_dir={m_raw['f1_dir']:.4g} pred_dir={m_raw['pred_size_dir']:.0f}"
    )
    print(
        f"  topk: pair_shd={m_topk['shd_structural']:.0f} f1={m_topk['f1']:.4g} "
        f"dir_shd={m_topk['shd_directed_edgewise']:.0f} f1_dir={m_topk['f1_dir']:.4g} pred_dir={m_topk['pred_size_dir']:.0f}"
    )


def _print_mean_std(title: str, mean: Dict[str, float], std: Dict[str, float]):
    print(f"\n{title}")
    for k in sorted(mean.keys()):
        print(f"  {k:24s} mean={mean[k]:.6g} std={std[k]:.6g}")


def _to_device_if_tensor(x, device: torch.device):
    if torch.is_tensor(x):
        return x.to(device)
    return x


def run_all_experiments_over_m(
    cfg_noorder: DagmaWGConfig,
    cfg_order: DagmaWGConfig,
    base_seed: int = 0,
    device: Optional[torch.device] = None,
    data_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if data_dir is None:
        data_dir = DATA_DIR
    if out_dir is None:
        out_dir = OUT_DIR

    torch.set_default_dtype(torch.float64)

    items = find_datasets(data_dir)
    print(f"Found {len(items)} datasets under: {data_dir}")

    if len(items) == 0:
        print("[WARN] No dataset files found. Check DATA_DIR and filename pattern.")
        return

    # ---- group by (d, s0, er) ----
    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    for d, s0, er, mid, p in items:
        groups.setdefault((d, s0, er), []).append((mid, p))
    for k in groups:
        groups[k].sort(key=lambda x: x[0])

    for mode, cfg in [("noorder", cfg_noorder), ("order", cfg_order)]:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"MODE = {mode}  |  output -> {mode_dir}")
        print("=" * 80)

        for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):

            # --- create a group directory for each (d, s0, er) ---
            # note: s0 is zero-padded to 3 digits, matching the d10_s020_er2_result format you want
            group_dir = mode_dir / f"d{d}_s0{s0:03d}_er{er}_result"
            group_dir.mkdir(parents=True, exist_ok=True)
            group_log = group_dir / "run.log"

            with tee_to(group_log):
                print("\n" + "-" * 80)
                print(f"[GROUP] d={d}  s0={s0}  er={er}  (#datasets m={len(m_list)})")
                print(f"[GROUP_LOG] -> {group_log}")
                print("-" * 80)

                m_metrics_raw: List[Dict] = []
                m_metrics_topk: List[Dict] = []

                for (mid, dataset_path) in m_list:
                    # each m is run only once: seed depends on m, ensuring different and reproducible initialization
                    seed = base_seed + 1000 * mid + 10 * d + s0
                    set_all_seeds(seed)

                    dataset = torch.load(dataset_path, map_location=device)
                    W_true = dataset["W_true"].to(device)
                    X = dataset["X"].to(device)

                    G_true_struct = (W_true.detach().cpu().numpy() != 0)
                    order_O = _to_device_if_tensor(dataset.get("G_obs", None), device)
                    order_M = _to_device_if_tensor(dataset.get("Mask", None), device)

                    model = DagmaTorchLinearWGFaithfulFast(
                        d, work_device=device, dtype=torch.float64, verbose=cfg.verbose
                    )

                    if mode == "order" and (order_O is not None) and (order_M is not None):
                        A_est = model.fit(X, cfg, order_O=order_O, order_M=order_M)
                    else:
                        A_est = model.fit(X, cfg)

                    G_hat = (A_est.detach().cpu().numpy() != 0)
                    m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)

                    A_topk = hard_adj_topk_global(A_est, k=int(s0))
                    G_hat_topk = (A_topk.detach().cpu().numpy() != 0)
                    m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)

                    m_metrics_raw.append(m_raw)
                    m_metrics_topk.append(m_topk)

                    # --- save per-m (single run) metrics ---
                    per_npz = group_dir / f"result_m={mid}_exp_linear_{mode}.npz"
                    np.savez_compressed(
                        per_npz,
                        **{f"raw_{k}": m_raw[k] for k in m_raw.keys()},
                        **{f"topk_{k}": m_topk[k] for k in m_topk.keys()},
                        d=d, s0=s0, m=mid, seed=seed, dataset=str(dataset_path),
                    )

                    # --- save per-m model snapshot ---
                    per_model = group_dir / f"model_m={mid}_exp_linear_{mode}.pt"
                    torch.save(
                        {
                            "d": d, "s0": s0, "m": mid, "seed": seed,
                            "dataset_path": str(dataset_path),
                            "cfg": asdict(cfg),
                            "A_est": A_est.detach().cpu(),
                            "A_topk": A_topk.detach().cpu(),
                            "W_est": (model.W_est.detach().cpu() if getattr(model, "W_est", None) is not None else None),
                            "G_est": (model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None),
                        },
                        per_model,
                    )

                    _print_one(f"[m={mid}/{len(m_list)}] nnz={int((A_est!=0).sum().item())}", m_raw, m_topk)

                # ---- aggregate over m ----
                keys_raw, per_key_raw = _stack_metrics(m_metrics_raw)
                keys_topk, per_key_topk = _stack_metrics(m_metrics_topk)

                mean_raw, std_raw = _mean_std(per_key_raw)
                mean_topk, std_topk = _mean_std(per_key_topk)

                # save group arrays (over m)
                allm_npz = group_dir / f"results_allm_{len(m_list)}m_exp_linear_{mode}.npz"
                np.savez_compressed(
                    allm_npz,
                    **{f"raw_{k}": per_key_raw[k] for k in keys_raw},
                    **{f"topk_{k}": per_key_topk[k] for k in keys_topk},
                    d=d, s0=s0, num_m=len(m_list),
                )

                # save summary mean/std (over m)
                summary_npz = group_dir / f"results_summary_{len(m_list)}m_exp_linear_{mode}.npz"
                np.savez_compressed(
                    summary_npz,
                    **{f"raw_mean_{k}": mean_raw[k] for k in keys_raw},
                    **{f"raw_std_{k}": std_raw[k] for k in keys_raw},
                    **{f"topk_mean_{k}": mean_topk[k] for k in keys_topk},
                    **{f"topk_std_{k}": std_topk[k] for k in keys_topk},
                    d=d, s0=s0, num_m=len(m_list),
                )

                _print_mean_std("[RAW] mean/std over m", mean_raw, std_raw)
                _print_mean_std("[TOPK] mean/std over m", mean_topk, std_topk)

                print(f"\nSaved group dir: {group_dir}")
                print(f"  per-m   -> result_m=*.npz / model_m=*.pt")
                print(f"  allm    -> {allm_npz.name}")
                print(f"  summary -> {summary_npz.name}")


def main():
    global DATA_DIR, OUT_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0 ... (default: auto)")
    parser.add_argument("--no-log", action="store_true", help="disable Tee logging to full_run.log (group run.log still saved)")
    args = parser.parse_args()

    # ---- device ----
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    DATA_DIR = args.data_dir.resolve()
    OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- path check ----
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"DATA_DIR not found: {DATA_DIR}")

    print(f"[INFO] cwd      = {Path.cwd()}")
    print(f"[INFO] script   = {SCRIPT_DIR}")
    print(f"[INFO] DATA_DIR = {DATA_DIR}")
    print(f"[INFO] OUT_DIR  = {OUT_DIR}")
    print(f"[INFO] device   = {device}")

    if args.no_log:
        run_all_experiments_over_m(cfg_noorder, cfg_order, base_seed=args.base_seed, device=device, data_dir=DATA_DIR, out_dir=OUT_DIR)
        return

    full_log = OUT_DIR / "full_run.log"
    with tee_to(full_log):
        print(f"[INFO] cwd      = {Path.cwd()}")
        print(f"[INFO] script   = {SCRIPT_DIR}")
        print(f"[INFO] DATA_DIR = {DATA_DIR}")
        print(f"[INFO] OUT_DIR  = {OUT_DIR}")
        print(f"[INFO] device   = {device}")
        run_all_experiments_over_m(cfg_noorder, cfg_order, base_seed=args.base_seed, device=device, data_dir=DATA_DIR, out_dir=OUT_DIR)

    print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()