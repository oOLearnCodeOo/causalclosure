import argparse
import re
from pathlib import Path
import sys
import torch
import numpy as np
from dataclasses import asdict, replace
from contextlib import contextmanager

import differentiable_linear
from differentiable_linear import DagmaWGConfig, DagmaTorchLinearWGFaithfulFast
import utils
from utils import hard_adj_topk_global, eval_dag_metrics_whole


# =============================================================================
# Paths: based on the script's own directory, to avoid relative paths breaking under Slurm / a different cwd
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent           # .../uncertainty_proj/differentiable_framework
PROJECT_DIR = SCRIPT_DIR.parent                        # .../uncertainty_proj

# Default data path: .../uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear
DATA_DIR = PROJECT_DIR / "Reachability_Continuous" / "data_experiment" / "gauss_linear"

# Default output path: .../uncertainty_proj/differentiable_framework/gaussian_linear_output
OUT_DIR = SCRIPT_DIR / "gaussian_linear_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Configuration (modified per your request)
#   #1 lambda1 = 1e-2
#   #3 warm_iter = 10000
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

    lambda1=1e-2,          # <-- changed
    w_threshold=0.1,

    mu_cycle=10.0,
    mu_cycle_factor=0.5,
    cycle_every=2,
    order_dtype="float32",
    tc_backend="auto",
    tc_auto_threshold=64,

    warm_iter=10000,       # <-- changed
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

    lambda1=1e-2,          # <-- changed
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

    warm_iter=10000,       # <-- changed
    max_iter=10000,
    lr=1e-2,
    verbose=True,

    order_cache=True,
    order_cache_drop_raw=True,
)


PAT = re.compile(r"dag_data_d=(\d+)_s0=(\d+)_m=(\d+)_without_standardization_gauss_linear\.pt$")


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
    return int(np.round(float(s0) / float(d)))


def find_datasets():
    files = sorted(DATA_DIR.rglob("dag_data_d=*_s0=*_without_standardization_gauss_linear.pt"))
    items = []
    for p in files:
        m = PAT.search(p.name)
        if not m:
            continue
        d = int(m.group(1))
        s0 = int(m.group(2))
        er = infer_er(d, s0)
        mid = int(m.group(3))
        if d in {10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100} and er in allowed_ers_for_d(d):
            items.append((d, s0, er, mid, p))
    items.sort(key=lambda x: (x[0], x[1], x[2], x[3]))  # (d,s0,er,m)
    return items


def _stack_metrics(list_of_dicts):
    keys = sorted(list_of_dicts[0].keys())
    per_key = {k: np.array([float(d[k]) for d in list_of_dicts], dtype=float) for k in keys}
    return keys, per_key


def _mean_std(per_key: dict):
    mean = {k: float(np.mean(v)) for k, v in per_key.items()}
    std = {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in per_key.items()}
    return mean, std


def _print_one(tag: str, m_raw: dict, m_topk: dict):
    print(tag)
    print(f"  raw : pair_shd={m_raw['shd_structural']:.0f} f1={m_raw['f1']:.4g} "
          f"dir_shd={m_raw['shd_directed_edgewise']:.0f} f1_dir={m_raw['f1_dir']:.4g} pred_dir={m_raw['pred_size_dir']:.0f}")
    print(f"  topk: pair_shd={m_topk['shd_structural']:.0f} f1={m_topk['f1']:.4g} "
          f"dir_shd={m_topk['shd_directed_edgewise']:.0f} f1_dir={m_topk['f1_dir']:.4g} pred_dir={m_topk['pred_size_dir']:.0f}")


def _print_mean_std(title: str, mean: dict, std: dict):
    print(f"\n{title}")
    for k in sorted(mean.keys()):
        print(f"  {k:24s} mean={mean[k]:.6g} std={std[k]:.6g}")


# =============================================================================
# cov_cond computation + threshold-based dynamic adjustment of mu_init
#   #2 when cov_cond >= 1e16, mu_init -> 1e-2
# =============================================================================
def compute_cov_cond(X: torch.Tensor, eps: float = 1e-30) -> float:
    """
    cov_cond: cond(cov) = lambda_max / lambda_min  (using eigvalsh on covariance)
    - X: [n, d]
    """
    # float64 is more numerically stable
    Xd = X.detach()
    if Xd.dtype != torch.float64:
        Xd = Xd.to(dtype=torch.float64)

    Xc = Xd - Xd.mean(0, keepdim=True)
    n = int(Xc.shape[0])

    cov = (Xc.T @ Xc) / float(n)  # [d, d]
    eig = torch.linalg.eigvalsh(cov)  # ascending

    lam_min = torch.abs(eig[0]).clamp(min=eps)
    lam_max = torch.abs(eig[-1]).clamp(min=eps)
    cond = (lam_max / lam_min).item()
    return float(cond)


def maybe_adjust_cfg_mu_init(cfg: DagmaWGConfig, cov_cond: float, thresh: float = 1e16) -> DagmaWGConfig:
    if cov_cond >= thresh:
        return replace(cfg, mu_init=1e-2)
    return cfg


def run_all_experiments_over_m(
    cfg_noorder,
    cfg_order,
    base_seed: int = 0,
    device: torch.device = None,
    cov_cond_thresh: float = 1e16,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    items = find_datasets()
    print(f"Found {len(items)} datasets under: {DATA_DIR}")

    if len(items) == 0:
        print("[WARN] No dataset files found. Check DATA_DIR and filename pattern.")
        return

    # ---- group by (d, s0, er) ----
    groups = {}
    for d, s0, er, mid, p in items:
        groups.setdefault((d, s0, er), []).append((mid, p))
    for k in groups:
        groups[k].sort(key=lambda x: x[0])

    for mode, cfg_base in [("noorder", cfg_noorder), ("order", cfg_order)]:
        mode_dir = OUT_DIR / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"MODE = {mode}  |  output -> {mode_dir}")
        print("=" * 80)

        for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):

            group_dir = mode_dir / f"d{d}_s0{s0}_er{er}_result"
            group_dir.mkdir(parents=True, exist_ok=True)
            group_log = group_dir / "run.log"

            with tee_to(group_log):
                print("\n" + "-" * 80)
                print(f"[GROUP] d={d}  s0={s0}  er={er}  (#datasets m={len(m_list)})")
                print(f"[GROUP_LOG] -> {group_log}")
                print(f"[CFG_BASE] lambda1={cfg_base.lambda1} warm_iter={cfg_base.warm_iter} max_iter={cfg_base.max_iter} lr={cfg_base.lr}")
                print(f"[COV_COND_THRESH] {cov_cond_thresh:.3e}  (if >= thresh => mu_init=1e-2)")
                print("-" * 80)

                m_metrics_raw = []
                m_metrics_topk = []

                for (mid, dataset_path) in m_list:
                    seed = base_seed + 1000 * mid + 10 * d + s0
                    set_all_seeds(seed)

                    dataset = torch.load(dataset_path, map_location=device)
                    W_true = dataset["W_true"].to(device)
                    X = dataset["X"].to(device)

                    # ---- compute cov_cond & maybe adjust mu_init ----
                    cov_cond = compute_cov_cond(X)
                    cfg_run = maybe_adjust_cfg_mu_init(cfg_base, cov_cond, thresh=cov_cond_thresh)

                    print("\n" + "." * 80)
                    print(f"[DATA] m={mid}  seed={seed}  path={dataset_path.name}")
                    print(f"[COV_COND] {cov_cond:.6e}  |  mu_init(base)={cfg_base.mu_init}  ->  mu_init(run)={cfg_run.mu_init}")
                    print("." * 80)

                    G_true_struct = (W_true.detach().cpu().numpy() != 0)
                    order_O = dataset.get("G_obs", None)
                    order_M = dataset.get("Mask", None)

                    model = DagmaTorchLinearWGFaithfulFast(
                        d, work_device=device, dtype=torch.float64, verbose=cfg_run.verbose
                    )

                    if mode == "order" and (order_O is not None) and (order_M is not None):
                        A_est = model.fit(X, cfg_run, order_O=order_O, order_M=order_M)
                    else:
                        A_est = model.fit(X, cfg_run)

                    G_hat = (A_est.detach().cpu().numpy() != 0)
                    m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)

                    A_topk = hard_adj_topk_global(A_est, k=int(s0))
                    G_hat_topk = (A_topk.detach().cpu().numpy() != 0)
                    m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)

                    m_metrics_raw.append(m_raw)
                    m_metrics_topk.append(m_topk)

                    # --- save per-m metrics ---
                    per_npz = group_dir / f"result_m={mid}_gaussian_linear_{mode}.npz"
                    np.savez_compressed(
                        per_npz,
                        cov_cond=cov_cond,
                        mu_init_used=float(cfg_run.mu_init),
                        **{f"raw_{k}": m_raw[k] for k in m_raw.keys()},
                        **{f"topk_{k}": m_topk[k] for k in m_topk.keys()},
                        d=d, s0=s0, m=mid, seed=seed, dataset=str(dataset_path),
                    )

                    # --- save per-m model snapshot ---
                    per_model = group_dir / f"model_m={mid}_gaussian_linear_{mode}.pt"
                    torch.save(
                        {
                            "d": d, "s0": s0, "m": mid, "seed": seed,
                            "dataset_path": str(dataset_path),
                            "cov_cond": cov_cond,
                            "cfg_base": asdict(cfg_base),
                            "cfg_used": asdict(cfg_run),
                            "A_est": A_est.detach().cpu(),
                            "A_topk": A_topk.detach().cpu(),
                            "W_est": (model.W_est.detach().cpu() if getattr(model, "W_est", None) is not None else None),
                            "G_est": (model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None),
                        },
                        per_model,
                    )

                    _print_one(f"[m={mid}/{len(m_list)}] nnz={int((A_est != 0).sum().item())}", m_raw, m_topk)

                # ---- aggregate over m ----
                keys_raw, per_key_raw = _stack_metrics(m_metrics_raw)
                keys_topk, per_key_topk = _stack_metrics(m_metrics_topk)

                mean_raw, std_raw = _mean_std(per_key_raw)
                mean_topk, std_topk = _mean_std(per_key_topk)

                allm_npz = group_dir / f"results_allm_{len(m_list)}m_gaussian_linear_{mode}.npz"
                np.savez_compressed(
                    allm_npz,
                    **{f"raw_{k}": per_key_raw[k] for k in keys_raw},
                    **{f"topk_{k}": per_key_topk[k] for k in keys_topk},
                    d=d, s0=s0, num_m=len(m_list),
                )

                summary_npz = group_dir / f"results_summary_{len(m_list)}m_gaussian_linear_{mode}.npz"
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
    parser.add_argument("--no-log", action="store_true", help="disable Tee logging to file")
    parser.add_argument("--cov-cond-thresh", type=float, default=1e16,
                        help="if cov_cond >= thresh => mu_init = 1e-2 for that run")
    args = parser.parse_args()

    # ---- device ----
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    DATA_DIR = args.data_dir.resolve()
    OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"DATA_DIR not found: {DATA_DIR}")

    print(f"[INFO] cwd      = {Path.cwd()}")
    print(f"[INFO] script   = {SCRIPT_DIR}")
    print(f"[INFO] DATA_DIR = {DATA_DIR}")
    print(f"[INFO] OUT_DIR  = {OUT_DIR}")
    print(f"[INFO] device   = {device}")
    print(f"[INFO] cov_cond_thresh = {args.cov_cond_thresh:.3e}")

    if args.no_log:
        run_all_experiments_over_m(
            cfg_noorder, cfg_order,
            base_seed=args.base_seed,
            device=device,
            cov_cond_thresh=args.cov_cond_thresh,
        )
        return

    full_log = OUT_DIR / "full_run.log"
    with tee_to(full_log):
        print(f"[INFO] cwd      = {Path.cwd()}")
        print(f"[INFO] script   = {SCRIPT_DIR}")
        print(f"[INFO] DATA_DIR = {DATA_DIR}")
        print(f"[INFO] OUT_DIR  = {OUT_DIR}")
        print(f"[INFO] device   = {device}")
        print(f"[INFO] cov_cond_thresh = {args.cov_cond_thresh:.3e}")
        run_all_experiments_over_m(
            cfg_noorder, cfg_order,
            base_seed=args.base_seed,
            device=device,
            cov_cond_thresh=args.cov_cond_thresh,
        )

    print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()