from __future__ import annotations

import argparse
import json
import random
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# ---------------------------
# Import algorithm + metrics
# ---------------------------
from differentiable_nonlinear_sharedlatent import (
    DagmaNonlinearWGConfig,
    DagmaTorchNonlinearWGOrderCycleSharedLatent,
)

# metrics helpers live in your project (utils.py / dag_utils.py)
try:
    from utils import hard_adj_topk_global, eval_dag_metrics_whole
except Exception:
    try:
        from dag_utils import hard_adj_topk_global, eval_dag_metrics_whole
    except Exception as e:
        raise ImportError(
            "Cannot import metrics helpers (hard_adj_topk_global, eval_dag_metrics_whole). "
            "Make sure utils.py (or dag_utils.py) is on PYTHONPATH / same folder as this script."
        ) from e


# =============================================================================
# Path defaults
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

# Default dataset folder:
#   .../uncertainty_proj/Reachability_Continuous/data_experiment/gauss_nonlinear
DEFAULT_DATA_DIR = PROJECT_DIR / "Reachability_Continuous" / "data_experiment" / "gauss_nonlinear"

# Default output root:
#   .../uncertainty_proj/differentiable_framework/gaussian_nonlinear_output
DEFAULT_OUT_DIR = SCRIPT_DIR / "gaussian_nonlinear_output"


# =============================================================================
# logging: tee_to(run.log)
# =============================================================================
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


@contextmanager
def tee_to(log_path: Path):
    """Duplicate stdout/stderr to a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w", encoding="utf-8")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(old_out, f)  # type: ignore
    sys.stderr = _Tee(old_err, f)  # type: ignore
    try:
        yield
    finally:
        sys.stdout = old_out
        sys.stderr = old_err
        f.close()


# =============================================================================
# reproducibility
# =============================================================================
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# dataset discovery (linear-style)
# =============================================================================
_RE_D = re.compile(r"d=(\d+)")
_RE_S0 = re.compile(r"s0=(\d+)")
_RE_ER = re.compile(r"er=(\d+)")
_RE_M = re.compile(r"m=(\d+)")


def _parse_int(pat: re.Pattern, s: str, default: Optional[int] = None) -> Optional[int]:
    m = pat.search(s)
    return int(m.group(1)) if m else default


def infer_er_from_d_s0(d: int, s0: int) -> int:
    """If filename has no er= token, use er = round(s0 / d)."""
    d = int(d)
    s0 = int(s0)
    if d <= 0:
        return 0
    return int(round(float(s0) / float(d)))


def find_datasets(
    data_dir: Path,
    *,
    recursive: bool = False,
    default_er: Optional[int] = None,
) -> List[Tuple[int, int, int, int, Path]]:
    """Find dataset files and parse (d, s0, er, m) from filename.

    If `er` is missing in filename:
      - if default_er is not None: use that
      - else infer_er_from_d_s0(d, s0)
    """
    files = sorted(data_dir.rglob("*.pt")) if recursive else sorted(data_dir.glob("*.pt"))

    items: List[Tuple[int, int, int, int, Path]] = []
    for p in files:
        name = p.name
        d = _parse_int(_RE_D, name, None)
        s0 = _parse_int(_RE_S0, name, None)
        mid = _parse_int(_RE_M, name, None)
        er_raw = _parse_int(_RE_ER, name, None)

        # If filename doesn't follow the pattern, skip.
        if d is None or s0 is None or mid is None:
            continue

        if er_raw is None:
            er = int(default_er) if default_er is not None else infer_er_from_d_s0(int(d), int(s0))
        else:
            er = int(er_raw)

        items.append((int(d), int(s0), int(er), int(mid), p))

    return items


# =============================================================================
# printing helpers
# =============================================================================
def _print_one(header: str, m_raw: Dict[str, Any], m_topk: Dict[str, Any]) -> None:
    print(header)
    # keep keys compatible with your existing utils
    if "shd_directed_edgewise" in m_raw:
        print(
            f"  RAW : pair_shd={m_raw['shd_structural']:.0f} f1={m_raw['f1']:.4g} "
            f"dir_shd={m_raw['shd_directed_edgewise']:.0f} f1_dir={m_raw['f1_dir']:.4g} pred_dir={m_raw['pred_size_dir']:.0f}"
        )
        print(
            f"  TOPK: pair_shd={m_topk['shd_structural']:.0f} f1={m_topk['f1']:.4g} "
            f"dir_shd={m_topk['shd_directed_edgewise']:.0f} f1_dir={m_topk['f1_dir']:.4g} pred_dir={m_topk['pred_size_dir']:.0f}"
        )
        return

    # fallback: linear-style metrics
    print(
        f"  RAW : shd={m_raw['shd_structural']} f1={m_raw['f1']:.4g} "
        f"tp={m_raw['tp']} fp={m_raw['fp']} fn={m_raw['fn']} "
        f"pred_und={m_raw.get('pred_size_und', 0)} reversed={m_raw.get('reversed', 0)}"
    )
    print(
        f"  TOPK: shd={m_topk['shd_structural']} f1={m_topk['f1']:.4g} "
        f"tp={m_topk['tp']} fp={m_topk['fp']} fn={m_topk['fn']} "
        f"pred_und={m_topk.get('pred_size_und', 0)} reversed={m_topk.get('reversed', 0)}"
    )


def _stack_metrics(metrics_list: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    if len(metrics_list) == 0:
        return [], {}
    keys = sorted(metrics_list[0].keys())
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        out[k] = np.array([float(m[k]) for m in metrics_list], dtype=np.float64)
    return keys, out


def _mean_std(per_key: Dict[str, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float]]:
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for k, v in per_key.items():
        mean[k] = float(np.mean(v))
        # match linear runner: population std
        std[k] = float(np.std(v))
    return mean, std


def _print_mean_std(tag: str, mean: Dict[str, float], std: Dict[str, float]) -> None:
    print(tag)
    for k in sorted(mean.keys()):
        print(f"  {k}: {mean[k]:.4g} ± {std[k]:.4g}")


# =============================================================================
# core runner (linear-style folder structure)
# =============================================================================
def run_all_experiments_over_m(
    cfg_noorder_base: DagmaNonlinearWGConfig,
    cfg_order_base: DagmaNonlinearWGConfig,
    *,
    data_dir: Path,
    out_dir: Path,
    base_seed: int = 0,
    device: Optional[torch.device] = None,
    recursive: bool = False,
    default_er: Optional[int] = None,
    # filters
    only_d: Optional[int] = None,
    only_s0: Optional[int] = None,
    only_er: Optional[int] = None,
    only_m: Optional[List[int]] = None,
    # barrier settings
    run_barrier_A: bool = True,
    run_barrier_G: bool = True,
    # shared-latent params
    latent_dim: int = 1,
    learn_heads: bool = True,
    head_lr_mult: float = 0.1,
    head_init_std: float = 0.1,
    latent_init_std: Optional[float] = None,
    init_w_bias: float = 0.0,
    init_z_bias: Optional[float] = None,
) -> None:
    """Run experiments and save under the layout (same as linear, plus sharedlatent level):

      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/run.log
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/m={m}/barrier_A/{metrics.json,result.pt}
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/m={m}/barrier_G/{metrics.json,result.pt}

    Shared-latent extras are controlled by the args: latent_dim/learn_heads/head_lr_mult/...
    """

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    items = find_datasets(data_dir, recursive=recursive, default_er=default_er)
    print(f"Found {len(items)} datasets under: {data_dir}")
    if len(items) == 0:
        print("[WARN] No dataset files found. Check data_dir and filename pattern.")
        return

    # ---- group by (d, s0, er) ----
    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    for d, s0, er, mid, p in items:
        if (only_d is not None) and (int(d) != int(only_d)):
            continue
        if (only_s0 is not None) and (int(s0) != int(only_s0)):
            continue
        if (only_er is not None) and (int(er) != int(only_er)):
            continue
        if (only_m is not None) and (int(mid) not in set(map(int, only_m))):
            continue
        groups.setdefault((d, s0, er), []).append((mid, p))

    if not groups:
        print("[WARN] No groups matched the filters.")
        return

    for k in groups:
        groups[k].sort(key=lambda x: x[0])

    barriers: List[Tuple[str, str]] = []
    if run_barrier_A:
        barriers.append(("A", "barrier_A"))
    if run_barrier_G:
        barriers.append(("G", "barrier_G"))

    for mode, cfg_base, with_order in [
        ("no_order", cfg_noorder_base, False),
        ("order", cfg_order_base, True),
    ]:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"MODE = {mode}  |  output -> {mode_dir}")
        print("=" * 80)

        for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            # per-group cfg: keep exactly the base cfg
            cfg_group = replace(cfg_base)

            group_dir = mode_dir / f"d{d}_s0{s0}_er{er}_result"
            group_dir.mkdir(parents=True, exist_ok=True)
            group_log = group_dir / "run.log"

            with tee_to(group_log):
                print("\n" + "-" * 80)
                print(f"[GROUP] d={d}  s0={s0}  er={er}  (#datasets m={len(m_list)})")
                print(f"[GROUP_LOG] -> {group_log}")
                print(
                    f"[CFG] s={cfg_group.s}  hidden={cfg_group.hidden}  lr={cfg_group.lr}  "
                    f"warm_iter={cfg_group.warm_iter}  max_iter={cfg_group.max_iter}"
                )
                print(f"[BARRIERS] run_barrier_A={run_barrier_A} run_barrier_G={run_barrier_G}")
                print(
                    f"[SHAREDLATENT] latent_dim={latent_dim} learn_heads={learn_heads} "
                    f"head_lr_mult={head_lr_mult} head_init_std={head_init_std} "
                    f"latent_init_std={latent_init_std} init_w_bias={init_w_bias} init_z_bias={init_z_bias}"
                )
                print("-" * 80)

                summary_by_barrier: Dict[str, Dict[str, Any]] = {}
                for _bkey, bdir in barriers:
                    summary_by_barrier[bdir] = {"m_metrics_raw": [], "m_metrics_topk": []}

                for idx, (mid, dataset_path) in enumerate(m_list, start=1):
                    seed = int(base_seed + 1000 * mid + 10 * d + s0)
                    print("\n" + "." * 80)
                    print(f"[DATA] m={mid}  seed={seed}  path={dataset_path.name}")
                    print("." * 80)

                    dataset = torch.load(dataset_path, map_location=device)
                    W_true = dataset["W_true"].to(device)
                    X = dataset["X"].to(device)

                    G_true_struct = (W_true.detach().cpu().numpy() != 0)
                    order_O = dataset.get("G_obs", None)
                    order_M = dataset.get("Mask", None)

                    for bkey, bdir in barriers:
                        m_dir = group_dir / f"m={mid}" / bdir
                        m_dir.mkdir(parents=True, exist_ok=True)

                        # seed (same for A/G) so both barriers start from the same init
                        set_all_seeds(seed)

                        # cfg for this barrier: enforce barrier_on and a sensible weight
                        if bkey == "A":
                            cfg_b = replace(
                                cfg_group,
                                barrier_on="A",
                                barrier_w_G=0.0,
                            )
                        else:
                            bwG = float(cfg_group.barrier_w_G)
                            if bwG == 0.0:
                                bwG = float(cfg_group.barrier_w_A)
                            cfg_b = replace(
                                cfg_group,
                                barrier_on="G",
                                barrier_w_A=0.0,
                                barrier_w_G=bwG,
                            )

                        print(
                            f"\n[RUN] mode={mode}  m={mid}  barrier_on={bkey}  "
                            f"s={cfg_b.s}  mu_init={cfg_b.mu_init}"
                        )

                        model = DagmaTorchNonlinearWGOrderCycleSharedLatent(
                            int(d), device=device, dtype=torch.float64, verbose=cfg_b.verbose
                        )

                        if with_order and (order_O is not None) and (order_M is not None) and float(cfg_b.mu_order) != 0.0:
                            A_est = model.fit(
                                X,
                                cfg_b,
                                order_O=order_O,
                                order_M=order_M,
                                latent_dim=int(latent_dim),
                                learn_heads=bool(learn_heads),
                                head_lr_mult=float(head_lr_mult),
                                head_init_std=float(head_init_std),
                                latent_init_std=latent_init_std,
                                init_w_bias=float(init_w_bias),
                                init_z_bias=init_z_bias,
                            )
                        else:
                            A_est = model.fit(
                                X,
                                cfg_b,
                                order_O=None,
                                order_M=None,
                                latent_dim=int(latent_dim),
                                learn_heads=bool(learn_heads),
                                head_lr_mult=float(head_lr_mult),
                                head_init_std=float(head_init_std),
                                latent_init_std=latent_init_std,
                                init_w_bias=float(init_w_bias),
                                init_z_bias=init_z_bias,
                            )

                        # metrics
                        G_hat = (A_est.detach().cpu().numpy() != 0)
                        m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)

                        A_topk = hard_adj_topk_global(A_est, k=int(s0))
                        G_hat_topk = (A_topk.detach().cpu().numpy() != 0)
                        m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)

                        summary_by_barrier[bdir]["m_metrics_raw"].append(m_raw)
                        summary_by_barrier[bdir]["m_metrics_topk"].append(m_topk)

                        # metrics.json
                        metrics_payload = {
                            "d": int(d),
                            "s0": int(s0),
                            "er": int(er),
                            "m": int(mid),
                            "seed": int(seed),
                            "dataset_path": str(dataset_path),
                            "mode": mode,
                            "barrier_on": bkey,
                            "cfg_base": asdict(cfg_group),
                            "cfg_used": asdict(cfg_b),
                            "sharedlatent": {
                                "latent_dim": int(latent_dim),
                                "learn_heads": bool(learn_heads),
                                "head_lr_mult": float(head_lr_mult),
                                "head_init_std": float(head_init_std),
                                "latent_init_std": (None if latent_init_std is None else float(latent_init_std)),
                                "init_w_bias": float(init_w_bias),
                                "init_z_bias": (None if init_z_bias is None else float(init_z_bias)),
                            },
                            "raw": {k: float(m_raw[k]) for k in m_raw.keys()},
                            "topk": {k: float(m_topk[k]) for k in m_topk.keys()},
                        }
                        with open(m_dir / "metrics.json", "w", encoding="utf-8") as f:
                            json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

                        # result.pt
                        torch.save(
                            {
                                "d": int(d),
                                "s0": int(s0),
                                "er": int(er),
                                "m": int(mid),
                                "seed": int(seed),
                                "dataset_path": str(dataset_path),
                                "mode": mode,
                                "barrier_on": bkey,
                                "cfg_base": asdict(cfg_group),
                                "cfg_used": asdict(cfg_b),
                                "sharedlatent": {
                                    "latent_dim": int(latent_dim),
                                    "learn_heads": bool(learn_heads),
                                    "head_lr_mult": float(head_lr_mult),
                                    "head_init_std": float(head_init_std),
                                    "latent_init_std": (None if latent_init_std is None else float(latent_init_std)),
                                    "init_w_bias": float(init_w_bias),
                                    "init_z_bias": (None if init_z_bias is None else float(init_z_bias)),
                                },
                                "metrics_raw": m_raw,
                                "metrics_topk": m_topk,
                                "A_est": A_est.detach().cpu(),
                                "A_topk": A_topk.detach().cpu(),
                                "G_est": (model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None),
                                "W_mag_est": (
                                    model.W_mag_est.detach().cpu()
                                    if getattr(model, "W_mag_est", None) is not None
                                    else None
                                ),
                                # shared-latent internal params (optional; convenient for debugging)
                                "H": (model.H.detach().cpu() if getattr(model, "H", None) is not None else None),
                                "w_head": (
                                    model.w_head.detach().cpu()
                                    if getattr(model, "w_head", None) is not None
                                    else None
                                ),
                                "z_head": (
                                    model.z_head.detach().cpu()
                                    if getattr(model, "z_head", None) is not None
                                    else None
                                ),
                                "b_w": (model.b_w.detach().cpu() if getattr(model, "b_w", None) is not None else None),
                                "b_z": (model.b_z.detach().cpu() if getattr(model, "b_z", None) is not None else None),
                            },
                            m_dir / "result.pt",
                        )

                        _print_one(
                            f"[m={mid}/{len(m_list)} | barrier_{bkey}] nnz={int((A_est != 0).sum().item())}",
                            m_raw,
                            m_topk,
                        )

                # ---- aggregate over m, save summary.json per barrier ----
                for bkey, bdir in barriers:
                    m_metrics_raw = summary_by_barrier[bdir]["m_metrics_raw"]
                    m_metrics_topk = summary_by_barrier[bdir]["m_metrics_topk"]

                    keys_raw, per_key_raw = _stack_metrics(m_metrics_raw)
                    keys_topk, per_key_topk = _stack_metrics(m_metrics_topk)
                    mean_raw, std_raw = _mean_std(per_key_raw)
                    mean_topk, std_topk = _mean_std(per_key_topk)

                    summary = {
                        "d": int(d),
                        "s0": int(s0),
                        "er": int(er),
                        "num_m": int(len(m_list)),
                        "mode": mode,
                        "barrier_on": bkey,
                        "raw_mean": mean_raw,
                        "raw_std": std_raw,
                        "topk_mean": mean_topk,
                        "topk_std": std_topk,
                    }
                    with open(group_dir / f"summary_{bdir}.json", "w", encoding="utf-8") as f:
                        json.dump(summary, f, ensure_ascii=False, indent=2)

                    _print_mean_std(f"[{bdir.upper()} RAW] mean/std over m", mean_raw, std_raw)
                    _print_mean_std(f"[{bdir.upper()} TOPK] mean/std over m", mean_topk, std_topk)

                print(f"\nSaved group dir: {group_dir}")
                print(f"  log     -> {group_log}")
                print(f"  per-m   -> {group_dir}/m=*/barrier_*/(metrics.json,result.pt)")
                print(f"  summary -> summary_barrier_*.json")


# =============================================================================
# default configs (same as your nonlinear defaults; unused lambdas removed in algo)
# =============================================================================
def _build_default_cfgs() -> Tuple[DagmaNonlinearWGConfig, DagmaNonlinearWGConfig]:
    cfg_noorder = DagmaNonlinearWGConfig(
        T=5,
        mu_init=0.1,
        mu_factor=0.1,
        s=(1.0, 0.9, 0.8, 0.7, 0.6),

        warm_iter=10000,
        max_iter=10000,
        lr=1e-2,
        checkpoint=1000,
        tol=1e-6,

        hidden=20,
        init_decoder_zero=False,
        init_decoder_scale=1e-3,
        act="leaky_relu",
        leaky_slope=0.01,

        data_loss="mse",

        barrier_on="A",
        barrier_w_A=0.1,
        barrier_w_G=0.0,

        lambda_A_l1=1e-4,

        mu_order=0.0,
        mu_cycle=0.5,
        mu_cycle_factor=0.1,
        cycle_every=5,

        g_init=0.05,
        tau_g=1.0,
        gate_eps=0.0,

        w_threshold=0.1,
        order_dtype="float32",
        verbose=True,
    )

    cfg_order = DagmaNonlinearWGConfig(
        T=5,
        mu_init=0.1,
        mu_factor=0.1,
        s=(1.0, 0.9, 0.8, 0.7, 0.6),

        warm_iter=10000,
        max_iter=10000,
        lr=1e-2,
        checkpoint=1000,
        tol=1e-6,

        hidden=20,
        init_decoder_zero=False,
        init_decoder_scale=1e-3,
        act="leaky_relu",
        leaky_slope=0.01,

        data_loss="mse",

        barrier_on="A",
        barrier_w_A=0.1,
        barrier_w_G=0.0,

        lambda_A_l1=1e-4,

        mu_order=0.5,
        mu_order_factor=0.2,
        mu_cycle=0.5,
        mu_cycle_factor=0.1,
        cycle_every=5,

        g_init=0.05,
        tau_g=1.0,
        gate_eps=0.0,

        w_threshold=0.1,
        order_dtype="float32",
        verbose=True,
    )

    return cfg_noorder, cfg_order


# =============================================================================
# main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="dataset folder containing *.pt files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="output root folder (will create gaussian_nonlinear_output/sharedlatent/...)",
    )
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0 ... (default: auto)")
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None, help="if set, use this er when filename lacks er=")

    # quick test filters
    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='comma list like "1,2,3,4,5"')

    # barrier options
    parser.add_argument("--only-barrier", type=str, default=None, choices=["A", "G"], help="run only one barrier")

    # shared-latent options
    parser.add_argument("--latent-dim", type=int, default=1)
    parser.add_argument("--no-learn-heads", action="store_true", help="freeze head params (w_head/z_head/b_w/b_z)")
    parser.add_argument("--head-lr-mult", type=float, default=0.1)
    parser.add_argument("--head-init-std", type=float, default=0.1)
    parser.add_argument("--latent-init-std", type=float, default=None)
    parser.add_argument("--init-w-bias", type=float, default=0.0)
    parser.add_argument("--init-z-bias", type=float, default=None)

    args = parser.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    only_m: Optional[List[int]] = None
    if args.only_m:
        only_m = [int(x) for x in args.only_m.split(",") if x.strip()]

    runA = True
    runG = True
    if args.only_barrier == "A":
        runG = False
    if args.only_barrier == "G":
        runA = False

    cfg_noorder, cfg_order = _build_default_cfgs()

    out_dir_root = args.out_dir.resolve() / "sharedlatent"
    out_dir_root.mkdir(parents=True, exist_ok=True)

    full_log = out_dir_root / "full_run.log"
    with tee_to(full_log):
        print(f"[INFO] data_dir={args.data_dir.resolve()} out_dir={out_dir_root} device={device}")
        print(f"[INFO] filters: only_d={args.only_d} only_s0={args.only_s0} only_er={args.only_er} only_m={only_m}")
        print(f"[INFO] barriers: runA={runA} runG={runG}")
        print(f"[INFO] recursive={bool(args.recursive)} default_er={args.default_er}")
        print(
            f"[INFO] sharedlatent: latent_dim={args.latent_dim} learn_heads={not bool(args.no_learn_heads)} "
            f"head_lr_mult={args.head_lr_mult} head_init_std={args.head_init_std} "
            f"latent_init_std={args.latent_init_std} init_w_bias={args.init_w_bias} init_z_bias={args.init_z_bias}"
        )

        run_all_experiments_over_m(
            cfg_noorder,
            cfg_order,
            data_dir=args.data_dir.resolve(),
            out_dir=out_dir_root,
            base_seed=int(args.base_seed),
            device=device,
            recursive=bool(args.recursive),
            default_er=args.default_er,
            only_d=args.only_d,
            only_s0=args.only_s0,
            only_er=args.only_er,
            only_m=only_m,
            run_barrier_A=runA,
            run_barrier_G=runG,
            latent_dim=int(args.latent_dim),
            learn_heads=not bool(args.no_learn_heads),
            head_lr_mult=float(args.head_lr_mult),
            head_init_std=float(args.head_init_std),
            latent_init_std=args.latent_init_std,
            init_w_bias=float(args.init_w_bias),
            init_z_bias=args.init_z_bias,
        )

    print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()
