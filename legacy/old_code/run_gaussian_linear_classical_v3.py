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
from dagma_wg_linear import DagmaWGConfig, DagmaTorchLinearWGFaithfulFast

try:
    from utils import hard_adj_topk_global, eval_dag_metrics_whole
except Exception:
    from dag_utils import hard_adj_topk_global, eval_dag_metrics_whole


# =========================
# logging: tee_to(run.log)
# =========================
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


# =========================
# reproducibility
# =========================
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# dataset discovery
# =========================
_RE_D = re.compile(r"d=(\d+)")
_RE_S0 = re.compile(r"s0=(\d+)")
_RE_ER = re.compile(r"er=(\d+)")
_RE_M = re.compile(r"m=(\d+)")


def _parse_int(pat: re.Pattern, s: str, default: Optional[int] = None) -> Optional[int]:
    m = pat.search(s)
    return int(m.group(1)) if m else default


def infer_er_from_d_s0(d: int, s0: int) -> int:
    """Infer er when filename has no `er=` token: er = round(s0 / d)."""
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
    """Find dataset files and parse (d, s0, er, m) from filename."""
    files = sorted(data_dir.rglob("*.pt")) if recursive else sorted(data_dir.glob("*.pt"))

    items: List[Tuple[int, int, int, int, Path]] = []
    for p in files:
        name = p.name
        d = _parse_int(_RE_D, name, None)
        s0 = _parse_int(_RE_S0, name, None)
        mid = _parse_int(_RE_M, name, None)
        er_raw = _parse_int(_RE_ER, name, None)

        if d is None or s0 is None or mid is None:
            continue

        if er_raw is None:
            er = int(default_er) if default_er is not None else infer_er_from_d_s0(int(d), int(s0))
        else:
            er = int(er_raw)

        items.append((int(d), int(s0), int(er), int(mid), p))

    return items


# =========================
# cov condition / mu adjust
# =========================
@torch.no_grad()
def compute_cov_cond(X: torch.Tensor, eps: float = 1e-12) -> float:
    """Condition number of covariance (centered)."""
    Xc = X - X.mean(0, keepdim=True)
    n = int(Xc.shape[0])
    cov = (Xc.T @ Xc) / float(n)
    s = torch.linalg.svdvals(cov)
    smax = float(s.max().item())
    smin = float(s.min().clamp_min(eps).item())
    return smax / smin


def maybe_adjust_cfg_mu_init(cfg: DagmaWGConfig, cov_cond: float, *, thresh: float) -> DagmaWGConfig:
    """If cov_cond too large, use smaller mu_init."""
    if cov_cond >= float(thresh):
        return replace(cfg, mu_init=1e-2)
    return cfg


# =========================
# printing helpers
# =========================
def _print_one(header: str, m_raw: Dict[str, Any], m_topk: Dict[str, Any]) -> None:
    print(header)
    print(
        f"  RAW : shd={m_raw['shd_structural']} f1={m_raw['f1']:.4g} "
        f"tp={m_raw['tp']} fp={m_raw['fp']} fn={m_raw['fn']} "
        f"pred_und={m_raw['pred_size_und']} reversed={m_raw['reversed']}"
    )
    print(
        f"  TOPK: shd={m_topk['shd_structural']} f1={m_topk['f1']:.4g} "
        f"tp={m_topk['tp']} fp={m_topk['fp']} fn={m_topk['fn']} "
        f"pred_und={m_topk['pred_size_und']} reversed={m_topk['reversed']}"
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
        std[k] = float(np.std(v))
    return mean, std


def _print_mean_std(tag: str, mean: Dict[str, float], std: Dict[str, float]) -> None:
    print(tag)
    for k in sorted(mean.keys()):
        print(f"  {k}: {mean[k]:.4g} ± {std[k]:.4g}")


# =========================
# main runner
# =========================
def run_all_experiments_over_m(
    cfg_noorder: DagmaWGConfig,
    cfg_order: DagmaWGConfig,
    *,
    data_dir: Path,
    out_dir: Path,
    base_seed: int = 0,
    device: Optional[torch.device] = None,
    cov_cond_thresh: float = 1e16,
    adjust_mu_init: bool = False,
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
    z_init_offdiag_G: float = -5.0,
    # mode settings
    only_mode: Optional[str] = None,  # "no_order" / "order" / None(both)
) -> None:
    """
    Layout:
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/run.log
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/m={m}/barrier_A/{metrics.json,result.pt}
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/m={m}/barrier_G/{metrics.json,result.pt}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    items = find_datasets(data_dir, recursive=recursive, default_er=default_er)
    print(f"Found {len(items)} datasets under: {data_dir}")
    if len(items) == 0:
        print("[WARN] No dataset files found. Check data_dir and filename pattern.")
        return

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

    mode_specs_all = [
        ("no_order", cfg_noorder, False),
        ("order", cfg_order, True),
    ]
    if only_mode is not None:
        mode_specs = [t for t in mode_specs_all if t[0] == str(only_mode)]
        if not mode_specs:
            print(f"[WARN] only_mode={only_mode} not recognized; run both modes.")
            mode_specs = mode_specs_all
    else:
        mode_specs = mode_specs_all  # default: no_order then order

    for mode, cfg_base, with_order in mode_specs:
        mode_dir = out_dir / mode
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
                print(
                    f"[CFG_BASE] mu_init={cfg_base.mu_init} mu_cycle={getattr(cfg_base,'mu_cycle',None)} "
                    f"lambda1={cfg_base.lambda1} warm_iter={cfg_base.warm_iter} max_iter={cfg_base.max_iter} lr={cfg_base.lr} "
                    f"| run_barrier_A={run_barrier_A} run_barrier_G={run_barrier_G} z_init_offdiag_G={z_init_offdiag_G}"
                )
                print(f"[MU_ADJUST] adjust_mu_init={adjust_mu_init}  cov_cond_thresh={cov_cond_thresh:.3e}  (if enabled and >= thresh => mu_init=1e-2)")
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

                    cov_cond = compute_cov_cond(X)
                    print(f"[COV_COND] {cov_cond:.6e}")

                    G_true_struct = (W_true.detach().cpu().numpy() != 0)
                    order_O = dataset.get("G_obs", None)
                    order_M = dataset.get("Mask", None)

                    for bkey, bdir in barriers:
                        m_dir = group_dir / f"m={mid}" / bdir
                        m_dir.mkdir(parents=True, exist_ok=True)

                        if bkey == "A":
                            cfg_b = replace(cfg_base, barrier_on="A")
                        else:
                            cfg_b = replace(cfg_base, barrier_on="G", z_init_offdiag=float(z_init_offdiag_G))

                        cfg_run = cfg_b
                        if adjust_mu_init:
                            cfg_run = maybe_adjust_cfg_mu_init(cfg_b, cov_cond, thresh=cov_cond_thresh)

                        print(f"\n[RUN] mode={mode}  m={mid}  barrier_on={bkey}  mu_init={cfg_run.mu_init}  mu_cycle={getattr(cfg_run,'mu_cycle',None)}")

                        set_all_seeds(seed)

                        model = DagmaTorchLinearWGFaithfulFast(
                            int(d), work_device=device, dtype=torch.float64, verbose=cfg_run.verbose
                        )

                        if with_order and (order_O is not None) and (order_M is not None) and float(getattr(cfg_run, "mu_order", 0.0)) != 0.0:
                            A_est = model.fit(X, cfg_run, order_O=order_O, order_M=order_M)
                        else:
                            A_est = model.fit(X, cfg_run, order_O=None, order_M=None)

                        G_hat = (A_est.detach().cpu().numpy() != 0)
                        m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)

                        A_topk = hard_adj_topk_global(A_est, k=int(s0))
                        G_hat_topk = (A_topk.detach().cpu().numpy() != 0)
                        m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)

                        summary_by_barrier[bdir]["m_metrics_raw"].append(m_raw)
                        summary_by_barrier[bdir]["m_metrics_topk"].append(m_topk)

                        metrics_payload = {
                            "d": int(d),
                            "s0": int(s0),
                            "er": int(er),
                            "m": int(mid),
                            "seed": int(seed),
                            "dataset_path": str(dataset_path),
                            "cov_cond": float(cov_cond),
                            "mode": mode,
                            "barrier_on": bkey,
                            "cfg_base": asdict(cfg_base),
                            "cfg_used": asdict(cfg_run),
                            "raw": {k: float(m_raw[k]) for k in m_raw.keys()},
                            "topk": {k: float(m_topk[k]) for k in m_topk.keys()},
                        }
                        with open(m_dir / "metrics.json", "w", encoding="utf-8") as f:
                            json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

                        torch.save(
                            {
                                "d": int(d),
                                "s0": int(s0),
                                "er": int(er),
                                "m": int(mid),
                                "seed": int(seed),
                                "dataset_path": str(dataset_path),
                                "cov_cond": float(cov_cond),
                                "cfg_base": asdict(cfg_base),
                                "cfg_used": asdict(cfg_run),
                                "metrics_raw": m_raw,
                                "metrics_topk": m_topk,
                                "A_est": A_est.detach().cpu(),
                                "A_topk": A_topk.detach().cpu(),
                                "W_est": (model.W_est.detach().cpu() if getattr(model, "W_est", None) is not None else None),
                                "G_est": (model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None),
                            },
                            m_dir / "result.pt",
                        )

                        _print_one(f"[m={mid}/{len(m_list)} | barrier_{bkey}] nnz={int((A_est != 0).sum().item())}", m_raw, m_topk)

                for bkey, bdir in barriers:
                    m_metrics_raw = summary_by_barrier[bdir]["m_metrics_raw"]
                    m_metrics_topk = summary_by_barrier[bdir]["m_metrics_topk"]

                    _, per_key_raw = _stack_metrics(m_metrics_raw)
                    _, per_key_topk = _stack_metrics(m_metrics_topk)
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
                print(f"  log -> {group_log}")
                print(f"  per-m -> {group_dir}/m=*/barrier_*/(metrics.json,result.pt)")
                print(f"  summary -> summary_barrier_*.json")


def _build_default_cfgs() -> Tuple[DagmaWGConfig, DagmaWGConfig]:
    """Defaults close to your config (#6), but warm_iter set to 20000."""
    cfg_noorder = DagmaWGConfig(
        T=5,
        mu_init=10.0,
        mu_factor=0.1,
        s=(1.0, 0.9, 0.8, 0.7, 0.6),
        cov_scale=False,
        cov_scale_mode="mean_diag",
        use_gate=True,
        tau_g=1.0,
        z_diag=-20.0,
        lambda1=1e-2,
        w_threshold=0.1,
        mu_cycle=1.0,
        mu_cycle_factor=0.5,
        cycle_every=2,
        order_dtype="float32",
        tc_backend="auto",
        tc_auto_threshold=64,
        warm_iter=20000,  # <-- changed
        max_iter=10000,
        lr=1e-2,
        verbose=True,
    )

    cfg_order = DagmaWGConfig(
        T=5,
        mu_init=10.0,
        mu_factor=0.1,
        s=(1.0, 0.9, 0.8, 0.7, 0.6),
        cov_scale=False,
        cov_scale_mode="mean_diag",
        use_gate=True,
        tau_g=1.0,
        z_diag=-20.0,
        lambda1=1e-2,
        w_threshold=0.1,
        mu_order=0.1,
        mu_order_factor=0.1,
        order_every=2,
        order_edge_source="G",
        order_or_tau=0.1,
        mu_cycle=1.0,
        mu_cycle_factor=0.5,
        cycle_every=2,
        order_dtype="float32",
        tc_backend="auto",
        tc_auto_threshold=64,
        checkpoint=2000,
        log_order_in_checkpoint=True,
        warm_iter=20000,  # <-- changed
        max_iter=10000,
        lr=1e-2,
        verbose=True,
        order_cache=True,
        order_cache_drop_raw=True,
    )
    return cfg_noorder, cfg_order


def _fmt_float_for_path(x: float) -> str:
    s = f"{float(x):g}"
    return s


def _parse_mu_pairs(mu_pair_args: Optional[List[str]], mu_init: float, mu_cycle: float) -> List[Tuple[float, float]]:
    """
    --mu-pair can be repeated:
      --mu-pair 10,1 --mu-pair 1,10 --mu-pair 0.1,10 ...
    If none provided, fallback to single (mu_init, mu_cycle).
    """
    if not mu_pair_args:
        return [(float(mu_init), float(mu_cycle))]

    pairs: List[Tuple[float, float]] = []
    for s in mu_pair_args:
        if s is None:
            continue
        t = s.strip()
        if not t:
            continue
        parts = [p.strip() for p in t.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Bad --mu-pair '{s}'. Expected format 'mu_init,mu_cycle' like '10,1'.")
        pairs.append((float(parts[0]), float(parts[1])))

    if not pairs:
        pairs = [(float(mu_init), float(mu_cycle))]
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear"),
        help="dataset folder containing *.pt files",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("gaussian_linear_output"), help="output root folder")
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0 ... (default: auto)")
    parser.add_argument("--base-seed", type=int, default=0)

    parser.add_argument("--cov-cond-thresh", type=float, default=1e16)
    parser.add_argument("--adjust-mu-init", action="store_true", help="Enable maybe_adjust_cfg_mu_init (default: off)")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None, help="if set, use this er when filename lacks er=")

    # quick test filters
    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='comma list like "1,2,3,4,5"')

    # barrier options
    parser.add_argument("--only-barrier", type=str, default=None, choices=["A", "G"], help="run only one barrier")
    parser.add_argument("--z-init-offdiag-G", type=float, default=-5.0)

    # mode selection
    parser.add_argument(
        "--only-mode",
        type=str,
        default=None,
        choices=["no_order", "order"],
        help='run only one mode: "no_order" or "order" (default: run both, no_order then order)',
    )

    # hyperparam pairs
    parser.add_argument("--mu-init", type=float, default=10.0, help="Fallback mu_init if --mu-pair not provided")
    parser.add_argument("--mu-cycle", type=float, default=1.0, help="Fallback mu_cycle if --mu-pair not provided")
    parser.add_argument(
        "--mu-pair",
        action="append",
        default=None,
        help='Add one (mu_init,mu_cycle) pair, format "mu_init,mu_cycle". Can repeat.',
    )

    # optional: override order mu_order if you want
    parser.add_argument("--mu-order", type=float, default=None, help="Override mu_order for ORDER config")

    args = parser.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    only_m = None
    if args.only_m:
        only_m = [int(x) for x in args.only_m.split(",") if x.strip()]

    runA = True
    runG = True
    if args.only_barrier == "A":
        runG = False
    if args.only_barrier == "G":
        runA = False

    pairs = _parse_mu_pairs(args.mu_pair, args.mu_init, args.mu_cycle)

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    modes_to_run = [args.only_mode] if args.only_mode is not None else ["no_order", "order"]

    for (mu0, muc) in pairs:
        cfg_noorder, cfg_order = _build_default_cfgs()
        cfg_noorder = replace(cfg_noorder, mu_init=float(mu0), mu_cycle=float(muc))
        cfg_order = replace(cfg_order, mu_init=float(mu0), mu_cycle=float(muc))
        if args.mu_order is not None:
            cfg_order = replace(cfg_order, mu_order=float(args.mu_order))

        exp_name = f"mu_init={_fmt_float_for_path(mu0)}_mu_cycle={_fmt_float_for_path(muc)}"
        exp_dir = out_root / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        for mode in modes_to_run:
            full_log = exp_dir / f"full_{mode}.log"
            with tee_to(full_log):
                print(f"[INFO] data_dir={args.data_dir.resolve()} out_dir={exp_dir} device={device}")
                print(
                    f"[INFO] exp_name={exp_name} mu_init={mu0:g} mu_cycle={muc:g} "
                    f"only_mode={mode} only_m={only_m} only_d={args.only_d} only_s0={args.only_s0} only_er={args.only_er}"
                )
                print(
                    f"[INFO] barriers: runA={runA} runG={runG} z_init_offdiag_G={args.z_init_offdiag_G} "
                    f"adjust_mu_init={bool(args.adjust_mu_init)} cov_cond_thresh={float(args.cov_cond_thresh):.3e}"
                )
                print(f"[INFO] recursive={bool(args.recursive)} default_er={args.default_er}")

                run_all_experiments_over_m(
                    cfg_noorder,
                    cfg_order,
                    data_dir=args.data_dir.resolve(),
                    out_dir=exp_dir,
                    base_seed=int(args.base_seed),
                    device=device,
                    cov_cond_thresh=float(args.cov_cond_thresh),
                    adjust_mu_init=bool(args.adjust_mu_init),
                    recursive=bool(args.recursive),
                    default_er=args.default_er,
                    only_d=args.only_d,
                    only_s0=args.only_s0,
                    only_er=args.only_er,
                    only_m=only_m,
                    run_barrier_A=runA,
                    run_barrier_G=runG,
                    z_init_offdiag_G=float(args.z_init_offdiag_G),
                    only_mode=mode,
                )

            print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()