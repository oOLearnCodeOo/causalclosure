from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, get_args, get_origin

import numpy as np
import torch

# ---------------------------
# Import algorithm + utils
# ---------------------------
from differentiable_order_wg_v2 import DagmaWGConfig, DagmaTorchLinearWGFaithfulFast

try:
    from utils import (
        hard_adj_topk_global,
        eval_dag_metrics_whole,
        sample_node_subset_reverse_zero_targets,
        predicted_reach_violation_rate,
        forbidden_direct_edge_rate,
    )
except Exception:
    from dag_utils import (
        hard_adj_topk_global,
        eval_dag_metrics_whole,
        sample_node_subset_reverse_zero_targets,
        predicted_reach_violation_rate,
        forbidden_direct_edge_rate,
    )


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
# cov condition / auto adjustments
# =========================
@torch.no_grad()
def compute_cov_cond(X: torch.Tensor, eps: float = 1e-12) -> float:
    Xc = X - X.mean(0, keepdim=True)
    n = int(Xc.shape[0])
    cov = (Xc.T @ Xc) / float(n)
    s = torch.linalg.svdvals(cov)
    smax = float(s.max().item())
    smin = float(s.min().clamp_min(eps).item())
    return smax / smin


def maybe_adjust_cfg_mu_pair(
    cfg: DagmaWGConfig,
    *,
    d: int,
    er: int,
    er_thresh: int = 8,
    d_thresh: int = 50,
    new_mu_init: float = 1.0,
    new_mu_cycle: float = 10.0,
) -> DagmaWGConfig:
    if int(er) >= int(er_thresh) and int(d) >= int(d_thresh):
        return replace(cfg, mu_init=float(new_mu_init), mu_cycle=float(new_mu_cycle))
    return cfg


def auto_warm_iter_by_group(
    d: int,
    er: int,
    *,
    d_thresh: int = 40,
    er_thresh: int = 5,
    warm_iter_large: int = 20000,
    warm_iter_small: int = 10000,
) -> int:
    if int(d) >= int(d_thresh) and int(er) >= int(er_thresh):
        return int(warm_iter_large)
    return int(warm_iter_small)


# =========================
# printing helpers
# =========================
def _print_one(header: str, m_raw: Dict[str, Any], m_topk: Dict[str, Any]) -> None:
    print(header)
    print(
        f"  RAW : shd={m_raw['shd_structural']} f1={m_raw['f1']:.4g} "
        f"tp={m_raw['tp']} fp={m_raw['fp']} fn={m_raw['fn']} "
        f"pred_und={m_raw['pred_size_und']} reversed={m_raw['reversed']} "
        f"forbid_dir={m_raw.get('forbidden_direct_edge_rate', float('nan')):.4g} "
        f"forbid_reach={m_raw.get('forbidden_reach_violation', float('nan')):.4g}"
    )
    print(
        f"  TOPK: shd={m_topk['shd_structural']} f1={m_topk['f1']:.4g} "
        f"tp={m_topk['tp']} fp={m_topk['fp']} fn={m_topk['fn']} "
        f"pred_und={m_topk['pred_size_und']} reversed={m_topk['reversed']} "
        f"forbid_dir={m_topk.get('forbidden_direct_edge_rate', float('nan')):.4g} "
        f"forbid_reach={m_topk.get('forbidden_reach_violation', float('nan')):.4g}"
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


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to load JSON: {path} ({e})")
        return None


def _collect_group_metrics_from_disk(
    group_dir: Path,
    m_list: Sequence[Tuple[int, Path]],
    bdir: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
    raw_list: List[Dict[str, Any]] = []
    topk_list: List[Dict[str, Any]] = []
    missing_m: List[int] = []

    for mid, _ in m_list:
        metrics_path = group_dir / f"m={mid}" / bdir / "metrics.json"
        if not metrics_path.exists():
            missing_m.append(int(mid))
            continue

        payload = _load_json_file(metrics_path)
        if payload is None or ("raw" not in payload) or ("topk" not in payload):
            missing_m.append(int(mid))
            continue

        try:
            raw_list.append({k: float(v) for k, v in payload["raw"].items()})
            topk_list.append({k: float(v) for k, v in payload["topk"].items()})
        except Exception as e:
            print(f"[WARN] Bad metrics payload in {metrics_path}: {e}")
            missing_m.append(int(mid))

    return raw_list, topk_list, missing_m


def _should_run_after_start(
    d: int,
    s0: int,
    mid: int,
    *,
    start_d: Optional[int],
    start_s0: Optional[int],
    start_m: Optional[int],
    start_inclusive: bool,
) -> bool:
    start_enabled = (start_d is not None) or (start_s0 is not None) or (start_m is not None)
    if not start_enabled:
        return True
    if (start_d is None) or (start_s0 is None) or (start_m is None):
        raise ValueError("start_d/start_s0/start_m must either all be set or all be None")

    cur_group = (int(d), int(s0))
    start_group = (int(start_d), int(start_s0))

    if cur_group > start_group:
        return True
    if cur_group < start_group:
        return False

    if bool(start_inclusive):
        return int(mid) >= int(start_m)
    return int(mid) > int(start_m)


# =========================
# cfg helpers
# =========================
def parse_float_list(s: Union[str, float, int]) -> Union[float, List[float]]:
    if isinstance(s, (float, int)):
        return float(s)
    ss = str(s).strip()
    if "," in ss:
        vals = [float(x) for x in ss.split(",") if x.strip()]
        return vals
    return float(ss)


def _load_json_overrides(maybe_path_or_json: Optional[str]) -> Dict[str, Any]:
    if not maybe_path_or_json:
        return {}
    s = str(maybe_path_or_json).strip()
    p = Path(s)
    if p.exists() and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(s)


def _parse_kv_overrides(kv_list: Optional[List[str]]) -> Dict[str, Any]:
    if not kv_list:
        return {}
    out: Dict[str, Any] = {}
    for item in kv_list:
        if not item:
            continue
        t = item.strip()
        if not t:
            continue
        if "=" not in t:
            raise ValueError(f"Bad --cfg '{item}'. Expected key=value.")
        k, v = t.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            raise ValueError(f"Bad --cfg '{item}'. Empty key.")
        try:
            out[k] = ast.literal_eval(v)
        except Exception:
            lv = v.lower()
            if lv in ("true", "t", "yes", "y", "1"):
                out[k] = True
            elif lv in ("false", "f", "no", "n", "0"):
                out[k] = False
            elif lv in ("none", "null"):
                out[k] = None
            else:
                out[k] = v
    return out


def _coerce_to_field_type(val: Any, ftype: Any) -> Any:
    origin = get_origin(ftype)
    args = get_args(ftype)

    if origin is Union and args:
        if val is None:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_to_field_type(val, non_none[0])
        return val

    if origin in (list, List):
        if isinstance(val, tuple):
            return list(val)
        return list(val) if not isinstance(val, list) else val

    if origin in (tuple, Tuple):
        return tuple(val) if not isinstance(val, tuple) else val

    if ftype is bool:
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "y", "t")
        return bool(val)
    if ftype is int:
        return int(val)
    if ftype is float:
        return float(val)
    if ftype is str:
        return str(val)

    return val


def apply_cfg_overrides(cfg: DagmaWGConfig, overrides: Dict[str, Any]) -> DagmaWGConfig:
    if not overrides:
        return cfg

    f_map = {f.name: f.type for f in fields(cfg)}
    bad = [k for k in overrides.keys() if k not in f_map]
    if bad:
        raise KeyError(f"Unknown config keys: {bad}. Valid keys: {sorted(f_map.keys())}")

    casted: Dict[str, Any] = {}
    for k, v in overrides.items():
        if k == "s" and isinstance(v, str):
            casted[k] = parse_float_list(v)
        elif k == "s" and isinstance(v, tuple):
            casted[k] = [float(x) for x in v]
        else:
            casted[k] = _coerce_to_field_type(v, f_map[k])
    return replace(cfg, **casted)


def _replace_existing_fields(cfg: DagmaWGConfig, **kwargs: Any) -> DagmaWGConfig:
    valid = {f.name for f in fields(cfg)}
    use = {k: v for k, v in kwargs.items() if k in valid}
    if not use:
        return cfg
    return replace(cfg, **use)


def _fmt_float_for_path(x: float) -> str:
    return f"{float(x):g}"


def _parse_float_values(args_list: Optional[List[str]], fallback: Optional[List[float]] = None) -> List[float]:
    vals: List[float] = []
    if args_list:
        for s in args_list:
            if s is None:
                continue
            for part in str(s).split(","):
                t = part.strip()
                if t:
                    vals.append(float(t))
    if vals:
        return vals
    return list(fallback) if fallback is not None else []


def _parse_mu_pairs(mu_pair_args: Optional[List[str]], mu_init: float, mu_cycle: float) -> List[Tuple[float, float]]:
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
            raise ValueError(f"Bad --mu-pair '{s}'. Expected format 'mu_init,mu_cycle'.")
        pairs.append((float(parts[0]), float(parts[1])))

    if not pairs:
        pairs = [(float(mu_init), float(mu_cycle))]
    return pairs


# =========================
# default cfg
# =========================
def _build_default_cfg() -> DagmaWGConfig:
    valid = {f.name for f in fields(DagmaWGConfig)}

    common = dict(
        T=5,
        mu_init=10.0,
        mu_factor=0.1,
        s=(1.0, 0.9, 0.8, 0.7, 0.6),

        barrier_on="A",

        cov_scale=False,
        cov_scale_mode="mean_diag",

        warm_iter=10000,
        max_iter=10000,
        lr=1e-2,
        checkpoint=2000,
        tol=1e-6,

        lambda1=1e-2,
        w_threshold=0.1,

        use_gate=True,
        tau_g=1.0,
        z_diag=-20.0,
        z_init_offdiag=-5.0,

        mu_order=0.1,
        mu_order_factor=0.1,
        order_every=2,
        order_edge_source="G",
        order_or_tau=0.1,
        order_loss_mode="softplus_logp",
        order_eps_bce=1e-3,
        order_balance=False,
        order_cache=True,
        order_cache_drop_raw=True,

        order_pos_backend="semiring",
        order_neg_backend="semiring",

        mu_cycle=1.0,
        mu_cycle_factor=0.5,
        cycle_every=2,
        cycle_backend="semiring",

        hard_forbid_direct_from_order=True,
        lambda_couple=0.0,

        normal_max_power=0,
        normal_clip_max=10.0,

        order_dtype="float32",
        tc_backend="auto",
        tc_auto_threshold=64,
        log_order_in_checkpoint=True,
        verbose=True,
    )

    return DagmaWGConfig(**{k: v for k, v in common.items() if k in valid})


# =========================
# main runner
# =========================
def run_all_experiments_over_m(
    cfg_base: DagmaWGConfig,
    *,
    order_value: float,
    data_dir: Path,
    out_dir: Path,
    base_seed: int = 0,
    device: Optional[torch.device] = None,
    adjust_mu_init: bool = False,
    adjust_er_thresh: int = 8,
    adjust_d_thresh: int = 50,
    adjust_mu_init_value: float = 1.0,
    adjust_mu_cycle_value: float = 10.0,
    recursive: bool = False,
    default_er: Optional[int] = None,
    only_d: Optional[int] = None,
    only_s0: Optional[int] = None,
    only_er: Optional[int] = None,
    only_m: Optional[List[int]] = None,
    start_d: Optional[int] = None,
    start_s0: Optional[int] = None,
    start_m: Optional[int] = None,
    start_inclusive: bool = False,
    skip_existing: bool = False,
    run_barrier_A: bool = True,
    run_barrier_G: bool = True,
    z_init_offdiag_G_override: Optional[float] = None,
    auto_warm_iter: bool = True,
    warm_iter_d_thresh: int = 40,
    warm_iter_er_thresh: int = 5,
    warm_iter_large: int = 20000,
    warm_iter_small: int = 10000,
    include_incomparable: bool = False,
    exact_k: bool = False,
    order_seed_offset: int = 12345,
) -> None:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    start_enabled = (start_d is not None) or (start_s0 is not None) or (start_m is not None)
    if start_enabled and ((start_d is None) or (start_s0 is None) or (start_m is None)):
        raise ValueError("--start-d, --start-s0, --start-m must be provided together")

    items = find_datasets(data_dir, recursive=recursive, default_er=default_er)
    print(f"Found {len(items)} datasets under: {data_dir}")
    if len(items) == 0:
        print("[WARN] No dataset files found.")
        return

    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    only_m_set = set(map(int, only_m)) if only_m is not None else None
    for d, s0, er, mid, p in items:
        if (only_d is not None) and (int(d) != int(only_d)):
            continue
        if (only_s0 is not None) and (int(s0) != int(only_s0)):
            continue
        if (only_er is not None) and (int(er) != int(only_er)):
            continue
        if (only_m_set is not None) and (int(mid) not in only_m_set):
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

    order_dir = out_dir / f"order={_fmt_float_for_path(order_value)}"
    order_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"ORDER = {order_value:g}  |  output -> {order_dir}")
    print("=" * 80)

    for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        if start_enabled and (int(d), int(s0)) < (int(start_d), int(start_s0)):
            continue

        run_list: List[Tuple[int, Path]] = [
            (mid, p)
            for (mid, p) in m_list
            if _should_run_after_start(
                int(d),
                int(s0),
                int(mid),
                start_d=start_d,
                start_s0=start_s0,
                start_m=start_m,
                start_inclusive=bool(start_inclusive),
            )
        ]

        if len(run_list) == 0:
            continue

        cfg_group = cfg_base
        if auto_warm_iter:
            cfg_group = _replace_existing_fields(
                cfg_group,
                warm_iter=int(
                    auto_warm_iter_by_group(
                        int(d),
                        int(er),
                        d_thresh=int(warm_iter_d_thresh),
                        er_thresh=int(warm_iter_er_thresh),
                        warm_iter_large=int(warm_iter_large),
                        warm_iter_small=int(warm_iter_small),
                    )
                ),
            )

        group_dir = order_dir / f"d{d}_s0{s0}_er{er}_result"
        group_dir.mkdir(parents=True, exist_ok=True)
        group_log = group_dir / "run.log"

        with tee_to(group_log):
            print("\n" + "-" * 80)
            print(
                f"[GROUP] order={order_value:g} d={d} s0={s0} er={er} "
                f"(#datasets total_m={len(m_list)} run_now={len(run_list)})"
            )
            print(f"[GROUP_LOG] -> {group_log}")
            print(
                f"[CFG_BASE] mu_init={cfg_group.mu_init} mu_cycle={cfg_group.mu_cycle} "
                f"mu_order={cfg_group.mu_order} warm_iter={cfg_group.warm_iter} "
                f"max_iter={cfg_group.max_iter} lr={cfg_group.lr} "
                f"| run_barrier_A={run_barrier_A} run_barrier_G={run_barrier_G} "
                f"z_init_offdiag_G_override={z_init_offdiag_G_override}"
            )
            print(
                "[MU_ADJUST] "
                f"adjust_mu_pair_by_group={adjust_mu_init}  "
                f"rule=(er>={int(adjust_er_thresh)} and d>={int(adjust_d_thresh)} => "
                f"mu_init={float(adjust_mu_init_value):g}, mu_cycle={float(adjust_mu_cycle_value):g})"
            )
            print(
                "[WARM_ITER] "
                f"auto={auto_warm_iter} resolved={cfg_group.warm_iter} "
                f"rule=(d>={int(warm_iter_d_thresh)} and er>={int(warm_iter_er_thresh)} -> {int(warm_iter_large)} else {int(warm_iter_small)})"
            )
            print(
                "[ORDER_GEN] "
                f"p_node={order_value:g} include_incomparable={bool(include_incomparable)} "
                f"exact_k={bool(exact_k)} order_seed_offset={int(order_seed_offset)}"
            )
            print(
                "[RESUME] "
                f"start_enabled={start_enabled} start_d={start_d} start_s0={start_s0} start_m={start_m} "
                f"start_inclusive={bool(start_inclusive)} skip_existing={bool(skip_existing)}"
            )
            print("[CFG_GROUP_JSON] " + json.dumps(_to_jsonable(asdict(cfg_group)), ensure_ascii=False))
            print("-" * 80)

            for idx, (mid, dataset_path) in enumerate(run_list, start=1):
                planned_barriers: List[Tuple[str, str, Path, Path, Path, bool]] = []
                for bkey, bdir in barriers:
                    m_dir = group_dir / f"m={mid}" / bdir
                    metrics_path = m_dir / "metrics.json"
                    result_path = m_dir / "result.pt"
                    already_done = metrics_path.exists() and result_path.exists()
                    planned_barriers.append((bkey, bdir, m_dir, metrics_path, result_path, already_done))

                pending_barriers = [x for x in planned_barriers if not (skip_existing and x[5])]

                if len(pending_barriers) == 0:
                    print("\n" + "." * 80)
                    print(f"[SKIP] m={mid} all requested barriers already exist -> {dataset_path.name}")
                    print("." * 80)
                    continue

                seed = int(base_seed + 1000 * mid + 10 * d + s0)
                print("\n" + "." * 80)
                print(f"[DATA] m={mid} seed={seed} path={dataset_path.name} run_idx={idx}/{len(run_list)}")
                print("." * 80)

                dataset = torch.load(dataset_path, map_location=device)
                W_true = dataset["W_true"].to(device)
                X = dataset["X"].to(device)

                dataset_seed = int(dataset.get("seed", seed))
                cov_cond = compute_cov_cond(X)
                print(f"[COV_COND] {cov_cond:.6e}")

                G_true_struct = (W_true.detach().cpu().numpy() != 0)

                rng = np.random.default_rng(int(dataset_seed) + int(order_seed_offset))
                out = sample_node_subset_reverse_zero_targets(
                    W_true=W_true.detach().cpu().numpy(),
                    p_node=float(order_value),
                    include_incomparable=bool(include_incomparable),
                    rng=rng,
                    exact_k=bool(exact_k),
                    device=device,
                    dtype=torch.float32,
                )

                if isinstance(out, tuple) and len(out) >= 6:
                    order_O, order_M, _, _, _, ord_stats = out
                elif isinstance(out, tuple) and len(out) == 5:
                    order_O, order_M, _, _, reach_true = out
                    ord_stats = {}
                else:
                    raise RuntimeError("Unexpected return format from sample_node_subset_reverse_zero_targets")

                print(f"[ORDER_STATS] {json.dumps(_to_jsonable(ord_stats), ensure_ascii=False)}")

                for bkey, bdir, m_dir, metrics_path, result_path, already_done in planned_barriers:
                    m_dir.mkdir(parents=True, exist_ok=True)

                    if skip_existing and already_done:
                        print(f"[SKIP] m={mid} barrier_on={bkey} existing -> {m_dir}")
                        continue

                    if bkey == "A":
                        cfg_b = _replace_existing_fields(cfg_group, barrier_on="A")
                    else:
                        cfg_b = _replace_existing_fields(cfg_group, barrier_on="G")
                        if z_init_offdiag_G_override is not None:
                            cfg_b = _replace_existing_fields(cfg_b, z_init_offdiag=float(z_init_offdiag_G_override))

                    cfg_run = cfg_b
                    if adjust_mu_init:
                        cfg_run = maybe_adjust_cfg_mu_pair(
                            cfg_b,
                            d=int(d),
                            er=int(er),
                            er_thresh=int(adjust_er_thresh),
                            d_thresh=int(adjust_d_thresh),
                            new_mu_init=float(adjust_mu_init_value),
                            new_mu_cycle=float(adjust_mu_cycle_value),
                        )

                    print(
                        f"\n[RUN] order={order_value:g} m={mid} barrier_on={bkey} "
                        f"mu_init={cfg_run.mu_init} mu_cycle={cfg_run.mu_cycle} "
                        f"mu_order={cfg_run.mu_order} warm_iter={cfg_run.warm_iter}"
                    )

                    set_all_seeds(seed)

                    model = DagmaTorchLinearWGFaithfulFast(
                        int(d), work_device=device, dtype=torch.float64, verbose=cfg_run.verbose
                    )

                    A_est = model.fit(
                        X,
                        cfg_run,
                        return_device=torch.device("cpu"),
                        order_O=order_O,
                        order_M=order_M,
                    )

                    A_abs = A_est.abs().cpu().numpy()
                    G_hat = (A_abs > float(cfg_run.w_threshold))
                    np.fill_diagonal(G_hat, False)

                    m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)
                    m_raw["forbidden_direct_edge_rate"] = forbidden_direct_edge_rate(
                        A_abs, order_M, threshold=float(cfg_run.w_threshold)
                    )
                    m_raw["forbidden_reach_violation"] = predicted_reach_violation_rate(
                        A_abs, order_M, threshold=float(cfg_run.w_threshold)
                    )

                    A_topk = hard_adj_topk_global(A_est, k=int(s0))
                    A_topk_abs = A_topk.abs().cpu().numpy()
                    G_hat_topk = (A_topk_abs > 0.0)
                    np.fill_diagonal(G_hat_topk, False)

                    m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)
                    m_topk["forbidden_direct_edge_rate"] = forbidden_direct_edge_rate(
                        A_topk_abs, order_M, threshold=0.0
                    )
                    m_topk["forbidden_reach_violation"] = predicted_reach_violation_rate(
                        A_topk_abs, order_M, threshold=0.0
                    )

                    metrics_payload = {
                        "d": int(d),
                        "s0": int(s0),
                        "er": int(er),
                        "m": int(mid),
                        "seed": int(seed),
                        "dataset_seed": int(dataset_seed),
                        "dataset_path": str(dataset_path),
                        "cov_cond": float(cov_cond),
                        "order_value": float(order_value),
                        "include_incomparable": bool(include_incomparable),
                        "exact_k": bool(exact_k),
                        "order_seed_offset": int(order_seed_offset),
                        "ord_stats": _to_jsonable(ord_stats),
                        "barrier_on": bkey,
                        "cfg_base": _to_jsonable(asdict(cfg_group)),
                        "cfg_used": _to_jsonable(asdict(cfg_run)),
                        "raw": {k: float(m_raw[k]) for k in m_raw.keys()},
                        "topk": {k: float(m_topk[k]) for k in m_topk.keys()},
                    }
                    with open(metrics_path, "w", encoding="utf-8") as f:
                        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

                    torch.save(
                        {
                            "d": int(d),
                            "s0": int(s0),
                            "er": int(er),
                            "m": int(mid),
                            "seed": int(seed),
                            "dataset_seed": int(dataset_seed),
                            "dataset_path": str(dataset_path),
                            "cov_cond": float(cov_cond),
                            "order_value": float(order_value),
                            "include_incomparable": bool(include_incomparable),
                            "exact_k": bool(exact_k),
                            "order_seed_offset": int(order_seed_offset),
                            "ord_stats": _to_jsonable(ord_stats),
                            "cfg_base": _to_jsonable(asdict(cfg_group)),
                            "cfg_used": _to_jsonable(asdict(cfg_run)),
                            "metrics_raw": m_raw,
                            "metrics_topk": m_topk,
                            "A_est": A_est.detach().cpu(),
                            "A_topk": A_topk.detach().cpu(),
                            "W_est": (model.W_est.detach().cpu() if getattr(model, "W_est", None) is not None else None),
                            "G_est": (model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None),
                            "order_O": order_O.detach().cpu(),
                            "order_M": order_M.detach().cpu(),
                        },
                        result_path,
                    )

                    _print_one(
                        f"[m={mid} | run_idx={idx}/{len(run_list)} | barrier_{bkey}] nnz={int((A_est != 0).sum().item())}",
                        m_raw,
                        m_topk,
                    )

            for bkey, bdir in barriers:
                m_metrics_raw, m_metrics_topk, missing_m = _collect_group_metrics_from_disk(group_dir, m_list, bdir)

                if len(m_metrics_raw) == 0 or len(m_metrics_topk) == 0:
                    print(f"[WARN] No usable metrics found on disk for {group_dir / bdir}; skip summary writing.")
                    continue

                _, per_key_raw = _stack_metrics(m_metrics_raw)
                _, per_key_topk = _stack_metrics(m_metrics_topk)
                mean_raw, std_raw = _mean_std(per_key_raw)
                mean_topk, std_topk = _mean_std(per_key_topk)

                summary = {
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "order_value": float(order_value),
                    "num_m_expected": int(len(m_list)),
                    "num_m_found": int(len(m_metrics_raw)),
                    "missing_m": [int(x) for x in missing_m],
                    "barrier_on": bkey,
                    "raw_mean": mean_raw,
                    "raw_std": std_raw,
                    "topk_mean": mean_topk,
                    "topk_std": std_topk,
                }
                with open(group_dir / f"summary_{bdir}.json", "w", encoding="utf-8") as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)

                print(
                    f"[SUMMARY_STATUS] {bdir}: found={len(m_metrics_raw)}/{len(m_list)} "
                    f"missing_m={missing_m if missing_m else '[]'}"
                )
                _print_mean_std(f"[{bdir.upper()} RAW] mean/std over available m", mean_raw, std_raw)
                _print_mean_std(f"[{bdir.upper()} TOPK] mean/std over available m", mean_topk, std_topk)

            print(f"\nSaved group dir: {group_dir}")
            print(f"  log -> {group_log}")
            print(f"  per-m -> {group_dir}/m=*/barrier_*/(metrics.json,result.pt)")
            print(f"  summary -> summary_barrier_*.json")


# =========================
# main
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Order-only Gaussian linear runner based on differentiable_order_wg_v2. "
            "Uses semiring for both order and cycle by default."
        )
    )

    parser.add_argument("--cfg-json", type=str, default=None, help="JSON file path or inline JSON dict for config overrides")
    parser.add_argument("--cfg", action="append", default=None, help="Override config: key=value (repeatable)")

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear"),
        help="dataset folder containing *.pt files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_output"),
        help="output root folder",
    )
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0 ... (default: auto)")
    parser.add_argument("--base-seed", type=int, default=0)

    parser.add_argument(
        "--adjust-mu-init",
        action="store_true",
        help="Enable automatic (mu_init, mu_cycle) switch by group difficulty.",
    )
    parser.add_argument("--adjust-mu-init-value", type=float, default=1.0)
    parser.add_argument("--adjust-mu-cycle-value", type=float, default=10.0)
    parser.add_argument("--adjust-er-thresh", type=int, default=8)
    parser.add_argument("--adjust-d-thresh", type=int, default=50)

    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None)

    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='comma list like "1,2,3,4,5"')

    parser.add_argument("--start-d", type=int, default=None)
    parser.add_argument("--start-s0", type=int, default=None)
    parser.add_argument("--start-m", type=int, default=None)
    parser.add_argument("--start-inclusive", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")

    parser.add_argument("--only-barrier", type=str, default=None, choices=["A", "G"])
    parser.add_argument("--z-init-offdiag-G", type=float, default=None)

    parser.add_argument("--mu-init", type=float, default=10.0)
    parser.add_argument("--mu-cycle", type=float, default=1.0)
    parser.add_argument(
        "--mu-pair",
        action="append",
        default=None,
        help='Add one (mu_init,mu_cycle) pair, format "mu_init,mu_cycle". Can repeat.',
    )
    parser.add_argument("--mu-order", type=float, default=0.1)

    parser.add_argument(
        "--order",
        action="append",
        required=True,
        help='Order sampling rate(s). Supports repeated use or comma list, e.g. --order 0.1 --order 0.5,0.9',
    )
    parser.add_argument("--include-incomparable", action="store_true", help="Also supervise incomparable selected pairs as both directions zero")
    parser.add_argument("--exact-k", action="store_true", help="Use exact number of selected nodes based on p_node * d")
    parser.add_argument("--order-seed-offset", type=int, default=12345)

    parser.add_argument("--warm-iter", type=int, default=None)
    parser.add_argument("--warm-iter-d-thresh", type=int, default=40)
    parser.add_argument("--warm-iter-er-thresh", type=int, default=5)
    parser.add_argument("--warm-iter-large", type=int, default=20000)
    parser.add_argument("--warm-iter-small", type=int, default=10000)

    args = parser.parse_args()

    start_flags = [args.start_d is not None, args.start_s0 is not None, args.start_m is not None]
    if any(start_flags) and not all(start_flags):
        parser.error("--start-d, --start-s0, --start-m must be provided together")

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

    pairs = _parse_mu_pairs(args.mu_pair, args.mu_init, args.mu_cycle)
    order_values = _parse_float_values(args.order)
    if len(order_values) == 0:
        parser.error("At least one --order value is required")

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    overrides: Dict[str, Any] = {}
    overrides.update(_load_json_overrides(args.cfg_json))
    overrides.update(_parse_kv_overrides(args.cfg))

    auto_warm_iter = not ((args.warm_iter is not None) or ("warm_iter" in overrides))

    for (mu0, muc) in pairs:
        cfg_base = _build_default_cfg()
        cfg_base = _replace_existing_fields(
            cfg_base,
            mu_init=float(mu0),
            mu_cycle=float(muc),
            mu_order=float(args.mu_order),
        )
        if args.warm_iter is not None:
            cfg_base = _replace_existing_fields(cfg_base, warm_iter=int(args.warm_iter))

        cfg_base = apply_cfg_overrides(cfg_base, overrides)

        exp_name = f"mu_init={_fmt_float_for_path(mu0)}_mu_cycle={_fmt_float_for_path(muc)}"
        exp_dir = out_root / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        for order_value in order_values:
            full_log = exp_dir / f"full_order={_fmt_float_for_path(order_value)}.log"
            with tee_to(full_log):
                print(f"[INFO] data_dir={args.data_dir.resolve()} out_dir={exp_dir} device={device}")
                print(
                    f"[INFO] exp_name={exp_name} order={order_value:g} "
                    f"mu_init={mu0:g} mu_cycle={muc:g} mu_order={cfg_base.mu_order:g} "
                    f"only_m={only_m} only_d={args.only_d} only_s0={args.only_s0} only_er={args.only_er}"
                )
                print(
                    f"[INFO] barriers: runA={runA} runG={runG} z_init_offdiag_G_override={args.z_init_offdiag_G} "
                    f"auto_mu_pair_switch={bool(args.adjust_mu_init)} "
                    f"switch_rule=(er>={int(args.adjust_er_thresh)} and d>={int(args.adjust_d_thresh)} "
                    f"-> mu_init={float(args.adjust_mu_init_value):g}, mu_cycle={float(args.adjust_mu_cycle_value):g})"
                )
                print(
                    "[INFO] order generation: "
                    f"p_node={order_value:g} include_incomparable={bool(args.include_incomparable)} "
                    f"exact_k={bool(args.exact_k)} order_seed_offset={int(args.order_seed_offset)}"
                )
                print(
                    f"[INFO] resume: start_d={args.start_d} start_s0={args.start_s0} start_m={args.start_m} "
                    f"start_inclusive={bool(args.start_inclusive)} skip_existing={bool(args.skip_existing)}"
                )
                print(f"[INFO] recursive={bool(args.recursive)} default_er={args.default_er}")
                print(
                    "[INFO] auto_warm_iter: "
                    f"enabled={auto_warm_iter} "
                    f"rule=(d>={int(args.warm_iter_d_thresh)} and er>={int(args.warm_iter_er_thresh)} "
                    f"-> {int(args.warm_iter_large)} else {int(args.warm_iter_small)})"
                )
                print(f"[INFO] cfg_base JSON: {json.dumps(_to_jsonable(asdict(cfg_base)), ensure_ascii=False)}")

                run_all_experiments_over_m(
                    cfg_base,
                    order_value=float(order_value),
                    data_dir=args.data_dir.resolve(),
                    out_dir=exp_dir,
                    base_seed=int(args.base_seed),
                    device=device,
                    adjust_mu_init=bool(args.adjust_mu_init),
                    adjust_er_thresh=int(args.adjust_er_thresh),
                    adjust_d_thresh=int(args.adjust_d_thresh),
                    adjust_mu_init_value=float(args.adjust_mu_init_value),
                    adjust_mu_cycle_value=float(args.adjust_mu_cycle_value),
                    recursive=bool(args.recursive),
                    default_er=args.default_er,
                    only_d=args.only_d,
                    only_s0=args.only_s0,
                    only_er=args.only_er,
                    only_m=only_m,
                    start_d=args.start_d,
                    start_s0=args.start_s0,
                    start_m=args.start_m,
                    start_inclusive=bool(args.start_inclusive),
                    skip_existing=bool(args.skip_existing),
                    run_barrier_A=runA,
                    run_barrier_G=runG,
                    z_init_offdiag_G_override=args.z_init_offdiag_G,
                    auto_warm_iter=auto_warm_iter,
                    warm_iter_d_thresh=int(args.warm_iter_d_thresh),
                    warm_iter_er_thresh=int(args.warm_iter_er_thresh),
                    warm_iter_large=int(args.warm_iter_large),
                    warm_iter_small=int(args.warm_iter_small),
                    include_incomparable=bool(args.include_incomparable),
                    exact_k=bool(args.exact_k),
                    order_seed_offset=int(args.order_seed_offset),
                )

            print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()