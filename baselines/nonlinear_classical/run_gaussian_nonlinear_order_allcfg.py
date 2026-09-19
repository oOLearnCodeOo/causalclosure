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

from differentiable_nonlinear_classical_hardorder import (
    DagmaNonlinearWGConfig,
    DagmaTorchNonlinearWGOrderCycle,
)

try:
    from utils import (
        hard_adj_topk_global,
        eval_dag_metrics_whole,
        sample_node_subset_reverse_zero_targets,
        predicted_reach_violation_rate,
        forbidden_direct_edge_rate,
    )
except Exception:
    try:
        from dag_utils import (
            hard_adj_topk_global,
            eval_dag_metrics_whole,
            sample_node_subset_reverse_zero_targets,
            predicted_reach_violation_rate,
            forbidden_direct_edge_rate,
        )
    except Exception as e:
        raise ImportError(
            "Cannot import helpers from utils.py / dag_utils.py. "
            "Need: hard_adj_topk_global, eval_dag_metrics_whole, "
            "sample_node_subset_reverse_zero_targets, predicted_reach_violation_rate, "
            "forbidden_direct_edge_rate."
        ) from e


# =============================================================================
# Path defaults
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DEFAULT_DATA_DIR = PROJECT_DIR / "Reachability_Continuous" / "data_experiment" / "gauss_nonlinear"
DEFAULT_OUT_DIR = SCRIPT_DIR / "gaussian_nonlinear_output_dagma_compat_hardorder"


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
# dataset discovery
# =============================================================================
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


# =============================================================================
# cov condition / group resume helpers
# =============================================================================
@torch.no_grad()
def compute_cov_cond(X: torch.Tensor, eps: float = 1e-12) -> float:
    Xc = X - X.mean(0, keepdim=True)
    n = int(Xc.shape[0])
    cov = (Xc.T @ Xc) / float(n)
    s = torch.linalg.svdvals(cov)
    smax = float(s.max().item())
    smin = float(s.min().clamp_min(eps).item())
    return smax / smin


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


# =============================================================================
# printing helpers
# =============================================================================
def _print_one(header: str, m_raw: Dict[str, Any], m_topk: Dict[str, Any]) -> None:
    print(header)
    if "shd_directed_edgewise" in m_raw:
        print(
            f"  RAW : pair_shd={m_raw['shd_structural']:.0f} f1={m_raw['f1']:.4g} "
            f"dir_shd={m_raw['shd_directed_edgewise']:.0f} f1_dir={m_raw['f1_dir']:.4g} "
            f"pred_dir={m_raw['pred_size_dir']:.0f} "
            f"forbid_dir={m_raw.get('forbidden_direct_edge_rate', float('nan')):.4g} "
            f"forbid_reach={m_raw.get('forbidden_reach_violation', float('nan')):.4g}"
        )
        print(
            f"  TOPK: pair_shd={m_topk['shd_structural']:.0f} f1={m_topk['f1']:.4g} "
            f"dir_shd={m_topk['shd_directed_edgewise']:.0f} f1_dir={m_topk['f1_dir']:.4g} "
            f"pred_dir={m_topk['pred_size_dir']:.0f} "
            f"forbid_dir={m_topk.get('forbidden_direct_edge_rate', float('nan')):.4g} "
            f"forbid_reach={m_topk.get('forbidden_reach_violation', float('nan')):.4g}"
        )
        return

    print(
        f"  RAW : shd={m_raw['shd_structural']} f1={m_raw['f1']:.4g} "
        f"tp={m_raw['tp']} fp={m_raw['fp']} fn={m_raw['fn']} "
        f"pred_und={m_raw.get('pred_size_und', 0)} reversed={m_raw.get('reversed', 0)} "
        f"forbid_dir={m_raw.get('forbidden_direct_edge_rate', float('nan')):.4g} "
        f"forbid_reach={m_raw.get('forbidden_reach_violation', float('nan')):.4g}"
    )
    print(
        f"  TOPK: shd={m_topk['shd_structural']} f1={m_topk['f1']:.4g} "
        f"tp={m_topk['tp']} fp={m_topk['fp']} fn={m_topk['fn']} "
        f"pred_und={m_topk.get('pred_size_und', 0)} reversed={m_topk.get('reversed', 0)} "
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
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
    raw_list: List[Dict[str, Any]] = []
    topk_list: List[Dict[str, Any]] = []
    missing_m: List[int] = []

    for mid, _ in m_list:
        metrics_path = group_dir / f"m={mid}" / "metrics.json"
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


# =============================================================================
# cfg helpers
# =============================================================================
def parse_float_list(s: Union[str, float, int]) -> Union[float, List[float]]:
    if isinstance(s, (float, int)):
        return float(s)
    ss = str(s).strip()
    if "," in ss:
        vals = [float(x) for x in ss.split(",") if x.strip()]
        return vals
    return float(ss)


def auto_hidden_by_d(d: int, hidden_override: Optional[int]) -> int:
    if hidden_override is not None:
        return int(hidden_override)
    d = int(d)
    if d <= 30:
        return 10
    if 40 <= d <= 100:
        return 20
    return 20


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


def apply_cfg_overrides(cfg: DagmaNonlinearWGConfig, overrides: Dict[str, Any]) -> DagmaNonlinearWGConfig:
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


# =============================================================================
# core runner
# =============================================================================
def run_all_experiments_over_m(
    cfg_base: DagmaNonlinearWGConfig,
    *,
    order_value: float,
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
    # resume
    start_d: Optional[int] = None,
    start_s0: Optional[int] = None,
    start_m: Optional[int] = None,
    start_inclusive: bool = False,
    skip_existing: bool = False,
    # hidden schedule override
    hidden_override: Optional[int] = None,
    # order generation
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

        hidden_d = auto_hidden_by_d(int(d), hidden_override)
        cfg_group = replace(cfg_base, hidden=int(hidden_d))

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
                f"[CFG_BASE] mu_init={cfg_group.mu_init} mu_order={cfg_group.mu_order} "
                f"mu_cycle={cfg_group.mu_cycle} warm_iter={cfg_group.warm_iter} "
                f"max_iter={cfg_group.max_iter} lr={cfg_group.lr} hidden={cfg_group.hidden} "
                f"barrier_on={cfg_group.barrier_on} hard_forbid={cfg_group.hard_forbid_direct_from_order}"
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
                m_dir = group_dir / f"m={mid}"
                metrics_path = m_dir / "metrics.json"
                result_path = m_dir / "result.pt"
                already_done = metrics_path.exists() and result_path.exists()

                if skip_existing and already_done:
                    print("\n" + "." * 80)
                    print(f"[SKIP] m={mid} existing -> {dataset_path.name}")
                    print("." * 80)
                    continue

                seed = int(base_seed + 1000 * mid + 10 * int(d) + int(s0))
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
                    order_O, order_M, _, _, _ = out
                    ord_stats = {}
                else:
                    raise RuntimeError("Unexpected return format from sample_node_subset_reverse_zero_targets")

                print(f"[ORDER_STATS] {json.dumps(_to_jsonable(ord_stats), ensure_ascii=False)}")

                m_dir.mkdir(parents=True, exist_ok=True)
                set_all_seeds(seed)

                use_order = bool(
                    (order_O is not None)
                    and (order_M is not None)
                    and (
                        float(getattr(cfg_group, "mu_order", 0.0)) != 0.0
                        or bool(getattr(cfg_group, "hard_forbid_direct_from_order", False))
                    )
                )

                model = DagmaTorchNonlinearWGOrderCycle(
                    int(d),
                    device=device,
                    dtype=torch.float64,
                    verbose=bool(getattr(cfg_group, "verbose", True)),
                )

                A_est = model.fit(
                    X,
                    cfg_group,
                    order_O=order_O if use_order else None,
                    order_M=order_M if use_order else None,
                )

                A_abs = A_est.detach().abs().cpu().numpy()
                G_hat = (A_abs > 0.0)
                np.fill_diagonal(G_hat, False)

                m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)
                m_raw["forbidden_direct_edge_rate"] = forbidden_direct_edge_rate(
                    A_abs, order_M, threshold=0.0
                )
                m_raw["forbidden_reach_violation"] = predicted_reach_violation_rate(
                    A_abs, order_M, threshold=0.0
                )

                A_topk = hard_adj_topk_global(A_est.contiguous(), k=int(s0))
                A_topk_abs = A_topk.detach().abs().cpu().numpy()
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
                    "hidden_used": int(hidden_d),
                    "used_order": bool(use_order),
                    "ord_stats": _to_jsonable(ord_stats),
                    "cfg_used": _to_jsonable(asdict(cfg_group)),
                    "raw": {k: float(m_raw[k]) for k in m_raw.keys()},
                    "topk": {k: float(m_topk[k]) for k in m_topk.keys()},
                }
                with open(metrics_path, "w", encoding="utf-8") as f:
                    json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

                torch.save(
                    {
                        **metrics_payload,
                        "metrics_raw": m_raw,
                        "metrics_topk": m_topk,
                        "A_est": A_est.detach().cpu(),
                        "A_topk": A_topk.detach().cpu(),
                        "W_mag_est": (
                            model.W_mag_est.detach().cpu()
                            if getattr(model, "W_mag_est", None) is not None
                            else None
                        ),
                        "G_est": (
                            model.G_est.detach().cpu()
                            if getattr(model, "G_est", None) is not None
                            else None
                        ),
                        "order_O": order_O.detach().cpu(),
                        "order_M": order_M.detach().cpu(),
                    },
                    result_path,
                )

                _print_one(
                    f"[m={mid} | run_idx={idx}/{len(run_list)}] nnz={int((A_est != 0).sum().item())} "
                    f"used_order={int(use_order)}",
                    m_raw,
                    m_topk,
                )

            m_metrics_raw, m_metrics_topk, missing_m = _collect_group_metrics_from_disk(group_dir, m_list)

            if len(m_metrics_raw) == 0 or len(m_metrics_topk) == 0:
                print(f"[WARN] No usable metrics found on disk for {group_dir}; skip summary writing.")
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
                "cfg_used": _to_jsonable(asdict(cfg_group)),
                "raw_mean": mean_raw,
                "raw_std": std_raw,
                "topk_mean": mean_topk,
                "topk_std": std_topk,
            }
            with open(group_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

            print(
                f"[SUMMARY_STATUS] found={len(m_metrics_raw)}/{len(m_list)} "
                f"missing_m={missing_m if missing_m else '[]'}"
            )
            _print_mean_std("[RAW] mean/std over available m", mean_raw, std_raw)
            _print_mean_std("[TOPK] mean/std over available m", mean_topk, std_topk)

            print(f"\nSaved group dir: {group_dir}")
            print(f"  log     -> {group_log}")
            print(f"  per-m   -> {group_dir}/m=*/(metrics.json,result.pt)")
            print(f"  summary -> {group_dir}/summary.json")


# =============================================================================
# main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Nonlinear hard-order runner (allcfg + argparse defaults). "
            "Order supervision is generated from W_true using reverse-zero targets: "
            "if i reaches j, supervise T[j,i]=0, and optionally hard-forbid the direct edge j->i."
        )
    )

    # allcfg overrides
    parser.add_argument("--cfg-json", type=str, default=None, help="JSON file path or inline JSON dict for config overrides")
    parser.add_argument("--cfg", action="append", default=None, help="Override config: key=value (repeatable)")

    # paths
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)

    # device / discovery
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None)

    # filters
    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help="comma list, e.g. 1,2,3")

    # resume controls (linear-style)
    parser.add_argument("--start-d", type=int, default=None)
    parser.add_argument("--start-s0", type=int, default=None)
    parser.add_argument("--start-m", type=int, default=None)
    parser.add_argument("--start-inclusive", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")

    # seeds
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument(
        "--order",
        action="append",
        required=True,
        help='Order sampling rate(s). Supports repeated use or comma list, e.g. --order 0.1 --order 0.5,0.9',
    )
    parser.add_argument("--include-incomparable", action="store_true", help="Also supervise incomparable selected pairs as both directions zero")
    parser.add_argument("--exact-k", action="store_true", help="Use exact number of selected nodes based on p_node * d")
    parser.add_argument("--order-seed-offset", type=int, default=12345)

    # ====== defaults matching your nonlinear runner ======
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
    parser.add_argument("--hidden", type=int, default=None, help="override hidden for all d (otherwise use auto_hidden_by_d)")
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

    parser.add_argument("--a-to-p-mode", type=str, default="ratio")
    parser.add_argument("--a-to-p-c", type=float, default=0.1)

    parser.add_argument("--tc-backend", type=str, default="auto")
    parser.add_argument("--order-or-tau", type=float, default=0.1)

    parser.add_argument("--w-threshold", type=float, default=0.3)
    parser.add_argument("--verbose", type=int, default=1)

    parser.add_argument("--order-every", type=int, default=1)
    parser.add_argument("--order-loss-mode", type=str, default="bce_logits")
    parser.add_argument("--order-eps-bce", type=float, default=1e-4)
    parser.add_argument("--order-balance", type=int, default=1)
    parser.add_argument("--order-dtype", type=str, default="float32")
    parser.add_argument("--cycle-every", type=int, default=1)
    parser.add_argument("--cycle-loss-mode", type=str, default="bce_logits")
    parser.add_argument("--cycle-eps-bce", type=float, default=1e-4)

    # hard-order specific convenience arg (can still be overridden via --cfg)
    parser.add_argument("--hard-forbid-direct-from-order", type=int, default=1)

    args = parser.parse_args()

    start_flags = [args.start_d is not None, args.start_s0 is not None, args.start_m is not None]
    if any(start_flags) and not all(start_flags):
        parser.error("--start-d, --start-s0, --start-m must be provided together")

    device = torch.device("cuda" if (args.device is None and torch.cuda.is_available()) else (args.device or "cpu"))

    only_m: Optional[List[int]] = None
    if args.only_m:
        only_m = [int(x) for x in args.only_m.split(",") if x.strip()]

    order_values = _parse_float_values(args.order)
    if len(order_values) == 0:
        parser.error("At least one --order value is required")

    s_sched = parse_float_list(args.s)

    cfg_kwargs = dict(
        T=int(args.T),
        mu_init=float(args.mu_init),
        mu_factor=float(args.mu_factor),
        s=s_sched,
        warm_iter=int(args.warm_iter),
        max_iter=int(args.max_iter),
        lr=float(args.lr),
        checkpoint=int(args.checkpoint),
        tol=float(args.tol),
        decoder_style=str(args.decoder_style),
        decoder_depth=int(args.decoder_depth),
        hidden=10,
        init_decoder_zero=bool(int(args.init_decoder_zero)),
        allow_self_loops=bool(int(args.allow_self_loops)),
        data_loss=str(args.data_loss),
        lambda_A_l1=float(args.lambda_A_l1),
        lambda_dec_l2=float(args.lambda_dec_l2),
        lambda_G_l1=float(args.lambda_G_l1),
        barrier_on=str(args.barrier_on),
        barrier_w_A=float(args.barrier_w_A),
        mu_order=float(args.mu_order),
        mu_order_factor=float(args.mu_order_factor),
        mu_cycle=float(args.mu_cycle),
        mu_cycle_factor=float(args.mu_cycle_factor),
        a_to_p_mode=str(args.a_to_p_mode),
        a_to_p_c=float(args.a_to_p_c),
        tc_backend=str(args.tc_backend),
        order_or_tau=float(args.order_or_tau),
        w_threshold=float(args.w_threshold),
        verbose=bool(int(args.verbose)),
        order_every=int(args.order_every),
        order_loss_mode=str(args.order_loss_mode),
        order_eps_bce=float(args.order_eps_bce),
        order_balance=bool(int(args.order_balance)),
        order_dtype=str(args.order_dtype),
        cycle_every=int(args.cycle_every),
        cycle_loss_mode=str(args.cycle_loss_mode),
        cycle_eps_bce=float(args.cycle_eps_bce),
        hard_forbid_direct_from_order=bool(int(args.hard_forbid_direct_from_order)),
    )

    valid = {f.name for f in fields(DagmaNonlinearWGConfig)}
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in valid}
    cfg_base = DagmaNonlinearWGConfig(**cfg_kwargs)

    overrides: Dict[str, Any] = {}
    overrides.update(_load_json_overrides(args.cfg_json))
    overrides.update(_parse_kv_overrides(args.cfg))
    cfg_base = apply_cfg_overrides(cfg_base, overrides)

    out_dir_root = args.out_dir.resolve()
    out_dir_root.mkdir(parents=True, exist_ok=True)

    for order_value in order_values:
        full_log = out_dir_root / f"full_order={_fmt_float_for_path(order_value)}.log"
        with tee_to(full_log):
            print(f"[INFO] data_dir={args.data_dir.resolve()} out_dir={out_dir_root} device={device}")
            print(
                "[INFO] filters: "
                f"only_d={args.only_d} only_s0={args.only_s0} only_er={args.only_er} "
                f"only_m={only_m} start_d={args.start_d} start_s0={args.start_s0} start_m={args.start_m} "
                f"start_inclusive={bool(args.start_inclusive)} skip_existing={bool(args.skip_existing)}"
            )
            print(f"[INFO] recursive={bool(args.recursive)} default_er={args.default_er}")
            print(f"[INFO] hidden_override(--hidden)={args.hidden}")
            print(
                "[INFO] order generation: "
                f"p_node={order_value:g} include_incomparable={bool(args.include_incomparable)} "
                f"exact_k={bool(args.exact_k)} order_seed_offset={int(args.order_seed_offset)}"
            )
            print(f"[INFO] cfg_base JSON: {json.dumps(_to_jsonable(asdict(cfg_base)), ensure_ascii=False)}")

            run_all_experiments_over_m(
                cfg_base,
                order_value=float(order_value),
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
                start_d=args.start_d,
                start_s0=args.start_s0,
                start_m=args.start_m,
                start_inclusive=bool(args.start_inclusive),
                skip_existing=bool(args.skip_existing),
                hidden_override=args.hidden,
                include_incomparable=bool(args.include_incomparable),
                exact_k=bool(args.exact_k),
                order_seed_offset=int(args.order_seed_offset),
            )

        print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()
