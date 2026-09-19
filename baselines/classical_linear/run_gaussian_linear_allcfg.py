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
# cov condition / auto adjustments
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


def maybe_adjust_cfg_mu_init(
    cfg: DagmaWGConfig,
    *,
    d: int,
    er: int,
    er_thresh: int = 8,
    d_thresh: int = 50,
    new_mu_init: float = 1.0,
    new_mu_cycle: float = 10.0,
) -> DagmaWGConfig:
    """
    Switch (mu_init, mu_cycle) by group difficulty.

    Current rule from the Gaussian-linear sweeps:
      - if er >= er_thresh and d >= d_thresh: use (new_mu_init, new_mu_cycle)
      - else: keep cfg as-is (typically the base pair (10, 1))

    We keep the historical function name so the rest of the runner changes as little
    as possible.
    """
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
    """Default warm_iter rule with CLI-configurable thresholds and values."""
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


def _to_jsonable(x: Any) -> Any:
    """Make payload JSON-serializable (tuple -> list, numpy -> python scalar)."""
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
    """
    Resume rule based on dataset ordering (d, s0, m).

    If no start point is set, run everything.
    Otherwise:
      - groups with (d, s0) after (start_d, start_s0): run all m
      - groups with (d, s0) before (start_d, start_s0): skip all
      - within the start group:
          * inclusive=False -> run m > start_m
          * inclusive=True  -> run m >= start_m
    """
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
# cfg helpers / allcfg
# =========================
def parse_float_list(s: Union[str, float, int]) -> Union[float, List[float]]:
    """Parse either float or comma list."""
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
    """
    Parse repeated: --cfg key=value
    Value supports python literal via ast.literal_eval.
    Example:
      --cfg lr=2e-4 --cfg s=[1.0,0.9,0.8] --cfg barrier_on="A"
    """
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

    # Optional / Union
    if origin is Union and args:
        if val is None:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_to_field_type(val, non_none[0])
        return val  # best effort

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


def _override_has_key(key: str, *dicts: Dict[str, Any]) -> bool:
    return any(key in d for d in dicts if d)


# =========================
# main runner
# =========================
def run_all_experiments_over_m(
    cfg_noorder_base: DagmaWGConfig,
    cfg_order_base: DagmaWGConfig,
    *,
    data_dir: Path,
    out_dir: Path,
    base_seed: int = 0,
    device: Optional[torch.device] = None,
    cov_cond_thresh: float = 1e16,
    adjust_mu_init: bool = False,
    adjust_er_thresh: int = 8,
    adjust_d_thresh: int = 50,
    adjust_mu_init_value: float = 1.0,
    adjust_mu_cycle_value: float = 10.0,
    recursive: bool = False,
    default_er: Optional[int] = None,
    # filters
    only_d: Optional[int] = None,
    only_s0: Optional[int] = None,
    only_er: Optional[int] = None,
    only_m: Optional[List[int]] = None,
    # resume filters by dataset ordering (d, s0, m)
    start_d: Optional[int] = None,
    start_s0: Optional[int] = None,
    start_m: Optional[int] = None,
    start_inclusive: bool = False,
    skip_existing: bool = False,
    # barrier settings
    run_barrier_A: bool = True,
    run_barrier_G: bool = True,
    z_init_offdiag_G_override: Optional[float] = None,
    # mode settings
    only_mode: Optional[str] = None,  # "no_order" / "order" / None(both)
    auto_warm_iter_noorder: bool = True,
    auto_warm_iter_order: bool = True,
    warm_iter_d_thresh: int = 40,
    warm_iter_er_thresh: int = 5,
    warm_iter_large: int = 20000,
    warm_iter_small: int = 10000,
) -> None:
    """
    Layout:
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/run.log
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/m={m}/barrier_A/{metrics.json,result.pt}
      out_dir/{no_order,order}/d{d}_s0{s0}_er{er}_result/m={m}/barrier_G/{metrics.json,result.pt}

    Resume behavior uses dataset ordering (d, s0, m), which matches the current
    filename convention better than (d, s0, er, m) because er is inferred from d/s0
    for your Gaussian linear datasets.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    start_enabled = (start_d is not None) or (start_s0 is not None) or (start_m is not None)
    if start_enabled and ((start_d is None) or (start_s0 is None) or (start_m is None)):
        raise ValueError("--start-d, --start-s0, --start-m must be provided together")

    items = find_datasets(data_dir, recursive=recursive, default_er=default_er)
    print(f"Found {len(items)} datasets under: {data_dir}")
    if len(items) == 0:
        print("[WARN] No dataset files found. Check data_dir and filename pattern.")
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

    mode_specs_all = [
        ("no_order", cfg_noorder_base, False, bool(auto_warm_iter_noorder)),
        ("order", cfg_order_base, True, bool(auto_warm_iter_order)),
    ]
    if only_mode is not None:
        mode_specs = [t for t in mode_specs_all if t[0] == str(only_mode)]
        if not mode_specs:
            print(f"[WARN] only_mode={only_mode} not recognized; run both modes.")
            mode_specs = mode_specs_all
    else:
        mode_specs = mode_specs_all  # default: no_order then order

    for mode, cfg_base_mode, with_order, auto_warm_iter in mode_specs:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"MODE = {mode}  |  output -> {mode_dir}")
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

            cfg_group = cfg_base_mode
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

            group_dir = mode_dir / f"d{d}_s0{s0}_er{er}_result"
            group_dir.mkdir(parents=True, exist_ok=True)
            group_log = group_dir / "run.log"

            with tee_to(group_log):
                print("\n" + "-" * 80)
                print(
                    f"[GROUP] d={d}  s0={s0}  er={er}  "
                    f"(#datasets total_m={len(m_list)} run_now={len(run_list)})"
                )
                print(f"[GROUP_LOG] -> {group_log}")
                print(
                    f"[CFG_BASE] mu_init={cfg_group.mu_init} mu_cycle={getattr(cfg_group,'mu_cycle',None)} "
                    f"lambda1={getattr(cfg_group,'lambda1',None)} warm_iter={getattr(cfg_group,'warm_iter',None)} "
                    f"max_iter={getattr(cfg_group,'max_iter',None)} lr={getattr(cfg_group,'lr',None)} "
                    f"| run_barrier_A={run_barrier_A} run_barrier_G={run_barrier_G} "
                    f"z_init_offdiag_G_override={z_init_offdiag_G_override}"
                )
                print(
                    "[MU_ADJUST] "
                    f"adjust_mu_pair_by_group={adjust_mu_init}  "
                    f"rule=(er>={int(adjust_er_thresh)} and d>={int(adjust_d_thresh)} => "
                    f"mu_init={float(adjust_mu_init_value):g}, mu_cycle={float(adjust_mu_cycle_value):g})  "
                    "cov_cond is still logged and saved, but no longer controls the switch"
                )
                print(
                    "[WARM_ITER] "
                    f"auto={auto_warm_iter}  resolved={getattr(cfg_group,'warm_iter',None)}  "
                    f"rule=(d>={int(warm_iter_d_thresh)} and er>={int(warm_iter_er_thresh)} -> {int(warm_iter_large)} else {int(warm_iter_small)})"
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
                        print(f"[SKIP] m={mid}  all requested barriers already exist -> {dataset_path.name}")
                        print("." * 80)
                        continue

                    seed = int(base_seed + 1000 * mid + 10 * d + s0)
                    print("\n" + "." * 80)
                    print(f"[DATA] m={mid}  seed={seed}  path={dataset_path.name}  run_idx={idx}/{len(run_list)}")
                    print("." * 80)

                    dataset = torch.load(dataset_path, map_location=device)
                    W_true = dataset["W_true"].to(device)
                    X = dataset["X"].to(device)

                    cov_cond = compute_cov_cond(X)
                    print(f"[COV_COND] {cov_cond:.6e}")

                    G_true_struct = (W_true.detach().cpu().numpy() != 0)
                    order_O = dataset.get("G_obs", None)
                    order_M = dataset.get("Mask", None)

                    for bkey, bdir, m_dir, metrics_path, result_path, already_done in planned_barriers:
                        m_dir.mkdir(parents=True, exist_ok=True)

                        if skip_existing and already_done:
                            print(f"[SKIP] mode={mode}  m={mid}  barrier_on={bkey}  existing -> {m_dir}")
                            continue

                        if bkey == "A":
                            cfg_b = _replace_existing_fields(cfg_group, barrier_on="A")
                        else:
                            cfg_b = _replace_existing_fields(cfg_group, barrier_on="G")
                            if z_init_offdiag_G_override is not None:
                                cfg_b = _replace_existing_fields(cfg_b, z_init_offdiag=float(z_init_offdiag_G_override))

                        cfg_run = cfg_b
                        if adjust_mu_init:
                            cfg_run = maybe_adjust_cfg_mu_init(
                                cfg_b,
                                d=int(d),
                                er=int(er),
                                er_thresh=int(adjust_er_thresh),
                                d_thresh=int(adjust_d_thresh),
                                new_mu_init=float(adjust_mu_init_value),
                                new_mu_cycle=float(adjust_mu_cycle_value),
                            )

                        print(
                            f"\n[RUN] mode={mode}  m={mid}  barrier_on={bkey}  "
                            f"mu_init={cfg_run.mu_init}  mu_cycle={getattr(cfg_run,'mu_cycle',None)}  "
                            f"warm_iter={getattr(cfg_run,'warm_iter',None)}"
                        )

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
                                "dataset_path": str(dataset_path),
                                "cov_cond": float(cov_cond),
                                "cfg_base": _to_jsonable(asdict(cfg_group)),
                                "cfg_used": _to_jsonable(asdict(cfg_run)),
                                "metrics_raw": m_raw,
                                "metrics_topk": m_topk,
                                "A_est": A_est.detach().cpu(),
                                "A_topk": A_topk.detach().cpu(),
                                "W_est": (model.W_est.detach().cpu() if getattr(model, "W_est", None) is not None else None),
                                "G_est": (model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None),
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
                        "num_m_expected": int(len(m_list)),
                        "num_m_found": int(len(m_metrics_raw)),
                        "missing_m": [int(x) for x in missing_m],
                        "mode": mode,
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
# default cfgs + small helpers
# =========================
def _build_default_cfgs() -> Tuple[DagmaWGConfig, DagmaWGConfig]:
    """
    Defaults aligned with the original linear runner, except warm_iter base default is 10000.
    The final warm_iter is auto-resolved per (d, er) unless explicitly overridden.
    """
    valid = {f.name for f in fields(DagmaWGConfig)}

    common = dict(
        T=5,
        mu_init=10.0,
        mu_factor=0.1,
        s=(1.0, 0.9, 0.8, 0.7, 0.6),
        cov_scale=False,
        cov_scale_mode="mean_diag",
        use_gate=True,
        tau_g=1.0,
        z_diag=-20.0,
        z_init_offdiag=-5.0,
        lambda1=1e-2,
        w_threshold=0.1,
        mu_cycle=1.0,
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

    noorder_extra = dict(
        mu_order=0.0,
        mu_order_factor=0.0,
    )

    order_extra = dict(
        mu_order=0.1,
        mu_order_factor=0.1,
        order_every=2,
        order_edge_source="G",
        order_or_tau=0.1,
        checkpoint=2000,
        log_order_in_checkpoint=True,
        order_cache=True,
        order_cache_drop_raw=True,
    )

    cfg_noorder = DagmaWGConfig(**{k: v for k, v in {**common, **noorder_extra}.items() if k in valid})
    cfg_order = DagmaWGConfig(**{k: v for k, v in {**common, **order_extra}.items() if k in valid})
    return cfg_noorder, cfg_order


def _fmt_float_for_path(x: float) -> str:
    return f"{float(x):g}"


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


# =========================
# main
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Linear runner (allcfg). Supports generic config overrides via --cfg / --cfg-json, "
            "plus mode-specific overrides via --cfg-noorder / --cfg-order. "
            "Default warm_iter is auto by group using the warm-iter-* rule args, "
            "unless warm_iter is explicitly overridden for that mode. "
            "Resume is based on dataset ordering (d, s0, m)."
        )
    )

    # allcfg overrides (optional; higher priority than basic argparse defaults)
    parser.add_argument("--cfg-json", type=str, default=None, help="JSON file path or inline JSON dict for base config overrides")
    parser.add_argument("--cfg", action="append", default=None, help="Override base config: key=value (repeatable)")

    parser.add_argument("--cfg-json-noorder", type=str, default=None, help="Overrides only for no_order mode")
    parser.add_argument("--cfg-noorder", action="append", default=None, help="Override no_order config: key=value (repeatable)")

    parser.add_argument("--cfg-json-order", type=str, default=None, help="Overrides only for order mode")
    parser.add_argument("--cfg-order", action="append", default=None, help="Override order config: key=value (repeatable)")

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear"),
        help="dataset folder containing *.pt files",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("gaussian_linear_output"), help="output root folder")
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0 ... (default: auto)")
    parser.add_argument("--base-seed", type=int, default=0)

    parser.add_argument(
        "--cov-cond-thresh",
        type=float,
        default=1e16,
        help="Deprecated compatibility arg. cov_cond is still computed/logged, but this threshold no longer controls the mu switch.",
    )
    parser.add_argument(
        "--adjust-mu-init",
        action="store_true",
        help="Enable automatic (mu_init, mu_cycle) switch by group difficulty. Default rule: er>=8 and d>=50 -> (1,10).",
    )
    parser.add_argument(
        "--adjust-mu-init-value",
        type=float,
        default=1.0,
        help="When the auto-switch rule triggers, set mu_init to this value.",
    )
    parser.add_argument(
        "--adjust-mu-cycle-value",
        type=float,
        default=10.0,
        help="When the auto-switch rule triggers, set mu_cycle to this value.",
    )
    parser.add_argument(
        "--adjust-er-thresh",
        type=int,
        default=8,
        help="When --adjust-mu-init is on, switch mu pair if er >= this threshold.",
    )
    parser.add_argument(
        "--adjust-d-thresh",
        type=int,
        default=50,
        help="When --adjust-mu-init is on, switch mu pair if d >= this threshold.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None, help="if set, use this er when filename lacks er=")

    # quick test filters
    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='comma list like "1,2,3,4,5"')

    # resume filters by dataset ordering (d, s0, m)
    parser.add_argument("--start-d", type=int, default=None, help="Resume by dataset ordering (d, s0, m): group d")
    parser.add_argument("--start-s0", type=int, default=None, help="Resume by dataset ordering (d, s0, m): group s0")
    parser.add_argument("--start-m", type=int, default=None, help="Resume by dataset ordering (d, s0, m): dataset m")
    parser.add_argument(
        "--start-inclusive",
        action="store_true",
        help="If set, resume includes the start dataset itself (m >= start_m). Default is strictly after it (m > start_m).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip running a barrier if both metrics.json and result.pt already exist for that m/barrier.",
    )

    # barrier options
    parser.add_argument("--only-barrier", type=str, default=None, choices=["A", "G"], help="run only one barrier")
    parser.add_argument(
        "--z-init-offdiag-G",
        type=float,
        default=None,
        help="If set, override cfg.z_init_offdiag only for barrier G. If omitted, use the config value (default cfg uses -5.0 if that field exists).",
    )

    # mode selection
    parser.add_argument(
        "--only-mode",
        type=str,
        default=None,
        choices=["no_order", "order"],
        help='run only one mode: "no_order" or "order" (default: run both, no_order then order)',
    )

    # hyperparam pairs kept from original runner
    parser.add_argument("--mu-init", type=float, default=10.0, help="Fallback mu_init if --mu-pair not provided")
    parser.add_argument("--mu-cycle", type=float, default=1.0, help="Fallback mu_cycle if --mu-pair not provided")
    parser.add_argument(
        "--mu-pair",
        action="append",
        default=None,
        help='Add one (mu_init,mu_cycle) pair, format "mu_init,mu_cycle". Can repeat.',
    )

    # optional: override order mu_order if you want (base cfg/JSON can still override later)
    parser.add_argument("--mu-order", type=float, default=None, help="Override mu_order for ORDER config before --cfg* overrides")
    parser.add_argument(
        "--warm-iter",
        type=int,
        default=None,
        help="If set, force warm_iter for both modes before --cfg* overrides. If omitted, warm_iter auto-resolves by group using the warm-iter-* rule args.",
    )
    parser.add_argument(
        "--warm-iter-d-thresh",
        type=int,
        default=40,
        help="Auto warm_iter rule: use warm_iter_large when d >= this threshold.",
    )
    parser.add_argument(
        "--warm-iter-er-thresh",
        type=int,
        default=5,
        help="Auto warm_iter rule: use warm_iter_large when er >= this threshold.",
    )
    parser.add_argument(
        "--warm-iter-large",
        type=int,
        default=20000,
        help="Auto warm_iter value used when d >= d_thresh and er >= er_thresh.",
    )
    parser.add_argument(
        "--warm-iter-small",
        type=int,
        default=10000,
        help="Auto warm_iter value used otherwise.",
    )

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

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    modes_to_run = [args.only_mode] if args.only_mode is not None else ["no_order", "order"]

    # Parse allcfg overrides once.
    over_base: Dict[str, Any] = {}
    over_base.update(_load_json_overrides(args.cfg_json))
    over_base.update(_parse_kv_overrides(args.cfg))

    over_noorder: Dict[str, Any] = {}
    over_noorder.update(_load_json_overrides(args.cfg_json_noorder))
    over_noorder.update(_parse_kv_overrides(args.cfg_noorder))

    over_order: Dict[str, Any] = {}
    over_order.update(_load_json_overrides(args.cfg_json_order))
    over_order.update(_parse_kv_overrides(args.cfg_order))

    # Auto warm_iter only when warm_iter was not explicitly set for that mode.
    auto_warm_iter_noorder = not (
        (args.warm_iter is not None)
        or _override_has_key("warm_iter", over_base, over_noorder)
    )
    auto_warm_iter_order = not (
        (args.warm_iter is not None)
        or _override_has_key("warm_iter", over_base, over_order)
    )

    for (mu0, muc) in pairs:
        cfg_noorder, cfg_order = _build_default_cfgs()

        # Basic argparse defaults from the original runner.
        cfg_noorder = _replace_existing_fields(cfg_noorder, mu_init=float(mu0), mu_cycle=float(muc))
        cfg_order = _replace_existing_fields(cfg_order, mu_init=float(mu0), mu_cycle=float(muc))
        if args.mu_order is not None:
            cfg_order = _replace_existing_fields(cfg_order, mu_order=float(args.mu_order))
        if args.warm_iter is not None:
            cfg_noorder = _replace_existing_fields(cfg_noorder, warm_iter=int(args.warm_iter))
            cfg_order = _replace_existing_fields(cfg_order, warm_iter=int(args.warm_iter))

        # Base overrides apply to both modes.
        cfg_noorder = apply_cfg_overrides(cfg_noorder, over_base)
        cfg_order = apply_cfg_overrides(cfg_order, over_base)

        # Keep canonical no_order behavior before per-mode overrides,
        # mirroring the nonlinear allcfg style.
        cfg_noorder = _replace_existing_fields(cfg_noorder, mu_order=0.0, mu_order_factor=0.0)

        # Per-mode overrides are highest priority.
        cfg_noorder = apply_cfg_overrides(cfg_noorder, over_noorder)
        cfg_order = apply_cfg_overrides(cfg_order, over_order)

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
                    f"[INFO] barriers: runA={runA} runG={runG} z_init_offdiag_G_override={args.z_init_offdiag_G} "
                    f"auto_mu_pair_switch={bool(args.adjust_mu_init)} "
                    f"switch_rule=(er>={int(args.adjust_er_thresh)} and d>={int(args.adjust_d_thresh)} "
                    f"-> mu_init={float(args.adjust_mu_init_value):g}, mu_cycle={float(args.adjust_mu_cycle_value):g})"
                )
                print(
                    f"[INFO] cov_cond is still computed and saved to metrics.json/result.pt; "
                    f"--cov-cond-thresh={float(args.cov_cond_thresh):.3e} is kept only for compatibility"
                )
                print(
                    f"[INFO] resume: start_d={args.start_d} start_s0={args.start_s0} start_m={args.start_m} "
                    f"start_inclusive={bool(args.start_inclusive)} skip_existing={bool(args.skip_existing)}"
                )
                print(f"[INFO] recursive={bool(args.recursive)} default_er={args.default_er}")
                print(
                    "[INFO] auto_warm_iter: "
                    f"no_order={auto_warm_iter_noorder} order={auto_warm_iter_order} "
                    f"rule=(d>={int(args.warm_iter_d_thresh)} and er>={int(args.warm_iter_er_thresh)} -> {int(args.warm_iter_large)} else {int(args.warm_iter_small)})"
                )
                print(f"[INFO] cfg_noorder JSON: {json.dumps(_to_jsonable(asdict(cfg_noorder)), ensure_ascii=False)}")
                print(f"[INFO] cfg_order   JSON: {json.dumps(_to_jsonable(asdict(cfg_order)), ensure_ascii=False)}")

                run_all_experiments_over_m(
                    cfg_noorder,
                    cfg_order,
                    data_dir=args.data_dir.resolve(),
                    out_dir=exp_dir,
                    base_seed=int(args.base_seed),
                    device=device,
                    cov_cond_thresh=float(args.cov_cond_thresh),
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
                    only_mode=mode,
                    auto_warm_iter_noorder=auto_warm_iter_noorder,
                    auto_warm_iter_order=auto_warm_iter_order,
                    warm_iter_d_thresh=int(args.warm_iter_d_thresh),
                    warm_iter_er_thresh=int(args.warm_iter_er_thresh),
                    warm_iter_large=int(args.warm_iter_large),
                    warm_iter_small=int(args.warm_iter_small),
                )

            print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()
