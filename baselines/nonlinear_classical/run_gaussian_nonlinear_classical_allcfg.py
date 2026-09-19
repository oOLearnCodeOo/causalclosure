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

from differentiable_nonlinear_classical import DagmaNonlinearWGConfig, DagmaTorchNonlinearWGOrderCycle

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

DEFAULT_DATA_DIR = PROJECT_DIR / "Reachability_Continuous" / "data_experiment" / "gauss_nonlinear"
DEFAULT_OUT_DIR = SCRIPT_DIR / "gaussian_nonlinear_output_dagma_compat"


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


# =============================================================================
# printing helpers
# =============================================================================
def _print_one(header: str, m_raw: Dict[str, Any], m_topk: Dict[str, Any]) -> None:
    print(header)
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
        std[k] = float(np.std(v))
    return mean, std


def _print_mean_std(tag: str, mean: Dict[str, float], std: Dict[str, float]) -> None:
    print(tag)
    for k in sorted(mean.keys()):
        print(f"  {k}: {mean[k]:.4g} ± {std[k]:.4g}")


def _to_jsonable(x: Any) -> Any:
    """Make dataclass/asdict payload JSON-serializable (tuples -> lists, numpy -> python scalars)."""
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# =============================================================================
# cfg helpers
# =============================================================================
def parse_float_list(s: Union[str, float, int]) -> Union[float, List[float]]:
    """Parse either float or comma list."""
    if isinstance(s, (float, int)):
        return float(s)
    ss = str(s).strip()
    if "," in ss:
        vals = [float(x) for x in ss.split(",") if x.strip()]
        return vals
    return float(ss)


def auto_hidden_by_d(d: int, hidden_override: Optional[int]) -> int:
    """
    If user sets --hidden, that value is always used.
    Else:
      d <= 30        -> 10
      40 <= d <= 100 -> 20
      otherwise      -> 20
    """
    if hidden_override is not None:
        return int(hidden_override)
    d = int(d)
    if d <= 30:
        return 10
    if 40 <= d <= 100:
        return 20
    return 20


# =============================================================================
# allcfg override helpers
# =============================================================================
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


# =============================================================================
# core runner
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
    # mode control
    only_mode: Optional[str] = None,  # "no_order" / "order" / None
    # hidden schedule override
    hidden_override: Optional[int] = None,
) -> None:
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

    mode_specs_all = [("no_order", cfg_noorder_base), ("order", cfg_order_base)]
    if only_mode is not None:
        mode_specs = [t for t in mode_specs_all if t[0] == str(only_mode)]
        if not mode_specs:
            print(f"[WARN] only_mode={only_mode} not recognized; run both modes.")
            mode_specs = mode_specs_all
    else:
        mode_specs = mode_specs_all

    for mode, cfg_base in mode_specs:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"MODE = {mode}  |  output -> {mode_dir}")
        print("=" * 80)

        for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            hidden_d = auto_hidden_by_d(int(d), hidden_override)
            cfg_group = replace(cfg_base, hidden=int(hidden_d))

            group_dir = mode_dir / f"d{d}_s0{s0}_er{er}_result"
            group_dir.mkdir(parents=True, exist_ok=True)
            group_log = group_dir / "run.log"

            with tee_to(group_log):
                print("\n" + "-" * 80)
                print(f"[GROUP] d={d}  s0={s0}  er={er}  (#datasets m={len(m_list)})")
                print(f"[GROUP_LOG] -> {group_log}")
                print("[CFG_JSON] " + json.dumps(_to_jsonable(asdict(cfg_group)), ensure_ascii=False))
                print("-" * 80)

                metrics_raw_list: List[Dict[str, Any]] = []
                metrics_topk_list: List[Dict[str, Any]] = []

                for idx, (mid, dataset_path) in enumerate(m_list, start=1):
                    seed = int(base_seed + 1000 * mid + 10 * int(d) + int(s0))
                    print("\n" + "." * 80)
                    print(f"[DATA] m={mid}  seed={seed}  path={dataset_path.name}")
                    print("." * 80)

                    dataset = torch.load(dataset_path, map_location=device)
                    W_true = dataset["W_true"].to(device)
                    X = dataset["X"].to(device)

                    G_true_struct = (W_true.detach().cpu().numpy() != 0)
                    order_O = dataset.get("G_obs", None)
                    order_M = dataset.get("Mask", None)

                    m_dir = group_dir / f"m={mid}"
                    m_dir.mkdir(parents=True, exist_ok=True)

                    set_all_seeds(seed)

                    use_gate = bool(getattr(cfg_group, "use_gate", True))
                    use_order = (
                        use_gate
                        and (order_O is not None)
                        and (order_M is not None)
                        and (float(getattr(cfg_group, "mu_order", 0.0)) != 0.0)
                    )

                    model = DagmaTorchNonlinearWGOrderCycle(
                        int(d),
                        device=device,
                        dtype=torch.float64,
                        verbose=bool(getattr(cfg_group, "verbose", True)),
                    )

                    if use_order:
                        A_est = model.fit(X, cfg_group, order_O=order_O, order_M=order_M)
                    else:
                        A_est = model.fit(X, cfg_group, order_O=None, order_M=None)

                    G_hat = (A_est.detach().cpu().numpy() != 0)
                    m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)

                    A_topk = hard_adj_topk_global(A_est.contiguous(), k=int(s0))
                    G_hat_topk = (A_topk.detach().cpu().numpy() != 0)
                    m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)

                    metrics_raw_list.append(m_raw)
                    metrics_topk_list.append(m_topk)

                    metrics_payload = {
                        "d": int(d),
                        "s0": int(s0),
                        "er": int(er),
                        "m": int(mid),
                        "seed": int(seed),
                        "dataset_path": str(dataset_path),
                        "mode": mode,
                        "used_order": bool(use_order),
                        "cfg": _to_jsonable(asdict(cfg_group)),
                        "raw": {k: float(m_raw[k]) for k in m_raw.keys()},
                        "topk": {k: float(m_topk[k]) for k in m_topk.keys()},
                    }

                    with open(m_dir / "metrics.json", "w", encoding="utf-8") as f:
                        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

                    torch.save(
                        {
                            **metrics_payload,
                            "metrics_raw": m_raw,
                            "metrics_topk": m_topk,
                            "A_est": A_est.detach().cpu(),
                            "A_topk": A_topk.detach().cpu(),
                            "G_est": (model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None),
                            "W_mag_est": (model.W_mag_est.detach().cpu() if getattr(model, "W_mag_est", None) is not None else None),
                        },
                        m_dir / "result.pt",
                    )

                    _print_one(
                        f"[m={mid}/{len(m_list)}] nnz={int((A_est != 0).sum().item())} used_order={int(use_order)}",
                        m_raw,
                        m_topk,
                    )

                _, per_key_raw = _stack_metrics(metrics_raw_list)
                _, per_key_topk = _stack_metrics(metrics_topk_list)
                mean_raw, std_raw = _mean_std(per_key_raw)
                mean_topk, std_topk = _mean_std(per_key_topk)

                summary = {
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "num_m": int(len(m_list)),
                    "mode": mode,
                    "cfg": _to_jsonable(asdict(cfg_group)),
                    "raw_mean": mean_raw,
                    "raw_std": std_raw,
                    "topk_mean": mean_topk,
                    "topk_std": std_topk,
                }

                with open(group_dir / "summary.json", "w", encoding="utf-8") as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)

                _print_mean_std("[RAW] mean/std over m", mean_raw, std_raw)
                _print_mean_std("[TOPK] mean/std over m", mean_topk, std_topk)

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
            "Nonlinear runner (allcfg + argparse defaults).\n"
            "Defaults match your argparse values. Hidden is always set by auto_hidden_by_d(d) unless --hidden is provided.\n"
            "Two modes:\n"
            "  - no_order: mu_order=0, mu_order_factor=0\n"
            "  - order   : mu_order=1.0 (default), mu_order_factor=0.5 (default)\n"
        )
    )

    # allcfg overrides (optional; higher priority than argparse)
    parser.add_argument("--cfg-json", type=str, default=None, help="JSON file path or inline JSON dict for base config overrides")
    parser.add_argument("--cfg", action="append", default=None, help="Override base config: key=value (repeatable)")

    parser.add_argument("--cfg-json-noorder", type=str, default=None, help="Overrides only for no_order mode")
    parser.add_argument("--cfg-noorder", action="append", default=None, help="Override no_order config: key=value (repeatable)")

    parser.add_argument("--cfg-json-order", type=str, default=None, help="Overrides only for order mode")
    parser.add_argument("--cfg-order", action="append", default=None, help="Override order config: key=value (repeatable)")

    # paths
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)

    # device
    parser.add_argument("--device", type=str, default=None)

    # dataset discovery
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None)

    # filters
    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help="comma list, e.g. 1,2,3")

    # mode
    parser.add_argument("--only-mode", type=str, default=None, choices=["no_order", "order"])

    # seeds
    parser.add_argument("--base-seed", type=int, default=0)

    # ====== argparse defaults you requested ======
    # outer
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--mu-init", type=float, default=1.0)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=str, default="1.0")

    # inner
    parser.add_argument("--warm-iter", type=int, default=10000)
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)

    # decoder
    parser.add_argument("--decoder-style", type=str, default="dagma")
    parser.add_argument("--decoder-depth", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=None, help="override hidden for all d (otherwise use auto_hidden_by_d)")
    parser.add_argument("--init-decoder-zero", type=int, default=1)
    parser.add_argument("--allow-self-loops", type=int, default=1)

    # loss + regs
    parser.add_argument("--data-loss", type=str, default="log_mse", choices=["log_mse", "mse"])
    parser.add_argument("--lambda-A-l1", type=float, default=0.01)
    parser.add_argument("--lambda-dec-l2", type=float, default=0.005)
    parser.add_argument("--lambda-G-l1", type=float, default=0.0)

    # barrier
    parser.add_argument("--barrier-on", type=str, default="A")
    parser.add_argument("--barrier-w-A", type=float, default=1.0)

    # order/cycle defaults you requested
    parser.add_argument("--mu-order", type=float, default=1.0)
    parser.add_argument("--mu-order-factor", type=float, default=0.5)

    parser.add_argument("--mu-cycle", type=float, default=0.1)
    parser.add_argument("--mu-cycle-factor", type=float, default=0.1)

    # A->p mapping
    parser.add_argument("--a-to-p-mode", type=str, default="ratio")
    parser.add_argument("--a-to-p-c", type=float, default=0.1)

    # closure
    parser.add_argument("--tc-backend", type=str, default="auto")
    parser.add_argument("--order-or-tau", type=float, default=0.1)

    # postprocess
    parser.add_argument("--w-threshold", type=float, default=0.3)

    # misc
    parser.add_argument("--verbose", type=int, default=1)

    # (optional) extra knobs (keep same names as many implementations; safe if field exists)
    parser.add_argument("--order-every", type=int, default=1)
    parser.add_argument("--order-loss-mode", type=str, default="bce_logits")
    parser.add_argument("--order-eps-bce", type=float, default=1e-4)
    parser.add_argument("--order-balance", type=int, default=1)
    parser.add_argument("--order-dtype", type=str, default="float32")
    parser.add_argument("--cycle-every", type=int, default=1)
    parser.add_argument("--cycle-loss-mode", type=str, default="bce_logits")
    parser.add_argument("--cycle-eps-bce", type=float, default=1e-4)

    args = parser.parse_args()

    device = torch.device("cuda" if (args.device is None and torch.cuda.is_available()) else (args.device or "cpu"))

    only_m: Optional[List[int]] = None
    if args.only_m:
        only_m = [int(x) for x in args.only_m.split(",") if x.strip()]

    s_sched = parse_float_list(args.s)  # float or list

    # Build cfg_base with argparse defaults (only keep keys that exist in your dataclass)
    cfg_kwargs = dict(
        # outer
        T=int(args.T),
        mu_init=float(args.mu_init),
        mu_factor=float(args.mu_factor),
        s=s_sched,

        # inner
        warm_iter=int(args.warm_iter),
        max_iter=int(args.max_iter),
        lr=float(args.lr),
        checkpoint=int(args.checkpoint),
        tol=float(args.tol),

        # decoder
        decoder_style=str(args.decoder_style),
        decoder_depth=int(args.decoder_depth),
        hidden=10,  # will be overwritten by auto_hidden_by_d(d) unless --hidden is set
        init_decoder_zero=bool(int(args.init_decoder_zero)),
        allow_self_loops=bool(int(args.allow_self_loops)),

        # loss + regs
        data_loss=str(args.data_loss),
        lambda_A_l1=float(args.lambda_A_l1),
        lambda_dec_l2=float(args.lambda_dec_l2),
        lambda_G_l1=float(args.lambda_G_l1),

        # barrier
        barrier_on=str(args.barrier_on),
        barrier_w_A=float(args.barrier_w_A),

        # order/cycle base values (no_order will be forced to 0 later)
        mu_order=0.0,
        mu_order_factor=0.0,
        mu_cycle=float(args.mu_cycle),
        mu_cycle_factor=float(args.mu_cycle_factor),

        # A->p
        a_to_p_mode=str(args.a_to_p_mode),
        a_to_p_c=float(args.a_to_p_c),

        # closure
        tc_backend=str(args.tc_backend),
        order_or_tau=float(args.order_or_tau),

        # postprocess
        w_threshold=float(args.w_threshold),

        verbose=bool(int(args.verbose)),

        # optional extras (if fields exist)
        order_every=int(args.order_every),
        order_loss_mode=str(args.order_loss_mode),
        order_eps_bce=float(args.order_eps_bce),
        order_balance=bool(int(args.order_balance)),
        order_dtype=str(args.order_dtype),
        cycle_every=int(args.cycle_every),
        cycle_loss_mode=str(args.cycle_loss_mode),
        cycle_eps_bce=float(args.cycle_eps_bce),
    )

    valid = {f.name for f in fields(DagmaNonlinearWGConfig)}
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in valid}

    cfg_base = DagmaNonlinearWGConfig(**cfg_kwargs)

    # Apply base overrides (optional)
    over_base: Dict[str, Any] = {}
    over_base.update(_load_json_overrides(args.cfg_json))
    over_base.update(_parse_kv_overrides(args.cfg))
    cfg_base = apply_cfg_overrides(cfg_base, over_base)

    # Build two configs exactly as you specified (hidden still auto by d later)
    cfg_noorder = replace(cfg_base, mu_order=0.0, mu_order_factor=0.0)
    cfg_order = replace(cfg_base, mu_order=float(args.mu_order), mu_order_factor=float(args.mu_order_factor))

    # Apply per-mode overrides (optional)
    over_noorder: Dict[str, Any] = {}
    over_noorder.update(_load_json_overrides(args.cfg_json_noorder))
    over_noorder.update(_parse_kv_overrides(args.cfg_noorder))
    cfg_noorder = apply_cfg_overrides(cfg_noorder, over_noorder)

    over_order: Dict[str, Any] = {}
    over_order.update(_load_json_overrides(args.cfg_json_order))
    over_order.update(_parse_kv_overrides(args.cfg_order))
    cfg_order = apply_cfg_overrides(cfg_order, over_order)

    out_dir_root = args.out_dir.resolve()
    out_dir_root.mkdir(parents=True, exist_ok=True)

    full_log = out_dir_root / "full_run.log"
    with tee_to(full_log):
        print(f"[INFO] data_dir={args.data_dir.resolve()} out_dir={out_dir_root} device={device}")
        print(
            "[INFO] filters: "
            f"only_d={args.only_d} only_s0={args.only_s0} only_er={args.only_er} "
            f"only_m={only_m} only_mode={args.only_mode}"
        )
        print(f"[INFO] recursive={bool(args.recursive)} default_er={args.default_er}")
        print(f"[INFO] hidden_override(--hidden)={args.hidden}")
        print(f"[INFO] cfg_noorder: mu_order={getattr(cfg_noorder,'mu_order',None)} mu_order_factor={getattr(cfg_noorder,'mu_order_factor',None)}")
        print(f"[INFO] cfg_order  : mu_order={getattr(cfg_order,'mu_order',None)} mu_order_factor={getattr(cfg_order,'mu_order_factor',None)}")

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
            only_mode=args.only_mode,
            hidden_override=args.hidden,
        )

    print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()