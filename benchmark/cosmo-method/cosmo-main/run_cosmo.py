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

from cosmo_algo import COSMOConfig, COSMOTorch, compute_cov_cond


try:
    from utils import hard_adj_topk_global, eval_dag_metrics_whole  # type: ignore
except Exception:
    try:
        from dag_utils import hard_adj_topk_global, eval_dag_metrics_whole  # type: ignore
    except Exception:
        hard_adj_topk_global = None
        eval_dag_metrics_whole = None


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


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
        if isinstance(val, str):
            vv = val.strip()
            if vv == "":
                return []
            return [int(x.strip()) for x in vv.split(",") if x.strip()]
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


def apply_cfg_overrides(cfg: COSMOConfig, overrides: Dict[str, Any]) -> COSMOConfig:
    if not overrides:
        return cfg

    f_map = {f.name: f.type for f in fields(cfg)}
    bad = [k for k in overrides.keys() if k not in f_map]
    if bad:
        raise KeyError(f"Unknown config keys: {bad}. Valid keys: {sorted(f_map.keys())}")

    casted: Dict[str, Any] = {}
    for k, v in overrides.items():
        casted[k] = _coerce_to_field_type(v, f_map[k])
    return replace(cfg, **casted)


def _hard_adj_topk_global_local(A: Union[np.ndarray, torch.Tensor], k: int) -> np.ndarray:
    if isinstance(A, torch.Tensor):
        arr = A.detach().cpu().numpy()
    else:
        arr = np.asarray(A)
    arr = np.array(arr, copy=True)
    d = arr.shape[0]
    np.fill_diagonal(arr, 0.0)
    flat = []
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            flat.append((abs(float(arr[i, j])), i, j))
    flat.sort(key=lambda x: -x[0])
    out = np.zeros_like(arr, dtype=float)
    for _, i, j in flat[: max(int(k), 0)]:
        out[i, j] = float(arr[i, j])
    return out


def _eval_dag_metrics_whole_local(G_true_struct: np.ndarray, G_hat: np.ndarray) -> Dict[str, float]:
    def _to_bool_adj(Gin, thr=0.5):
        A = np.array(Gin, dtype=float)
        B = A > thr
        np.fill_diagonal(B, False)
        return B

    B_true = _to_bool_adj(G_true_struct)
    B_pred = _to_bool_adj(G_hat)
    d = B_true.shape[0]

    iu = np.triu_indices(d, k=1)
    true_ij = B_true[iu]
    true_ji = B_true.T[iu]
    pred_ij = B_pred[iu]
    pred_ji = B_pred.T[iu]

    S_true = true_ij | true_ji
    S_pred = pred_ij | pred_ji

    tp = int(np.sum(S_true & S_pred))
    fp = int(np.sum((~S_true) & S_pred))
    fn = int(np.sum(S_true & (~S_pred)))
    pred_size_und = int(np.sum(S_pred))
    reversed_pairs = int(np.sum((true_ij & pred_ji) | (true_ji & pred_ij)))
    shd_structural = fp + fn + reversed_pairs
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "pred_size_und": float(pred_size_und),
        "reversed": float(reversed_pairs),
        "shd_structural": float(shd_structural),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _hard_adj_topk_global(A: Union[np.ndarray, torch.Tensor], k: int) -> np.ndarray:
    # Always use the local implementation. It matches the benchmark utility logic
    # (global top-k by |A_ij| on off-diagonal entries) and avoids tensor/ndarray
    # type mismatches.
    return _hard_adj_topk_global_local(A, k)


def _eval_dag_metrics_whole(G_true_struct: np.ndarray, G_hat: np.ndarray) -> Dict[str, float]:
    if eval_dag_metrics_whole is None:
        return _eval_dag_metrics_whole_local(G_true_struct, G_hat)
    out = eval_dag_metrics_whole(G_true_struct, G_hat)
    return {k: float(v) for k, v in out.items()}


def run_all_experiments_over_m(
    cfg_base: COSMOConfig,
    *,
    data_dir: Path,
    out_dir: Path,
    model_type: str,
    base_seed: int = 0,
    device: Optional[torch.device] = None,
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

    model_dir = out_dir / model_type
    model_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"MODEL_TYPE = {model_type}  |  output -> {model_dir}")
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

        group_dir = model_dir / f"d{d}_s0{s0}_er{er}_result"
        group_dir.mkdir(parents=True, exist_ok=True)
        group_log = group_dir / "run.log"

        with tee_to(group_log):
            print("\n" + "-" * 80)
            print(
                f"[GROUP] d={d}  s0={s0}  er={er}  "
                f"(#datasets total_m={len(m_list)} run_now={len(run_list)})"
            )
            print(f"[GROUP_LOG] -> {group_log}")
            print(f"[CFG_JSON] {json.dumps(_to_jsonable(asdict(cfg_base)), ensure_ascii=False)}")
            print(
                "[RESUME] "
                f"start_enabled={start_enabled} start_d={start_d} start_s0={start_s0} start_m={start_m} "
                f"start_inclusive={bool(start_inclusive)} skip_existing={bool(skip_existing)}"
            )
            print("-" * 80)

            for idx, (mid, dataset_path) in enumerate(run_list, start=1):
                m_dir = group_dir / f"m={mid}"
                metrics_path = m_dir / "metrics.json"
                result_path = m_dir / "result.pt"
                m_dir.mkdir(parents=True, exist_ok=True)

                if skip_existing and metrics_path.exists() and result_path.exists():
                    print("\n" + "." * 80)
                    print(f"[SKIP] m={mid} existing -> {dataset_path.name}")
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

                set_all_seeds(seed)
                model = COSMOTorch(cfg_base)
                _ = model.fit(X, device=device)
                W_est = model.get_weighted_adjacency_matrix()
                G_est = model.get_adjacency_matrix().astype(int)
                m_raw = _eval_dag_metrics_whole(G_true_struct, G_est)

                A_topk = _hard_adj_topk_global(W_est, k=int(s0))
                G_hat_topk = (A_topk != 0).astype(int)
                m_topk = _eval_dag_metrics_whole(G_true_struct, G_hat_topk)

                metrics_payload = {
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "m": int(mid),
                    "seed": int(seed),
                    "dataset_path": str(dataset_path),
                    "cov_cond": float(cov_cond),
                    "model_type": model_type,
                    "cfg_used": _to_jsonable(asdict(cfg_base)),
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
                        "cfg_used": _to_jsonable(asdict(cfg_base)),
                        "metrics_raw": m_raw,
                        "metrics_topk": m_topk,
                        "A_est": torch.tensor(W_est),
                        "A_topk": torch.tensor(A_topk),
                        "W_est": torch.tensor(W_est),
                        "G_est": torch.tensor(G_est),
                        "history": model.history_,
                        "execution_time": model.execution_time_,
                    },
                    result_path,
                )

                _print_one(
                    f"[m={mid} | run_idx={idx}/{len(run_list)}] nnz_raw={int(G_est.sum())}",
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
                "num_m_expected": int(len(m_list)),
                "num_m_found": int(len(m_metrics_raw)),
                "missing_m": [int(x) for x in missing_m],
                "model_type": model_type,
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
            print(f"  log -> {group_log}")
            print(f"  per-m -> {group_dir}/m=*/(metrics.json,result.pt)")
            print("  summary -> summary.json")


def _infer_model_type(data_dir: Path, explicit: str) -> str:
    if explicit != "auto":
        return explicit
    s = str(data_dir).lower()
    if "nonlinear" in s or "mlp" in s:
        return "nonlinear"
    return "linear"


def _build_default_cfg(model_type: str) -> COSMOConfig:
    hidden_size = None if model_type == "linear" else [10]
    return COSMOConfig(
        threshold=0.3,
        force_dag=False,
        batch_size=64,
        max_epochs=2000,
        early_stop=False,
        convergence_tol=1e-6,
        convergence_interval=100,
        learning_rate=3.1622776601683795e-3,
        l1_adj_reg=3.1622776601683794e-4,
        l2_adj_reg=2.23606797749979e-3,
        priority_reg=1.7320508075688772e-3,
        hidden_size=hidden_size,
        init_temperature=0.45,
        temperature=7.071067811865475e-4,
        shift=1e-2,
        hard_threshold=False,
        anneal="cosine",
        symmetric=False,
        normalize=True,
        dtype="float64",
        verbose=True,
        log_every=100,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "COSMO runner without PyTorch Lightning. The math follows the public repo, "
            "while the experiment layout follows your benchmark runner style."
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
    parser.add_argument("--out-dir", type=Path, default=Path("cosmo_output"), help="output root folder")
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0 ... (default: auto)")
    parser.add_argument("--base-seed", type=int, default=0)

    parser.add_argument(
        "--model-type",
        type=str,
        default="auto",
        choices=["auto", "linear", "nonlinear"],
        help="auto infers from data-dir; nonlinear uses hidden_size=[10] by default",
    )

    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None, help="if set, use this er when filename lacks er=")

    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='comma list like "1,2,3,4,5"')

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
        help="Skip running a dataset if both metrics.json and result.pt already exist for that m.",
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

    model_type = _infer_model_type(args.data_dir.resolve(), args.model_type)
    cfg = _build_default_cfg(model_type)

    overrides: Dict[str, Any] = {}
    overrides.update(_load_json_overrides(args.cfg_json))
    overrides.update(_parse_kv_overrides(args.cfg))
    cfg = apply_cfg_overrides(cfg, overrides)

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    full_log = out_root / f"full_{model_type}.log"

    with tee_to(full_log):
        print(f"[INFO] data_dir={args.data_dir.resolve()} out_dir={out_root} device={device}")
        print(
            f"[INFO] model_type={model_type} only_m={only_m} "
            f"only_d={args.only_d} only_s0={args.only_s0} only_er={args.only_er}"
        )
        print(
            f"[INFO] resume: start_d={args.start_d} start_s0={args.start_s0} start_m={args.start_m} "
            f"start_inclusive={bool(args.start_inclusive)} skip_existing={bool(args.skip_existing)}"
        )
        print(f"[INFO] recursive={bool(args.recursive)} default_er={args.default_er}")
        print(f"[INFO] cfg JSON: {json.dumps(_to_jsonable(asdict(cfg)), ensure_ascii=False)}")

        run_all_experiments_over_m(
            cfg,
            data_dir=args.data_dir.resolve(),
            out_dir=out_root,
            model_type=model_type,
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
        )

    print(f"log saved to: {full_log}")


if __name__ == "__main__":
    main()
