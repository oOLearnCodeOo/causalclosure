from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sdcd_obs import SDCDObservational, compute_cov_cond, topk_dag_from_scores

try:
    from utils import eval_dag_metrics_whole  # type: ignore
except Exception:
    try:
        from dag_utils import eval_dag_metrics_whole  # type: ignore
    except Exception:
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


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _parse_json_or_kv_list(items: Optional[List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not items:
        return out
    for item in items:
        t = item.strip()
        if not t:
            continue
        if t.startswith("{"):
            out.update(json.loads(t))
            continue
        if "=" not in t:
            raise ValueError(f"Bad override: {item}. Use key=value or a JSON object.")
        k, v = t.split("=", 1)
        k = k.strip()
        v = v.strip()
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


def _eval_dag_metrics_whole_local(G_true_struct: np.ndarray, G_hat: np.ndarray) -> Dict[str, float]:
    def _to_bool_adj(Gin, thr=0.5):
        A = np.array(Gin, dtype=float)
        B = (A > thr)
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

    offdiag = ~np.eye(d, dtype=bool)
    T = B_true & offdiag
    P = B_pred & offdiag

    tp_dir = int(np.sum(P & T))
    fp_dir = int(np.sum(P & (~T)))
    fn_dir = int(np.sum((~P) & T))
    tn_dir = int(np.sum((~P) & (~T)))
    pred_size_dir = int(np.sum(P))

    prec_dir = tp_dir / (tp_dir + fp_dir + 1e-12)
    rec_dir = tp_dir / (tp_dir + fn_dir + 1e-12)
    f1_dir = 2.0 * prec_dir * rec_dir / (prec_dir + rec_dir + 1e-12)

    fdr_dir = fp_dir / max(pred_size_dir, 1)
    tpr_dir = tp_dir / max(tp_dir + fn_dir, 1)
    fpr_dir = fp_dir / max(fp_dir + tn_dir, 1)

    shd_directed_edgewise = int(np.sum(np.abs(T.astype(int) - P.astype(int))))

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
        "tp_dir": float(tp_dir),
        "fp_dir": float(fp_dir),
        "fn_dir": float(fn_dir),
        "tn_dir": float(tn_dir),
        "pred_size_dir": float(pred_size_dir),
        "prec_dir": float(prec_dir),
        "rec_dir": float(rec_dir),
        "f1_dir": float(f1_dir),
        "fdr_dir": float(fdr_dir),
        "tpr_dir": float(tpr_dir),
        "fpr_dir": float(fpr_dir),
        "shd_directed_edgewise": float(shd_directed_edgewise),
    }


def _eval_dag_metrics_whole(G_true_struct: np.ndarray, G_hat: np.ndarray) -> Dict[str, float]:
    if eval_dag_metrics_whole is None:
        return _eval_dag_metrics_whole_local(G_true_struct, G_hat)
    out = eval_dag_metrics_whole(G_true_struct, G_hat)
    return {k: float(v) for k, v in out.items()}


def _print_metrics(header: str, m_raw: Dict[str, Any], m_topk: Dict[str, Any]) -> None:
    print(header)
    print(
        f"  RAW : shd={m_raw['shd_structural']} f1={m_raw['f1']:.4g} "
        f"tp={m_raw['tp']} fp={m_raw['fp']} fn={m_raw['fn']} "
        f"pred_und={m_raw['pred_size_und']} reversed={m_raw['reversed']} "
        f"dshd={m_raw['shd_directed_edgewise']}"
    )
    print(
        f"  TOPK: shd={m_topk['shd_structural']} f1={m_topk['f1']:.4g} "
        f"tp={m_topk['tp']} fp={m_topk['fp']} fn={m_topk['fn']} "
        f"pred_und={m_topk['pred_size_und']} reversed={m_topk['reversed']} "
        f"dshd={m_topk['shd_directed_edgewise']}"
    )


def _stack_metrics(metrics_list: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    if len(metrics_list) == 0:
        return {}
    keys = sorted(metrics_list[0].keys())
    return {k: np.array([float(m[k]) for m in metrics_list], dtype=np.float64) for k in keys}


def _mean_std(per_key: Dict[str, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float]]:
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for k, v in per_key.items():
        mean[k] = float(np.mean(v))
        std[k] = float(np.std(v))
    return mean, std


def _load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] Failed to load JSON: {path} ({e})")
        return None


def _collect_group_metrics_from_disk(
    out_group_dir: Path,
    group_items_all: Sequence[Tuple[int, Path]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int], List[int]]:
    raw_metrics_all: List[Dict[str, Any]] = []
    topk_metrics_all: List[Dict[str, Any]] = []
    found_m: List[int] = []
    missing_m: List[int] = []

    for mid, _ in group_items_all:
        metrics_path = out_group_dir / f"m={mid}" / "metrics.json"
        if not metrics_path.exists():
            missing_m.append(int(mid))
            continue

        payload = _load_json_file(metrics_path)
        if payload is None or ("raw" not in payload) or ("topk" not in payload):
            missing_m.append(int(mid))
            continue

        try:
            raw_metrics_all.append({k: float(v) for k, v in payload["raw"].items()})
            topk_metrics_all.append({k: float(v) for k, v in payload["topk"].items()})
            found_m.append(int(mid))
        except Exception as e:
            print(f"[WARN] Bad metrics payload in {metrics_path}: {e}")
            missing_m.append(int(mid))

    return raw_metrics_all, topk_metrics_all, found_m, missing_m


def _should_run_after_start(
    d: int,
    s0: int,
    mid: int,
    *,
    start_d: Optional[int],
    start_s0: Optional[int],
    start_m: Optional[int],
) -> bool:
    """
    Resume by dataset ordering (d, s0, m).

    User requested: start_m means inclusive, i.e. run m >= start_m in the start group.
    """
    resume_enabled = (start_d is not None) and (start_s0 is not None) and (start_m is not None)
    if not resume_enabled:
        return True

    cur_group = (int(d), int(s0))
    start_group = (int(start_d), int(start_s0))

    if cur_group > start_group:
        return True
    if cur_group < start_group:
        return False

    return int(mid) >= int(start_m)


def run_group(
    group_items: List[Tuple[int, Path]],
    *,
    d: int,
    s0: int,
    er: int,
    out_group_dir: Path,
    device: torch.device,
    repo_root: Optional[str],
    base_seed: int,
    model_variance_flavor: str,
    standard_scale: bool,
    use_gumbel: bool,
    val_fraction: float,
    log_wandb: bool,
    finetune: bool,
    verbose: bool,
    skip_stage1: bool,
    warm_start: bool,
    skip_masking: bool,
    stage1_kwargs: Dict[str, Any],
    stage2_kwargs: Dict[str, Any],
    model_kwargs: Dict[str, Any],
    train_kwargs: Dict[str, Any],
    skip_existing: bool,
    start_d: Optional[int],
    start_s0: Optional[int],
    start_m: Optional[int],
) -> None:
    out_group_dir.mkdir(parents=True, exist_ok=True)
    group_log = out_group_dir / "run.log"

    candidate_items: List[Tuple[int, Path]] = [
        (mid, p)
        for (mid, p) in group_items
        if _should_run_after_start(
            int(d),
            int(s0),
            int(mid),
            start_d=start_d,
            start_s0=start_s0,
            start_m=start_m,
        )
    ]

    run_items: List[Tuple[int, Path]] = []
    skipped_existing_count = 0
    for mid, p in candidate_items:
        metrics_path = out_group_dir / f"m={mid}" / "metrics.json"
        result_path = out_group_dir / f"m={mid}" / "result.pt"
        already_done = metrics_path.exists() and result_path.exists()
        if skip_existing and already_done:
            skipped_existing_count += 1
            continue
        run_items.append((mid, p))

    with tee_to(group_log):
        print("-" * 80)
        print(
            f"[GROUP] d={d} s0={s0} er={er} "
            f"total_m={len(group_items)} candidate_now={len(candidate_items)} run_now={len(run_items)}"
        )
        print(f"[GROUP_LOG] -> {group_log}")
        print(
            f"[MODEL] model_variance_flavor={model_variance_flavor} standard_scale={standard_scale} "
            f"use_gumbel={use_gumbel} skip_stage1={skip_stage1} warm_start={warm_start} "
            f"skip_masking={skip_masking} finetune={finetune} val_fraction={val_fraction}"
        )
        print(
            f"[RESUME] start_d={start_d} start_s0={start_s0} start_m={start_m} "
            f"(start_m is inclusive, i.e. m >= start_m in the start group) "
            f"skip_existing={skip_existing} skipped_existing_count={skipped_existing_count}"
        )
        print(f"[STAGE1_KWARGS] {json.dumps(_to_jsonable(stage1_kwargs), ensure_ascii=False)}")
        print(f"[STAGE2_KWARGS] {json.dumps(_to_jsonable(stage2_kwargs), ensure_ascii=False)}")
        print(f"[MODEL_KWARGS]  {json.dumps(_to_jsonable(model_kwargs), ensure_ascii=False)}")
        print(f"[TRAIN_KWARGS]  {json.dumps(_to_jsonable(train_kwargs), ensure_ascii=False)}")
        print("-" * 80)

        if len(run_items) == 0:
            print("[SKIP_GROUP] No pending datasets after resume/skip_existing filters.")

        for run_idx, (mid, dataset_path) in enumerate(run_items, start=1):
            m_dir = out_group_dir / f"m={mid}"
            m_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = m_dir / "metrics.json"
            result_path = m_dir / "result.pt"
            meta_path = m_dir / "dataset_meta.json"

            print("." * 80)
            print(f"[DATA] m={mid} path={dataset_path.name} run_idx={run_idx}/{len(run_items)}")
            print("." * 80)

            seed = int(base_seed + 1000 * mid + 10 * d + s0)
            set_all_seeds(seed)

            dataset = torch.load(dataset_path, map_location="cpu")
            X = dataset["X"].float()
            W_true = dataset["W_true"].float()
            np.fill_diagonal(W_true.numpy(), 0.0)

            cov_cond = compute_cov_cond(X)
            print(f"[COV_COND] {cov_cond:.6e}")

            model = SDCDObservational(
                model_variance_flavor=model_variance_flavor,
                standard_scale=standard_scale,
                use_gumbel=use_gumbel,
                repo_root=repo_root,
            )

            model.train_observational(
                X,
                B_true=W_true.numpy().astype(int),
                val_fraction=val_fraction,
                log_wandb=log_wandb,
                finetune=finetune,
                stage1_kwargs=stage1_kwargs or None,
                stage2_kwargs=stage2_kwargs or None,
                model_kwargs=model_kwargs or None,
                train_kwargs=train_kwargs or None,
                verbose=verbose,
                device=device,
                skip_stage1=skip_stage1,
                warm_start=warm_start,
                skip_masking=skip_masking,
            )

            A_raw = model.get_adjacency_matrix(False)
            A_threshold = model.get_adjacency_matrix(True).astype(int)
            A_topk = topk_dag_from_scores(A_raw, k=int(s0)).astype(int)

            G_true_struct = (W_true.numpy() != 0)
            m_raw = _eval_dag_metrics_whole(G_true_struct, A_threshold)
            m_topk = _eval_dag_metrics_whole(G_true_struct, A_topk)

            meta_payload = {
                "dataset_path": str(dataset_path),
                "d": int(d),
                "s0": int(s0),
                "er": int(er),
                "m": int(mid),
                "seed": int(seed),
                "cov_cond": float(cov_cond),
                "model_variance_flavor": model_variance_flavor,
                "standard_scale": bool(standard_scale),
                "use_gumbel": bool(use_gumbel),
                "skip_stage1": bool(skip_stage1),
                "warm_start": bool(warm_start),
                "skip_masking": bool(skip_masking),
                "finetune": bool(finetune),
                "threshold": float(model.threshold),
                "runtime_seconds": model.runtime_seconds,
                "stage1_kwargs": _to_jsonable(stage1_kwargs),
                "stage2_kwargs": _to_jsonable(stage2_kwargs),
                "model_kwargs": _to_jsonable(model_kwargs),
                "train_kwargs": _to_jsonable(train_kwargs),
                "dataset_meta": {
                    k: _to_jsonable(v)
                    for k, v in dataset.items()
                    if k not in {"X", "W_true", "G_obs", "Mask"}
                },
            }
            meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

            metrics_payload = {
                **{k: v for k, v in meta_payload.items() if k != "dataset_meta"},
                "raw": {k: float(v) for k, v in m_raw.items()},
                "topk": {k: float(v) for k, v in m_topk.items()},
            }
            metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

            torch.save(
                {
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "m": int(mid),
                    "seed": int(seed),
                    "dataset_path": str(dataset_path),
                    "cov_cond": float(cov_cond),
                    "model_variance_flavor": model_variance_flavor,
                    "standard_scale": bool(standard_scale),
                    "use_gumbel": bool(use_gumbel),
                    "skip_stage1": bool(skip_stage1),
                    "warm_start": bool(warm_start),
                    "skip_masking": bool(skip_masking),
                    "finetune": bool(finetune),
                    "threshold": float(model.threshold),
                    "runtime_seconds": model.runtime_seconds,
                    "stage1_kwargs": stage1_kwargs,
                    "stage2_kwargs": stage2_kwargs,
                    "model_kwargs": model_kwargs,
                    "train_kwargs": train_kwargs,
                    "metrics_raw": m_raw,
                    "metrics_topk": m_topk,
                    "A_raw": torch.tensor(A_raw),
                    "A_threshold": torch.tensor(A_threshold),
                    "A_topk": torch.tensor(A_topk),
                    "W_true": W_true.cpu(),
                    "mask_stage1": None if model.mask is None else torch.tensor(model.mask),
                },
                result_path,
            )

            _print_metrics(
                f"[m={mid} | run_idx={run_idx}/{len(run_items)} | threshold={model.threshold:g}]",
                m_raw,
                m_topk,
            )

        raw_metrics_all, topk_metrics_all, found_m, missing_m = _collect_group_metrics_from_disk(
            out_group_dir,
            group_items,
        )

        if len(found_m) > 0:
            raw_mean, raw_std = _mean_std(_stack_metrics(raw_metrics_all))
            topk_mean, topk_std = _mean_std(_stack_metrics(topk_metrics_all))
            summary = {
                "d": int(d),
                "s0": int(s0),
                "er": int(er),
                "num_m_expected": int(len(group_items)),
                "num_m_found": int(len(found_m)),
                "found_m": [int(x) for x in found_m],
                "missing_m": [int(x) for x in missing_m],
                "raw_mean": raw_mean,
                "raw_std": raw_std,
                "topk_mean": topk_mean,
                "topk_std": topk_std,
            }
            (out_group_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"[SUMMARY] found={len(found_m)}/{len(group_items)} m -> {found_m}")
            print(f"[SUMMARY] missing_m -> {missing_m if missing_m else []}")
            print(f"Saved group dir: {out_group_dir}")
        else:
            print("[SUMMARY] No usable metrics found on disk for this group.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SDCD on nonlinear .pt observational datasets.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "synthetic" / "gauss_nonlinear",
    )
    parser.add_argument("--dataset_path", type=Path, default=None)
    parser.add_argument("--output_root", type=Path, default=Path(__file__).resolve().parent / "sdcd_results_nonlinear")
    parser.add_argument("--sdcd_repo_root", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default_er", type=int, default=None)
    parser.add_argument("--base_seed", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")

    parser.add_argument("--d_values", type=int, nargs="*", default=None)
    parser.add_argument("--m_values", type=int, nargs="*", default=None)

    # resume by dataset ordering (d, s0, m)
    parser.add_argument("--start_d", type=int, default=None, help="Resume start group d")
    parser.add_argument("--start_s0", type=int, default=None, help="Resume start group s0")
    parser.add_argument("--start_m", type=int, default=None, help="Resume start dataset m (inclusive: m >= start_m)")

    parser.add_argument("--model_variance_flavor", type=str, default="nn", choices=["unit", "nn", "parameter"])
    parser.add_argument("--standard_scale", action="store_true")
    parser.add_argument("--use_gumbel", action="store_true")
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--log_wandb", action="store_true")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip_stage1", action="store_true")
    parser.add_argument("--warm_start", action="store_true")
    parser.add_argument("--skip_masking", action="store_true")

    parser.add_argument("--stage1", action="append", default=None)
    parser.add_argument("--stage2", action="append", default=None)
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--train", action="append", default=None)

    args = parser.parse_args()

    start_flags = [args.start_d is not None, args.start_s0 is not None, args.start_m is not None]
    if any(start_flags) and not all(start_flags):
        parser.error("--start_d, --start_s0, --start_m must be provided together")

    device = torch.device(args.device) if args.device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    stage1_kwargs = _parse_json_or_kv_list(args.stage1)
    stage2_kwargs = _parse_json_or_kv_list(args.stage2)
    model_kwargs = _parse_json_or_kv_list(args.model)
    train_kwargs = _parse_json_or_kv_list(args.train)

    if "num_layers" not in model_kwargs:
        model_kwargs["num_layers"] = 1
    if "dim_hidden" not in model_kwargs:
        model_kwargs["dim_hidden"] = 10

    if args.dataset_path is not None:
        p = args.dataset_path.resolve()
        d = _parse_int(_RE_D, p.name, None)
        s0 = _parse_int(_RE_S0, p.name, None)
        mid = _parse_int(_RE_M, p.name, None)
        er_raw = _parse_int(_RE_ER, p.name, None)
        if d is None or s0 is None or mid is None:
            raise ValueError(f"Could not parse d/s0/m from filename: {p.name}")
        er = int(er_raw) if er_raw is not None else (
            int(args.default_er) if args.default_er is not None else infer_er_from_d_s0(int(d), int(s0))
        )
        groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {
            (int(d), int(s0), int(er)): [(int(mid), p)]
        }
    else:
        items = find_datasets(args.data_dir.resolve(), recursive=args.recursive, default_er=args.default_er)
        groups = {}
        d_set = set(args.d_values) if args.d_values else None
        m_set = set(args.m_values) if args.m_values else None
        for d, s0, er, mid, p in items:
            if d_set is not None and int(d) not in d_set:
                continue
            if m_set is not None and int(mid) not in m_set:
                continue
            groups.setdefault((d, s0, er), []).append((mid, p))

    if not groups:
        raise ValueError("No dataset groups found.")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    resume_enabled = (args.start_d is not None) and (args.start_s0 is not None) and (args.start_m is not None)

    for (d, s0, er), group_items in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        group_items = sorted(group_items, key=lambda x: x[0])

        if resume_enabled and (int(d), int(s0)) < (int(args.start_d), int(args.start_s0)):
            continue

        group_dir = output_root / f"d{d}_s0{s0}_er{er}_result"
        run_group(
            group_items,
            d=d,
            s0=s0,
            er=er,
            out_group_dir=group_dir,
            device=device,
            repo_root=args.sdcd_repo_root,
            base_seed=int(args.base_seed),
            model_variance_flavor=args.model_variance_flavor,
            standard_scale=bool(args.standard_scale),
            use_gumbel=bool(args.use_gumbel),
            val_fraction=float(args.val_fraction),
            log_wandb=bool(args.log_wandb),
            finetune=bool(args.finetune),
            verbose=bool(args.verbose),
            skip_stage1=bool(args.skip_stage1),
            warm_start=bool(args.warm_start),
            skip_masking=bool(args.skip_masking),
            stage1_kwargs=stage1_kwargs,
            stage2_kwargs=stage2_kwargs,
            model_kwargs=model_kwargs,
            train_kwargs=train_kwargs,
            skip_existing=bool(args.skip_existing),
            start_d=args.start_d,
            start_s0=args.start_s0,
            start_m=args.start_m,
        )

    all_summary: List[Dict[str, Any]] = []
    for (d, s0, er), _ in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        group_dir = output_root / f"d{d}_s0{s0}_er{er}_result"
        summary_path = group_dir / "summary.json"
        if summary_path.exists():
            try:
                all_summary.append(json.loads(summary_path.read_text(encoding="utf-8")))
            except Exception as e:
                print(f"[WARN] Failed to load group summary: {summary_path} ({e})")

    (output_root / "all_results_summary.json").write_text(
        json.dumps(all_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved root summary -> {output_root / 'all_results_summary.json'}")


if __name__ == "__main__":
    main()