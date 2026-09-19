
from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from golem_alg_torch import golem, postprocess, save_json, to_numpy

try:
    from utils import hard_adj_topk_global, eval_dag_metrics_whole  # type: ignore
except Exception:
    try:
        from dag_utils import hard_adj_topk_global, eval_dag_metrics_whole  # type: ignore
    except Exception:
        hard_adj_topk_global = None
        eval_dag_metrics_whole = None


_RE_D = re.compile(r"(?:^|_)d=(\d+)(?:_|\.|$)")
_RE_S0 = re.compile(r"(?:^|_)s0=(\d+)(?:_|\.|$)")
_RE_ER = re.compile(r"(?:^|_)er=(\d+)(?:_|\.|$)")
_RE_M = re.compile(r"(?:^|_)m=(\d+)(?:_|\.|$)")


class _Tee:
    def __init__(self, *streams: Any) -> None:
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
    sys.stdout = _Tee(old_out, f)  # type: ignore[assignment]
    sys.stderr = _Tee(old_err, f)  # type: ignore[assignment]
    try:
        yield
    finally:
        sys.stdout = old_out
        sys.stderr = old_err
        f.close()


def _parse_int(pattern: re.Pattern[str], text: str, default: Optional[int]) -> Optional[int]:
    match = pattern.search(text)
    if match is None:
        return default
    return int(match.group(1))


def infer_er_from_d_s0(d: int, s0: int) -> int:
    if d <= 0:
        raise ValueError(f"d must be positive, got {d}")
    return max(1, int(round(float(s0) / float(d))))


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


def filter_items(
    items: Sequence[Tuple[int, int, int, int, Path]],
    *,
    d_values: Optional[Iterable[int]] = None,
    s0_values: Optional[Iterable[int]] = None,
    m_values: Optional[Iterable[int]] = None,
) -> List[Tuple[int, int, int, int, Path]]:
    d_set = None if d_values is None else set(int(x) for x in d_values)
    s0_set = None if s0_values is None else set(int(x) for x in s0_values)
    m_set = None if m_values is None else set(int(x) for x in m_values)

    out: List[Tuple[int, int, int, int, Path]] = []
    for d, s0, er, mid, p in items:
        if d_set is not None and d not in d_set:
            continue
        if s0_set is not None and s0 not in s0_set:
            continue
        if m_set is not None and mid not in m_set:
            continue
        out.append((d, s0, er, mid, p))
    return out


def dataset_meta_from_payload(dataset: Dict[str, Any]) -> Dict[str, Any]:
    keys = ["d", "s0", "m", "seed", "noise_scale", "graph_type", "sample_num", "sem_type"]
    meta: Dict[str, Any] = {}
    for key in keys:
        if key not in dataset:
            continue
        value = dataset[key]
        if isinstance(value, torch.Tensor):
            meta[key] = value.item() if value.numel() == 1 else value.detach().cpu().tolist()
        else:
            meta[key] = value
    return meta


@torch.no_grad()
def compute_cov_cond(X: torch.Tensor, eps: float = 1e-12) -> float:
    Xc = X - X.mean(0, keepdim=True)
    n = int(Xc.shape[0])
    cov = (Xc.T @ Xc) / float(max(n, 1))
    s = torch.linalg.svdvals(cov)
    return float(s.max().item() / s.min().clamp_min(eps).item())


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _hard_adj_topk_global_local(A: torch.Tensor, k: int) -> torch.Tensor:
    d = A.shape[0]
    device = A.device
    offdiag = ~torch.eye(d, dtype=torch.bool, device=device)
    scores = A.abs().masked_fill(~offdiag, 0.0)
    flat = scores.view(-1)
    nnz = int((flat > 0).sum().item())
    if nnz == 0 or k <= 0:
        return torch.zeros_like(A)
    k_eff = min(int(k), nnz)
    _, idx = torch.topk(flat, k=k_eff, largest=True)
    keep = torch.zeros_like(flat, dtype=torch.bool)
    keep[idx] = True
    A_topk = torch.zeros_like(A)
    A_topk.view(-1)[keep] = A.view(-1)[keep]
    A_topk = A_topk.masked_fill(~offdiag, 0.0)
    return A_topk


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

    offdiag = ~np.eye(d, dtype=bool)
    T = B_true & offdiag
    P = B_pred & offdiag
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
        "shd_directed_edgewise": float(shd_directed_edgewise),
    }


def _hard_adj_topk_global(A: torch.Tensor, k: int) -> torch.Tensor:
    if hard_adj_topk_global is None:
        return _hard_adj_topk_global_local(A, k)
    out = hard_adj_topk_global(A, k=int(k))
    return out if isinstance(out, torch.Tensor) else torch.as_tensor(out, dtype=A.dtype, device=A.device)


def _eval_dag_metrics_whole(G_true_struct: np.ndarray, G_hat: np.ndarray) -> Dict[str, float]:
    if eval_dag_metrics_whole is None:
        return _eval_dag_metrics_whole_local(G_true_struct, G_hat)
    out = eval_dag_metrics_whole(G_true_struct, G_hat)
    return {k: float(v) for k, v in out.items()}


def _metrics_mean_std(metrics_list: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    if len(metrics_list) == 0:
        return {}, {}
    keys = sorted(metrics_list[0].keys())
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for k in keys:
        arr = np.array([float(m[k]) for m in metrics_list], dtype=np.float64)
        mean[k] = float(np.mean(arr))
        std[k] = float(np.std(arr))
    return mean, std


def _load_dataset(dataset_path: Path, dtype: torch.dtype, transpose_w_true: bool) -> Tuple[torch.Tensor, np.ndarray, Dict[str, Any]]:
    try:
        dataset = torch.load(dataset_path, map_location="cpu", weights_only=False)
    except TypeError:
        dataset = torch.load(dataset_path, map_location="cpu")
    if "X" not in dataset or "W_true" not in dataset:
        raise KeyError(f"Dataset {dataset_path} must contain keys 'X' and 'W_true'.")
    X = dataset["X"].detach().cpu().to(dtype=dtype) if isinstance(dataset["X"], torch.Tensor) else torch.as_tensor(dataset["X"], dtype=dtype)
    W_true = to_numpy(dataset["W_true"]).astype(np.float64)
    np.fill_diagonal(W_true, 0.0)
    if transpose_w_true:
        W_true = W_true.T
    return X, W_true, dataset_meta_from_payload(dataset)


def _collect_group_metrics_from_disk(group_dir: Path, m_list: Sequence[Tuple[int, Path]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
    raw_list: List[Dict[str, Any]] = []
    topk_list: List[Dict[str, Any]] = []
    proc_list: List[Dict[str, Any]] = []
    missing_m: List[int] = []

    for mid, _ in m_list:
        metrics_path = group_dir / f"m={mid}" / "metrics.json"
        if not metrics_path.exists():
            missing_m.append(int(mid))
            continue
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            missing_m.append(int(mid))
            continue
        if "raw" not in payload or "topk" not in payload or "processed" not in payload:
            missing_m.append(int(mid))
            continue
        raw_list.append({k: float(v) for k, v in payload["raw"].items()})
        topk_list.append({k: float(v) for k, v in payload["topk"].items()})
        proc_list.append({k: float(v) for k, v in payload["processed"].items()})

    return raw_list, topk_list, proc_list, missing_m


def _run_mode_once(
    *,
    tag: str,
    X: torch.Tensor,
    W_true: np.ndarray,
    m_dir: Path,
    dataset_path: Path,
    d: int,
    s0: int,
    er: int,
    mid: int,
    cov_cond: float,
    args: argparse.Namespace,
    B_init: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if tag == "ev":
        lambda_1 = args.ev_lambda_1
        lambda_2 = args.ev_lambda_2
        equal_variances = True
    elif tag == "nv":
        lambda_1 = args.nv_lambda_1
        lambda_2 = args.nv_lambda_2
        equal_variances = False
    else:
        raise ValueError(f"Unsupported mode: {tag}")

    B_est = golem(
        X,
        lambda_1=lambda_1,
        lambda_2=lambda_2,
        equal_variances=equal_variances,
        num_iter=args.num_iter,
        learning_rate=args.learning_rate,
        seed=args.seed,
        checkpoint_iter=args.checkpoint_iter,
        output_dir=m_dir,
        B_init=B_init,
        device=args.device,
        dtype=getattr(torch, args.dtype),
        faithful_repo_l1=args.faithful_repo_l1,
        verbose=not args.quiet,
    )

    B_est_t = torch.as_tensor(np.asarray(B_est), dtype=getattr(torch, args.dtype))
    B_processed = postprocess(B_est, graph_thres=args.graph_thres)
    B_processed_t = torch.as_tensor(np.asarray(B_processed), dtype=getattr(torch, args.dtype))
    B_topk_t = _hard_adj_topk_global(B_est_t, k=int(s0))

    G_true_struct = (W_true != 0)
    G_raw = (B_est_t.detach().cpu().numpy() != 0).astype(int)
    G_topk = (B_topk_t.detach().cpu().numpy() != 0).astype(int)
    G_processed = (B_processed_t.detach().cpu().numpy() != 0).astype(int)

    m_raw = _eval_dag_metrics_whole(G_true_struct, G_raw)
    m_topk = _eval_dag_metrics_whole(G_true_struct, G_topk)
    m_processed = _eval_dag_metrics_whole(G_true_struct, G_processed)

    cfg_used = {
        "mode": tag,
        "equal_variances": equal_variances,
        "lambda_1": lambda_1,
        "lambda_2": lambda_2,
        "num_iter": args.num_iter,
        "learning_rate": args.learning_rate,
        "checkpoint_iter": args.checkpoint_iter,
        "graph_thres": args.graph_thres,
        "device": args.device,
        "dtype": args.dtype,
        "faithful_repo_l1": args.faithful_repo_l1,
        "nv_warm_start": args.nv_warm_start,
    }

    metrics_payload = {
        "d": int(d),
        "s0": int(s0),
        "er": int(er),
        "m": int(mid),
        "seed": int(args.seed),
        "dataset_path": str(dataset_path),
        "cov_cond": float(cov_cond),
        "mode": tag,
        "cfg_used": cfg_used,
        "raw": {k: float(v) for k, v in m_raw.items()},
        "topk": {k: float(v) for k, v in m_topk.items()},
        "processed": {k: float(v) for k, v in m_processed.items()},
    }
    save_json(m_dir / "metrics.json", metrics_payload)

    torch.save(
        {
            "d": int(d),
            "s0": int(s0),
            "er": int(er),
            "m": int(mid),
            "seed": int(args.seed),
            "dataset_path": str(dataset_path),
            "cov_cond": float(cov_cond),
            "cfg_used": cfg_used,
            "metrics_raw": m_raw,
            "metrics_topk": m_topk,
            "metrics_processed": m_processed,
            "B_est": B_est_t.cpu(),
            "B_topk": B_topk_t.cpu(),
            "B_processed": B_processed_t.cpu(),
            "W_true": torch.from_numpy(np.asarray(W_true)).cpu(),
        },
        m_dir / "result.pt",
    )

    print(
        f"[m={mid} | mode={tag}] "
        f"RAW(shd={m_raw['shd_structural']:.4g}, f1={m_raw['f1']:.4g}) "
        f"TOPK(shd={m_topk['shd_structural']:.4g}, f1={m_topk['f1']:.4g}) "
        f"PROC(shd={m_processed['shd_structural']:.4g}, f1={m_processed['f1']:.4g})",
        flush=True,
    )

    return {"raw": m_raw, "topk": m_topk, "processed": m_processed}


def _run_group(
    *,
    mode: str,
    group_key: Tuple[int, int, int],
    m_list: Sequence[Tuple[int, Path]],
    output_root: Path,
    args: argparse.Namespace,
) -> None:
    d, s0, er = group_key
    group_dir = output_root / mode / f"d{d}_s0{s0}_er{er}_result"
    group_dir.mkdir(parents=True, exist_ok=True)
    group_log = group_dir / "run.log"

    with tee_to(group_log):
        print("-" * 80)
        print(f"[GROUP] mode={mode} d={d} s0={s0} er={er} num_m={len(m_list)}")
        print(f"[GROUP_LOG] -> {group_log}")
        print(
            f"[CFG] num_iter={args.num_iter} lr={args.learning_rate} checkpoint_iter={args.checkpoint_iter} "
            f"graph_thres={args.graph_thres} device={args.device} dtype={args.dtype} "
            f"faithful_repo_l1={args.faithful_repo_l1} nv_warm_start={args.nv_warm_start}"
        )
        print("-" * 80)

        for mid, dataset_path in m_list:
            m_dir = group_dir / f"m={mid}"
            metrics_path = m_dir / "metrics.json"
            result_path = m_dir / "result.pt"
            if args.skip_existing and metrics_path.exists() and result_path.exists():
                print(f"[SKIP] m={mid} existing -> {dataset_path.name}")
                continue

            m_dir.mkdir(parents=True, exist_ok=True)
            print(f"[DATA] m={mid} path={dataset_path.name}")
            X, W_true, meta = _load_dataset(dataset_path, getattr(torch, args.dtype), args.transpose_w_true)
            cov_cond = compute_cov_cond(X)
            print(f"[COV_COND] {cov_cond:.6e}")

            save_json(
                m_dir / "dataset_meta.json",
                {"dataset_path": str(dataset_path), **meta, "keys": sorted(list(meta.keys()))},
            )

            B_init = None
            if mode == "nv" and args.nv_warm_start:
                B_init = golem(
                    X,
                    lambda_1=args.ev_lambda_1,
                    lambda_2=args.ev_lambda_2,
                    equal_variances=True,
                    num_iter=args.num_iter,
                    learning_rate=args.learning_rate,
                    seed=args.seed,
                    checkpoint_iter=None,
                    output_dir=None,
                    B_init=None,
                    device=args.device,
                    dtype=getattr(torch, args.dtype),
                    faithful_repo_l1=args.faithful_repo_l1,
                    verbose=False,
                )

            _run_mode_once(
                tag=mode,
                X=X,
                W_true=W_true,
                m_dir=m_dir,
                dataset_path=dataset_path,
                d=int(meta.get("d", d)),
                s0=int(meta.get("s0", s0)),
                er=int(er),
                mid=int(meta.get("m", mid)),
                cov_cond=float(cov_cond),
                args=args,
                B_init=B_init,
            )

        raw_list, topk_list, proc_list, missing_m = _collect_group_metrics_from_disk(group_dir, m_list)
        raw_mean, raw_std = _metrics_mean_std(raw_list)
        topk_mean, topk_std = _metrics_mean_std(topk_list)
        proc_mean, proc_std = _metrics_mean_std(proc_list)

        summary = {
            "d": int(d),
            "s0": int(s0),
            "er": int(er),
            "mode": mode,
            "num_m_expected": int(len(m_list)),
            "num_m_found": int(len(raw_list)),
            "missing_m": [int(x) for x in missing_m],
            "raw_mean": raw_mean,
            "raw_std": raw_std,
            "topk_mean": topk_mean,
            "topk_std": topk_std,
            "processed_mean": proc_mean,
            "processed_std": proc_std,
        }
        save_json(group_dir / "summary.json", summary)
        print(f"Saved group dir: {group_dir}")
        print(f"  per-m -> {group_dir}/m=*/(metrics.json,result.pt)")
        print(f"  summary -> {group_dir / 'summary.json'}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PyTorch GOLEM on your .pt datasets.")
    parser.add_argument("--data_dir", type=str, default="/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear")
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default_er", type=int, default=None)
    parser.add_argument("--d_values", type=int, nargs="*", default=None)
    parser.add_argument("--s0_values", type=int, nargs="*", default=None)
    parser.add_argument("--m_values", type=int, nargs="*", default=None)
    parser.add_argument("--mode", choices=["ev", "nv", "both"], default="ev")
    parser.add_argument("--nv_warm_start", dest="nv_warm_start", action="store_true")
    parser.add_argument("--no_nv_warm_start", dest="nv_warm_start", action="store_false")
    parser.set_defaults(nv_warm_start=True)
    parser.add_argument("--skip_existing", action="store_true")

    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_iter", type=int, default=100000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--checkpoint_iter", type=int, default=5000)
    parser.add_argument("--graph_thres", type=float, default=0.3)
    parser.add_argument("--transpose_w_true", action="store_true")

    parser.add_argument("--faithful_repo_l1", dest="faithful_repo_l1", action="store_true")
    parser.add_argument("--elementwise_l1", dest="faithful_repo_l1", action="store_false")
    parser.set_defaults(faithful_repo_l1=True)

    parser.add_argument("--ev_lambda_1", type=float, default=2e-2)
    parser.add_argument("--ev_lambda_2", type=float, default=5.0)
    parser.add_argument("--nv_lambda_1", type=float, default=2e-3)
    parser.add_argument("--nv_lambda_2", type=float, default=5.0)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if args.dataset_path is not None:
        p = Path(args.dataset_path)
        name = p.name
        d = _parse_int(_RE_D, name, None)
        s0 = _parse_int(_RE_S0, name, None)
        mid = _parse_int(_RE_M, name, None)
        er = _parse_int(_RE_ER, name, None)
        if d is None or s0 is None or mid is None:
            raise ValueError("dataset_path filename must include d=..., s0=..., m=...")
        if er is None:
            er = int(args.default_er) if args.default_er is not None else infer_er_from_d_s0(int(d), int(s0))
        dataset_items = [(int(d), int(s0), int(er), int(mid), p)]
    else:
        dataset_items = find_datasets(Path(args.data_dir), recursive=args.recursive, default_er=args.default_er)
        dataset_items = filter_items(dataset_items, d_values=args.d_values, s0_values=args.s0_values, m_values=args.m_values)

    if len(dataset_items) == 0:
        raise FileNotFoundError("No dataset files were selected. Check data_dir / filters.")

    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    for d, s0, er, mid, p in dataset_items:
        groups.setdefault((d, s0, er), []).append((mid, p))
    for key in groups:
        groups[key].sort(key=lambda x: x[0])

    modes = [args.mode] if args.mode != "both" else ["ev", "nv"]
    all_results: List[Dict[str, Any]] = []

    for mode in modes:
        for group_key in sorted(groups.keys()):
            _run_group(mode=mode, group_key=group_key, m_list=groups[group_key], output_root=output_root, args=args)
            d, s0, er = group_key
            all_results.append({"mode": mode, "d": d, "s0": s0, "er": er, "group_dir": str(output_root / mode / f"d{d}_s0{s0}_er{er}_result")})

    save_json(output_root / "all_results_summary.json", {"results": all_results})
    if not args.quiet:
        print(f"Finished. Summary saved to {output_root / 'all_results_summary.json'}")


if __name__ == "__main__":
    main()
