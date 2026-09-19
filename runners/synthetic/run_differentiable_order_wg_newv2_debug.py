from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

###### 64 float###########
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

#########################

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from differentiable_order_wg_newv2_debug import DagmaTorchLinearWGNewV2, DagmaWGNewV2Config

try:
    from utils import (
        hard_adj_topk_global as project_topk,
        eval_dag_metrics_whole as project_eval_metrics,
        sample_node_subset_orderinfo as project_sample_orderinfo,
        predicted_reach_violation_rate as project_predicted_reach_violation_rate,
        forbidden_direct_edge_rate as project_forbidden_direct_edge_rate,
    )
except Exception:
    try:
        from dag_utils import (
            hard_adj_topk_global as project_topk,
            eval_dag_metrics_whole as project_eval_metrics,
            sample_node_subset_orderinfo as project_sample_orderinfo,
            predicted_reach_violation_rate as project_predicted_reach_violation_rate,
            forbidden_direct_edge_rate as project_forbidden_direct_edge_rate,
        )
    except Exception:
        project_topk = None
        project_eval_metrics = None
        project_sample_orderinfo = None
        project_predicted_reach_violation_rate = None
        project_forbidden_direct_edge_rate = None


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


def find_datasets(data_dir: Path, *, recursive: bool = False, default_er: Optional[int] = None) -> List[Tuple[int, int, int, int, Path]]:
    files = sorted(data_dir.rglob("*.pt")) if recursive else sorted(data_dir.glob("*.pt"))
    out: List[Tuple[int, int, int, int, Path]] = []
    for p in files:
        name = p.name
        d = _parse_int(_RE_D, name, None)
        s0 = _parse_int(_RE_S0, name, None)
        mid = _parse_int(_RE_M, name, None)
        er_raw = _parse_int(_RE_ER, name, None)
        if d is None or s0 is None or mid is None:
            continue
        er = int(default_er) if (er_raw is None and default_er is not None) else infer_er_from_d_s0(int(d), int(s0)) if er_raw is None else int(er_raw)
        out.append((int(d), int(s0), int(er), int(mid), p))
    return out


def safe_torch_load(path: Path, map_location: Any = "cpu") -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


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


def _parse_str_values(args_list: Optional[List[str]], fallback: Optional[List[str]] = None) -> List[str]:
    vals: List[str] = []
    if args_list:
        for s in args_list:
            if s is None:
                continue
            for part in str(s).split(","):
                t = part.strip()
                if t:
                    vals.append(t)
    if vals:
        return vals
    return list(fallback) if fallback is not None else []


def _parse_bool_values(args_list: Optional[List[str]], fallback: Optional[List[bool]] = None) -> List[bool]:
    vals: List[bool] = []
    if args_list:
        for s in args_list:
            if s is None:
                continue
            for part in str(s).split(","):
                t = part.strip().lower()
                if not t:
                    continue
                if t in {"1", "true", "yes", "y", "t"}:
                    vals.append(True)
                elif t in {"0", "false", "no", "n", "f"}:
                    vals.append(False)
                else:
                    raise ValueError(f"Bad boolean token: {part}")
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
        parts = [p.strip() for p in t.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Bad --mu-pair '{s}'. Expected 'mu_init,mu_cycle'.")
        pairs.append((float(parts[0]), float(parts[1])))
    return pairs if pairs else [(float(mu_init), float(mu_cycle))]


def _resolve_group_mu_pair(args: argparse.Namespace, *, d: int, er: int) -> Tuple[float, float]:
    mu_init = float(args.mu_init)
    mu_cycle = float(args.mu_cycle)
    if bool(args.adjust_mu_init) and int(er) >= int(args.adjust_er_thresh) and int(d) >= int(args.adjust_d_thresh):
        mu_init = float(args.adjust_mu_init_value)
        mu_cycle = float(args.adjust_mu_cycle_value)
    return mu_init, mu_cycle


def _resolve_group_warm_iter(args: argparse.Namespace, *, d: int, er: int) -> int:
    if args.warm_iter is not None:
        return int(args.warm_iter)
    if int(d) >= int(args.warm_iter_d_thresh) and int(er) >= int(args.warm_iter_er_thresh):
        return int(args.warm_iter_large)
    return int(args.warm_iter_small)


# ---------- metrics / helpers ----------
def hard_adj_topk_global(A: torch.Tensor, k: int) -> torch.Tensor:
    if project_topk is not None:
        return project_topk(A, k)
    if k <= 0:
        return torch.zeros_like(A)
    A = A.clone()
    d = int(A.shape[0])
    mask = ~torch.eye(d, device=A.device, dtype=torch.bool)
    vals = A.abs()[mask]
    nnz = int(vals.numel())
    if k >= nnz:
        return A * mask.to(dtype=A.dtype)
    top_vals, _ = torch.topk(vals, k=k, largest=True, sorted=False)
    thresh = top_vals.min()
    keep = (A.abs() >= thresh) & mask
    if int(keep.sum().item()) > k:
        flat_abs = A.abs().masked_fill(~mask, -1.0).flatten()
        _, top_idx = torch.topk(flat_abs, k=k, largest=True, sorted=False)
        keep = torch.zeros_like(flat_abs, dtype=torch.bool)
        keep[top_idx] = True
        keep = keep.view_as(A)
    out = torch.zeros_like(A)
    out[keep] = A[keep]
    return out


def eval_dag_metrics_whole(true_adj: np.ndarray, pred_adj: np.ndarray) -> Dict[str, float]:
    if project_eval_metrics is not None:
        return project_eval_metrics(true_adj, pred_adj)
    true_adj = np.asarray(true_adj, dtype=bool).copy()
    pred_adj = np.asarray(pred_adj, dtype=bool).copy()
    np.fill_diagonal(true_adj, False)
    np.fill_diagonal(pred_adj, False)
    d = true_adj.shape[0]
    true_skel = np.logical_or(true_adj, true_adj.T)
    pred_skel = np.logical_or(pred_adj, pred_adj.T)
    triu = np.triu(np.ones((d, d), dtype=bool), k=1)
    true_skel_u = true_skel[triu]
    pred_skel_u = pred_skel[triu]
    tp = int(np.logical_and(true_skel_u, pred_skel_u).sum())
    fp = int(np.logical_and(~true_skel_u, pred_skel_u).sum())
    fn = int(np.logical_and(true_skel_u, ~pred_skel_u).sum())
    reversed_edges = 0
    for i in range(d):
        for j in range(i + 1, d):
            t_ij = bool(true_adj[i, j])
            t_ji = bool(true_adj[j, i])
            p_ij = bool(pred_adj[i, j])
            p_ji = bool(pred_adj[j, i])
            if t_ij and p_ji and (not p_ij):
                reversed_edges += 1
            elif t_ji and p_ij and (not p_ji):
                reversed_edges += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if (precision + recall) == 0.0 else 2.0 * precision * recall / (precision + recall)
    tp_dir = int(np.logical_and(true_adj, pred_adj).sum())
    fp_dir = int(np.logical_and(~true_adj, pred_adj).sum())
    fn_dir = int(np.logical_and(true_adj, ~pred_adj).sum())
    total_dir = d * (d - 1)
    tn_dir = int(total_dir - tp_dir - fp_dir - fn_dir)
    prec_dir = tp_dir / max(tp_dir + fp_dir, 1)
    rec_dir = tp_dir / max(tp_dir + fn_dir, 1)
    f1_dir = 0.0 if (prec_dir + rec_dir) == 0.0 else 2.0 * prec_dir * rec_dir / (prec_dir + rec_dir)
    fdr_dir = fp_dir / max(tp_dir + fp_dir, 1)
    tpr_dir = rec_dir
    fpr_dir = fp_dir / max(fp_dir + tn_dir, 1)
    return {
        "tp": float(tp), "fp": float(fp), "fn": float(fn),
        "pred_size_und": float(int(pred_skel_u.sum())), "reversed": float(reversed_edges),
        "shd_structural": float(fp + fn + reversed_edges),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "tp_dir": float(tp_dir), "fp_dir": float(fp_dir), "fn_dir": float(fn_dir),
        "tn_dir": float(tn_dir), "pred_size_dir": float(int(pred_adj.sum())),
        "prec_dir": float(prec_dir), "rec_dir": float(rec_dir), "f1_dir": float(f1_dir),
        "fdr_dir": float(fdr_dir), "tpr_dir": float(tpr_dir), "fpr_dir": float(fpr_dir),
        "shd_directed_edgewise": float(fp_dir + fn_dir),
    }




@torch.no_grad()
def compute_cov_cond(X: torch.Tensor, eps: float = 1e-12) -> float:
    Xc = X - X.mean(0, keepdim=True)
    n = int(Xc.shape[0])
    cov = (Xc.T @ Xc) / float(n)
    s = torch.linalg.svdvals(cov)
    smax = float(s.max().item())
    smin = float(s.min().clamp_min(eps).item())
    return smax / smin


def _reachability_matrix_bool(adj: np.ndarray) -> np.ndarray:
    A = np.asarray(adj) != 0
    d = A.shape[0]
    reach = A.copy()
    np.fill_diagonal(reach, False)
    for k in range(d):
        reach |= (reach[:, [k]] & reach[[k], :])
    np.fill_diagonal(reach, False)
    return reach


def predicted_reach_violation_rate(A_abs: np.ndarray, order_M: torch.Tensor, threshold: float = 0.0) -> float:
    if project_predicted_reach_violation_rate is not None:
        return float(project_predicted_reach_violation_rate(A_abs, order_M, threshold=threshold))
    pred = (np.asarray(A_abs) > float(threshold))
    M = np.asarray(order_M.detach().cpu().numpy()) > 0
    if M.ndim == 3:
        M = M.any(axis=0)
    mask = np.logical_and(M, ~np.eye(M.shape[0], dtype=bool))
    denom = int(mask.sum())
    if denom == 0:
        return float("nan")
    return float(np.logical_and(_reachability_matrix_bool(pred.astype(np.uint8)), mask).sum() / max(denom, 1))


def forbidden_direct_edge_rate(A_abs: np.ndarray, order_M: torch.Tensor, threshold: float = 0.0) -> float:
    if project_forbidden_direct_edge_rate is not None:
        return float(project_forbidden_direct_edge_rate(A_abs, order_M, threshold=threshold))
    pred = (np.asarray(A_abs) > float(threshold))
    M = np.asarray(order_M.detach().cpu().numpy()) > 0
    if M.ndim == 3:
        M = M.any(axis=0)
    mask = np.logical_and(M, ~np.eye(M.shape[0], dtype=bool))
    denom = int(mask.sum())
    if denom == 0:
        return float("nan")
    return float(np.logical_and(pred, mask).sum() / max(denom, 1))


# ---------- inter order generation ----------
def _topological_order_from_adj(adj: np.ndarray) -> np.ndarray:
    adj = (np.asarray(adj) != 0).astype(np.uint8)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"adj must be a square matrix, got shape={adj.shape}")
    d = adj.shape[0]
    indeg = adj.sum(axis=0).astype(np.int64)
    stack = np.flatnonzero(indeg == 0).tolist()
    order: List[int] = []
    while stack:
        v = stack.pop()
        order.append(int(v))
        children = np.flatnonzero(adj[v])
        for u in children:
            indeg[u] -= 1
            if indeg[u] == 0:
                stack.append(int(u))
    if len(order) != d:
        raise ValueError("Graph contains cycle, topological sort failed.")
    return np.asarray(order, dtype=np.int64)


def _reachability_matrix_from_adj(adj: np.ndarray) -> np.ndarray:
    adj = (np.asarray(adj) != 0).astype(np.uint8)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"adj must be a square matrix, got shape={adj.shape}")
    topo = _topological_order_from_adj(adj)
    d = adj.shape[0]
    reach = np.zeros((d, d), dtype=bool)
    for u in topo[::-1]:
        children = np.flatnonzero(adj[u])
        for v in children:
            reach[u, v] = True
            reach[u] |= reach[v]
    np.fill_diagonal(reach, False)
    return reach


def sample_node_subset_orderinfo(
    W_true: np.ndarray,
    p_node: float = 0.8,
    include_incomparable: bool = True,
    rng: np.random.Generator | None = None,
    exact_k: bool = False,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
):
    if project_sample_orderinfo is not None:
        return project_sample_orderinfo(
            W_true=W_true,
            p_node=float(p_node),
            include_incomparable=bool(include_incomparable),
            rng=rng,
            exact_k=bool(exact_k),
            device=device,
            dtype=dtype,
        )
    if rng is None:
        rng = np.random.default_rng()
    B = (np.asarray(W_true) != 0).astype(np.uint8)
    d = B.shape[0]
    reach_true = _reachability_matrix_from_adj(B)
    if exact_k:
        k = int(round(float(p_node) * d))
        k = max(0, min(d, k))
        selected_nodes = np.zeros(d, dtype=bool)
        if k > 0:
            selected_idx = np.sort(rng.choice(d, size=k, replace=False)).astype(np.int64)
            selected_nodes[selected_idx] = True
        else:
            selected_idx = np.array([], dtype=np.int64)
    else:
        selected_nodes = (rng.random(d) < float(p_node))
        selected_idx = np.flatnonzero(selected_nodes).astype(np.int64)

    order_back = np.zeros((d, d), dtype=np.float32)
    back_mask = np.zeros((d, d), dtype=np.float32)
    order_reach = np.zeros((d, d), dtype=np.float32)
    reach_mask = np.zeros((d, d), dtype=np.float32)

    comparable_pairs = 0
    incomparable_pairs = 0
    if int(selected_idx.size) >= 2:
        sub_reach = reach_true[np.ix_(selected_idx, selected_idx)].copy()
        comp_ij = sub_reach.copy()
        comp_ji = sub_reach.T.copy()
        incomparable = ~(comp_ij | comp_ji)
        np.fill_diagonal(comp_ij, False)
        np.fill_diagonal(comp_ji, False)
        np.fill_diagonal(incomparable, False)
        back_mask_sub = comp_ji.copy()
        if include_incomparable:
            back_mask_sub |= incomparable
        reach_pos_sub = comp_ij.copy()
        reach_mask_sub = comp_ij | comp_ji
        ridx, cidx = np.ix_(selected_idx, selected_idx)
        back_mask[ridx, cidx] = back_mask_sub.astype(np.float32)
        order_reach_sub = np.zeros_like(back_mask_sub, dtype=np.float32)
        order_reach_sub[reach_pos_sub] = 1.0
        order_reach[ridx, cidx] = order_reach_sub
        reach_mask[ridx, cidx] = reach_mask_sub.astype(np.float32)
        comparable_pairs = int(np.count_nonzero(np.triu(comp_ij | comp_ji, k=1)))
        incomparable_pairs = int(np.count_nonzero(np.triu(incomparable, k=1)))

    np.fill_diagonal(order_back, 0.0)
    np.fill_diagonal(back_mask, 0.0)
    np.fill_diagonal(order_reach, 0.0)
    np.fill_diagonal(reach_mask, 0.0)
    stats = {
        "num_selected": int(selected_nodes.sum()),
        "selected_idx": selected_idx.tolist(),
        "back_supervised_entries": int(back_mask.sum()),
        "reach_supervised_entries": int(reach_mask.sum()),
        "reach_positive_entries": int(order_reach.sum()),
        "comparable_pairs": int(comparable_pairs),
        "incomparable_pairs": int(incomparable_pairs),
        "include_incomparable": bool(include_incomparable),
        "exact_k": bool(exact_k),
        "p_node": float(p_node),
    }
    return (
        torch.as_tensor(order_back, dtype=dtype, device=device),
        torch.as_tensor(back_mask, dtype=dtype, device=device),
        torch.as_tensor(order_reach, dtype=dtype, device=device),
        torch.as_tensor(reach_mask, dtype=dtype, device=device),
        selected_nodes,
        selected_idx,
        reach_true,
        stats,
    )


OrderBundle = Dict[str, Any]


def _make_forbidden_mask(bundle: OrderBundle) -> Optional[torch.Tensor]:
    back_mask = bundle.get("back_mask")
    reach_mask = bundle.get("reach_mask")
    order_reach = bundle.get("order_reach")
    if back_mask is None and reach_mask is None:
        return None
    if back_mask is None:
        back_mask = torch.zeros_like(reach_mask)
    if reach_mask is None or order_reach is None:
        return (back_mask > 0).to(torch.float32)
    reach_zero_mask = ((reach_mask > 0) & (order_reach <= 0)).to(torch.float32)
    return torch.clamp(back_mask + reach_zero_mask, min=0.0, max=1.0)


def _combine_order_for_legacy(order_mode: str, bundle: OrderBundle) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    order_back = bundle.get("order_back")
    back_mask = bundle.get("back_mask")
    order_reach = bundle.get("order_reach")
    reach_mask = bundle.get("reach_mask")
    if order_mode == "only_back":
        order_O = order_back
        order_M = back_mask
    elif order_mode == "only_reach":
        order_O = order_reach
        order_M = reach_mask
    elif order_mode == "both":
        if order_back is None or back_mask is None or order_reach is None or reach_mask is None:
            return None, None, None
        order_O = torch.where(reach_mask > 0, order_reach, torch.zeros_like(order_reach))
        order_M = torch.clamp(back_mask + reach_mask, min=0.0, max=1.0)
    else:
        return None, None, None
    forbidden_mask = _make_forbidden_mask(bundle)
    return order_O, order_M, forbidden_mask


def _resolve_order_bundle(
    *,
    args: argparse.Namespace,
    dataset: Dict[str, Any],
    order_mode: str,
    order_value: Optional[float],
    cfg_group: DagmaWGNewV2Config,
    W_true: torch.Tensor,
    dataset_seed: int,
    device: torch.device,
) -> Tuple[OrderBundle, str, Dict[str, Any], Optional[torch.Tensor]]:
    order_bundle: OrderBundle = {"use_order": False}
    order_source = "none"
    ord_stats: Dict[str, Any] = {}
    forbidden_mask: Optional[torch.Tensor] = None

    if str(order_mode) == "none":
        return order_bundle, order_source, ord_stats, forbidden_mask

    sampled_order_enabled = order_value is not None
    if sampled_order_enabled:
        rng = np.random.default_rng(int(dataset_seed) + int(args.order_seed_offset))
        out = sample_node_subset_orderinfo(
            W_true=W_true.detach().cpu().numpy(),
            p_node=float(order_value),
            include_incomparable=bool(int(args.include_incomparable)),
            rng=rng,
            exact_k=bool(int(args.exact_k)),
            device=device,
            dtype=torch.float32,
        )
        order_back, back_mask, order_reach, reach_mask, _, _, reach_true, ord_stats = out
        order_bundle = {
            "use_order": bool(float(cfg_group.mu_rel) != 0.0 or bool(cfg_group.hard_forbid_direct_from_order)),
            "order_back": order_back,
            "back_mask": back_mask,
            "order_reach": order_reach,
            "reach_mask": reach_mask,
            "reach_true": reach_true,
        }
        forbidden_mask = _make_forbidden_mask(order_bundle)
        order_source = "sampled_inter"
        return order_bundle, order_source, ord_stats, forbidden_mask

    if str(args.dataset_order_mode) == "legacy":
        order_O_ds = dataset.get("G_obs", dataset.get("order_O", None))
        order_M_ds = dataset.get("Mask", dataset.get("mask", dataset.get("order_M", None)))
        if (order_O_ds is not None) and (order_M_ds is not None):
            order_O = torch.as_tensor(order_O_ds, dtype=torch.float32, device=device)
            order_M = torch.as_tensor(order_M_ds, dtype=torch.float32, device=device)
            order_bundle = {
                "use_order": bool(float(cfg_group.mu_rel) != 0.0 or bool(cfg_group.hard_forbid_direct_from_order)),
                "order_back": torch.zeros_like(order_O),
                "back_mask": order_M,
                "order_reach": order_O,
                "reach_mask": torch.zeros_like(order_M),
                "legacy_order_O": order_O,
                "legacy_order_M": order_M,
            }
            forbidden_mask = order_M
            order_source = "dataset_legacy"
            ord_stats = {"source": "dataset_legacy", "supervised_entries": int((order_M > 0).sum().item())}
        elif (order_O_ds is None) ^ (order_M_ds is None):
            raise RuntimeError("Dataset must provide both G_obs and Mask together, or neither.")
    return order_bundle, order_source, ord_stats, forbidden_mask


def _fit_with_order(
    model: DagmaTorchLinearWGNewV2,
    X: torch.Tensor,
    cfg: DagmaWGNewV2Config,
    bundle: Optional[OrderBundle],
    order_mode: str,
) -> torch.Tensor:
    if not bundle or not bundle.get("use_order", False) or str(order_mode) == "none":
        return model.fit(X, cfg, return_device=torch.device("cpu"), order_O=None, order_M=None, extra_relations=None)
    order_O, order_M, _ = _combine_order_for_legacy(order_mode, bundle)
    return model.fit(X, cfg, return_device=torch.device("cpu"), order_O=order_O, order_M=order_M, extra_relations=None)


def _exp_name(
    *,
    order_value: Optional[float],
    order_mode: str,
    include_incomparable: bool,
    barrier_on: str,
    mu_init: float,
    mu_cycle: float,
    mu_rel: float,
    lr: float,
    gamma: float,
    smnc_tau: float,
    smnc_scale_tau: float,
    hard_forbid: bool,
    hidden_token: str,
    w_bound: float,
    z_init: float,
    smnc_backend: str,
    cycle_head: str,
) -> str:
    order_tag = "no_order" if str(order_mode) == "none" else ("dataset_fallback" if order_value is None else f"order={float(order_value):g}")
    return (
        f"{order_tag}__mode={order_mode}__incmp={int(bool(include_incomparable))}__barrier={barrier_on}__"
        f"mu={mu_init:g}__muord={mu_rel:g}__mucyc={mu_cycle:g}__lr={lr:g}__gamma={gamma:g}__"
        f"tau={smnc_tau:g}__stau={smnc_scale_tau:g}__hard={int(bool(hard_forbid))}__hidden={hidden_token}__"
        f"wb={w_bound:g}__z={z_init:g}__backend={smnc_backend}__cyhead={cycle_head}"
    )


def _resolve_policy_mu_pair(
    *,
    policy_name: str,
    d: int,
    s0: int,
    er: int,
    mid: int,
    cov_cond: float,
    cov_thresh: float,
    fallback_mu_init: float,
    fallback_mu_cycle: float,
) -> Tuple[float, float, str]:
    pname = str(policy_name)

    # No cycle policy: always keep mu_init from CLI/grid, force mu_cycle=0.
    if pname == "no_cycle":
        return float(fallback_mu_init), 0.0, f"policy_{pname}"

    # Special policy: high covariance switches to (0.1, 10.0).
    if pname == "cov_01_10":
        if float(cov_cond) >= float(cov_thresh):
            return 0.1, 10.0, f"policy_{pname}_cov_high"
        return float(fallback_mu_init), float(fallback_mu_cycle), f"policy_{pname}_cov_low"

    # Main policy v1:
    # low cov  -> use CLI/grid fallback pair
    # high cov -> switch to (0.3, 0.3)
    if pname == "cov_03_03":
        if float(cov_cond) >= float(cov_thresh):
            return 0.3, 0.3, f"policy_{pname}_cov_high"
        return float(fallback_mu_init), float(fallback_mu_cycle), f"policy_{pname}_cov_low"
    
    # High-cov bounded WG policy without cycle:
    # low cov  -> use CLI/grid fallback mu_init, but force mu_cycle=0
    # high cov -> switch mu_init to 0.3, and still force mu_cycle=0
    if pname == "cov_03_no_cycle":
        if float(cov_cond) >= float(cov_thresh):
            return 0.3, 0.0, f"policy_{pname}_cov_high"
        return float(fallback_mu_init), 0.0, f"policy_{pname}_cov_low"

    # Unknown / disabled policy: do not modify the CLI/grid pair.
    return float(fallback_mu_init), float(fallback_mu_cycle), f"policy_{pname}_fallback_base"


def _policy_exp_name(
    *,
    policy_name: str,
    order_mode: str,
    include_incomparable: bool,
    barrier_on: str,
    mu_rel: float,
    lr: float,
    gamma: float,
    smnc_tau: float,
    smnc_scale_tau: float,
    hard_forbid: bool,
    hidden_token: str,
    w_bound: float,
    z_init: float,
    cov_thresh: float,
    smnc_backend: str,
    cycle_head: str,
) -> str:
    return (
        f"policy_{policy_name}__mode={order_mode}__incmp={int(bool(include_incomparable))}__barrier={barrier_on}__"
        f"mu=adaptive__muord={mu_rel:g}__mucyc=adaptive__lr={lr:g}__gamma={gamma:g}__"
        f"tau={smnc_tau:g}__stau={smnc_scale_tau:g}__hard={int(bool(hard_forbid))}__hidden={hidden_token}__"
        f"wb={w_bound:g}__z={z_init:g}__covth={cov_thresh:g}__backend={smnc_backend}__cyhead={cycle_head}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Linear WG newv2 DEBUG runner. Adds stable/exact SMNC matmul and unnormalized cycle-head ablations; "
            "grid search, resume by (d,s0,m), disk summaries, and per-instance leaderboard."
        )
    )

    parser.add_argument("--adjust-mu-init", action="store_true", help="Enable automatic (mu_init, mu_cycle) switch by group difficulty. Default rule: er>=8 and d>=50 -> (1,10).")
    parser.add_argument("--adjust-mu-init-value", type=float, default=1.0)
    parser.add_argument("--adjust-mu-cycle-value", type=float, default=10.0)
    parser.add_argument("--adjust-er-thresh", type=int, default=8)
    parser.add_argument("--adjust-d-thresh", type=int, default=50)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None, help="if set, use this er when filename lacks er=")

    parser.add_argument("--data-dir", type=Path, default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear"))
    parser.add_argument("--out-dir", type=Path, default=Path("gaussian_linear_newv2_debug_output"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--policy", type=str, default=None, choices=["no_cycle", "cov_01_10","cov_03_03","cov_03_no_cycle"], help="Dataset-wise hyperparameter policy. v1 uses your chosen buckets; no_cycle keeps the same buckets but forces mu_cycle=0.")
    parser.add_argument("--policy-cov-thresh", type=float, default=4.5e8, help="Policy covariance threshold for d<100 regimes.")

    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None, help='comma list like "1,2,3,4,5"')

    parser.add_argument("--start-d", type=int, default=None, help="Resume by dataset ordering (d, s0, m): group d")
    parser.add_argument("--start-s0", type=int, default=None, help="Resume by dataset ordering (d, s0, m): group s0")
    parser.add_argument("--start-m", type=int, default=None, help="Resume by dataset ordering (d, s0, m): dataset m")
    parser.add_argument("--start-inclusive", action="store_true", help="If set, resume includes the start dataset itself (m >= start_m). Default is strictly after it (m > start_m).")
    parser.add_argument("--skip-existing", action="store_true", help="Skip running a config if both metrics.json and result.pt already exist for that m.")

    parser.add_argument("--only-barrier", type=str, default=None, choices=["A", "G"], help="run only one barrier")
    parser.add_argument("--z-init-offdiag-G", type=float, default=None, help="If set, override z_init_offdiag only for barrier G.")

    parser.add_argument("--only-mode", type=str, default=None, choices=["no_order", "order"], help='run only one mode: "no_order" or "order" (default: run all order_mode settings allowed by args)')

    parser.add_argument("--mu-init", type=float, default=10.0, help="Fallback mu_init if --mu-pair not provided")
    parser.add_argument("--mu-cycle", type=float, default=1.0, help="Fallback mu_cycle if --mu-pair not provided")
    parser.add_argument("--mu-pair", action="append", default=None, help='Add one (mu_init,mu_cycle) pair, format "mu_init,mu_cycle". Can repeat.')

    parser.add_argument("--mu-order", type=float, default=None, help="Override relation/order weight before grid overrides")
    parser.add_argument("--warm-iter", type=int, default=None, help="If set, force warm_iter. If omitted, auto-resolve by group.")
    parser.add_argument("--warm-iter-d-thresh", type=int, default=40)
    parser.add_argument("--warm-iter-er-thresh", type=int, default=5)
    parser.add_argument("--warm-iter-large", type=int, default=20000)
    parser.add_argument("--warm-iter-small", type=int, default=10000)

    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--order", action="append", default=None, help="sampled node fraction(s)")
    parser.add_argument("--include-incomparable", type=int, default=0)
    parser.add_argument("--exact-k", type=int, default=0)
    parser.add_argument("--order-seed-offset", type=int, default=12345)
    parser.add_argument("--order-mode", type=str, default="both", choices=["none", "both", "only_back", "only_reach"], help="which sampled supervision to use")
    parser.add_argument("--order-hard-only", type=int, default=0, help="if 1, use only hard constraints and skip soft relation supervision")
    parser.add_argument("--dataset-order-mode", type=str, default="legacy", choices=["legacy", "none"], help="fallback when --order is omitted")

    # core config defaults from differentiable_order_wg_newv2.py / runner
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--mu-factor", type=float, default=0.1)
    parser.add_argument("--s", type=str, default="1.0,0.9,0.8,0.7,0.6")
    parser.add_argument("--barrier-on", type=str, default="A")
    parser.add_argument("--cov-scale", action="store_true")
    parser.add_argument("--cov-scale-mode", type=str, default="mean_diag", choices=["mean_diag", "trace"])
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--lambda1", type=float, default=1e-2)
    parser.add_argument("--w-threshold", type=float, default=0.1)
    parser.add_argument("--lambda-g", type=float, default=0.0)
    parser.add_argument("--lambda-w2", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.99)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--s-increase", type=float, default=0.1)
    parser.add_argument("--lr-shrink", type=float, default=0.5)
    parser.add_argument("--max-retry", type=int, default=30)
    parser.add_argument("--inv-neg-tol", type=float, default=0.0)
    parser.add_argument("--lr-min", type=float, default=1e-16)
    parser.add_argument("--tau-g", type=float, default=1.0)
    parser.add_argument("--z-diag", type=float, default=-20.0)
    parser.add_argument("--z-init-offdiag", type=float, default=-5.0)
    parser.add_argument("--w-bound", type=float, default=5.0)
    parser.add_argument("--m-init-scale", type=float, default=0.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-rounds", type=int, default=0)
    parser.add_argument("--smnc-logit-clip", type=float, default=50.0)
    parser.add_argument("--head-dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--mu-rel-factor", type=float, default=0.1)
    parser.add_argument("--rel-every", type=int, default=2)
    parser.add_argument("--rel-balance", action="store_true")
    parser.add_argument("--mu-cycle-factor", type=float, default=0.1)
    parser.add_argument("--cycle-every", type=int, default=2)
    parser.add_argument("--log-rel-in-checkpoint", action="store_true")
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--save-scale-scores", action="store_true")

    # debug / ablation knobs for cycle closure head
    parser.add_argument("--smnc-matmul-backend", type=str, default="stable_gemm", choices=["stable_gemm", "exact", "legacy_clamp"], help="stable_gemm fixes NEG_INF fake-path leakage; exact is slow O(d^3) debug; legacy_clamp reproduces original newv2.")
    parser.add_argument("--cycle-head", type=str, default="smnc_all", choices=["smnc_all", "smnc_final", "unnorm", "unnorm_final", "unnorm_all"], help="cycle_head=unnorm uses raw final dyadic closure logit without scale normalization.")
    parser.add_argument("--cycle-scales", type=str, default="all", help="Scale selector for smnc_all / unnorm_all cycle heads.")
    parser.add_argument("--debug-head-stats", action="store_true", help="Log extra closure-head gradient norm and zero fraction at checkpoints.")
    parser.add_argument("--debug-head-stats-every", type=int, default=1000)

    # nonlinear-like grids
    parser.add_argument("--grid-mu-init", action="append", default=None)
    parser.add_argument("--grid-mu-order", action="append", default=None)
    parser.add_argument("--grid-mu-cycle", action="append", default=None)
    parser.add_argument("--grid-lr", action="append", default=None)
    parser.add_argument("--grid-smnc-gamma", action="append", default=None)
    parser.add_argument("--grid-smnc-tau", action="append", default=None)
    parser.add_argument("--grid-smnc-scale-tau", action="append", default=None)
    parser.add_argument("--grid-barrier-on", action="append", default=None)
    parser.add_argument("--grid-hard-forbid", action="append", default=None)
    parser.add_argument("--grid-smnc-backend", action="append", default=None, help="comma/repeat grid over stable_gemm, exact, legacy_clamp")
    parser.add_argument("--grid-cycle-head", action="append", default=None, help="comma/repeat grid over smnc_all, smnc_final, unnorm, unnorm_all")
    parser.add_argument("--grid-hidden", action="append", default=None, help="accepted for parity with nonlinear; unused in linear solver")

    args = parser.parse_args()

    start_flags = [args.start_d is not None, args.start_s0 is not None, args.start_m is not None]
    if any(start_flags) and not all(start_flags):
        parser.error("--start-d, --start-s0, --start-m must be provided together")

    device = torch.device("cuda" if (args.device is None and torch.cuda.is_available()) else (args.device or "cpu"))

    only_m: Optional[List[int]] = None
    if args.only_m:
        only_m = [int(x) for x in str(args.only_m).split(",") if x.strip()]
    only_m_set = set(map(int, only_m)) if only_m is not None else None

    items = find_datasets(args.data_dir.resolve(), recursive=bool(args.recursive), default_er=args.default_er)
    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    for d, s0, er, mid, p in items:
        if (args.only_d is not None) and (int(d) != int(args.only_d)):
            continue
        if (args.only_s0 is not None) and (int(s0) != int(args.only_s0)):
            continue
        if (args.only_er is not None) and (int(er) != int(args.only_er)):
            continue
        if (only_m_set is not None) and (int(mid) not in only_m_set):
            continue
        groups.setdefault((d, s0, er), []).append((mid, p))
    for k in groups:
        groups[k].sort(key=lambda x: x[0])

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    policy_name = (None if args.policy is None else str(args.policy))

    order_values_in = _parse_float_values(args.order)
    base_order_values: List[Optional[float]]
    if str(args.order_mode) == "none":
        base_order_values = [None]
    else:
        base_order_values = order_values_in if len(order_values_in) > 0 else [None]

    default_mu_rel = 0.1 if args.mu_order is None else float(args.mu_order)
    grid_mu_order = _parse_float_values(args.grid_mu_order, [default_mu_rel])
    grid_lr = _parse_float_values(args.grid_lr, [float(args.lr)])
    grid_smnc_gamma = _parse_float_values(args.grid_smnc_gamma, [float(args.smnc_gamma)])
    grid_smnc_tau = _parse_float_values(args.grid_smnc_tau, [float(args.smnc_tau)])
    grid_smnc_scale_tau = _parse_float_values(args.grid_smnc_scale_tau, [float(args.smnc_scale_tau)])
    grid_barrier_on = _parse_str_values(args.grid_barrier_on, [str(args.barrier_on)])
    grid_hard_forbid = _parse_bool_values(args.grid_hard_forbid, [True])
    grid_smnc_backend = _parse_str_values(args.grid_smnc_backend, [str(args.smnc_matmul_backend)])
    grid_cycle_head = _parse_str_values(args.grid_cycle_head, [str(args.cycle_head)])
    grid_hidden = _parse_str_values(args.grid_hidden, ["na"])  # accepted but unused

    if args.only_barrier is not None:
        grid_barrier_on = [str(args.only_barrier)]
    grid_barrier_on = [b.upper() for b in grid_barrier_on]

    leaderboard_groups: Dict[str, List[Dict[str, Any]]] = {}
    start_inclusive = bool(args.start_inclusive)

    for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        base_mu_init, base_mu_cycle = _resolve_group_mu_pair(args, d=int(d), er=int(er))
        warm_iter_group = _resolve_group_warm_iter(args, d=int(d), er=int(er))

        if policy_name is not None:
            mu_pairs = [(float(base_mu_init), float(base_mu_cycle))]
        elif args.grid_mu_init is not None or args.grid_mu_cycle is not None:
            mu_init_grid = _parse_float_values(args.grid_mu_init, [float(base_mu_init)])
            mu_cycle_grid = _parse_float_values(args.grid_mu_cycle, [float(base_mu_cycle)])
            mu_pairs = list(product(mu_init_grid, mu_cycle_grid))
        else:
            mu_pairs = _parse_mu_pairs(args.mu_pair, base_mu_init, base_mu_cycle)

        order_mode_grid: List[str]
        if args.only_mode == "no_order":
            order_mode_grid = ["none"]
        elif args.only_mode == "order":
            order_mode_grid = [str(args.order_mode)] if str(args.order_mode) != "none" else ["both"]
        else:
            order_mode_grid = [str(args.order_mode)]

        if args.start_d is not None and (int(d), int(s0)) < (int(args.start_d), int(args.start_s0)):
            continue

        run_list: List[Tuple[int, Path]] = [
            (mid, p) for (mid, p) in m_list
            if _should_run_after_start(
                int(d), int(s0), int(mid),
                start_d=args.start_d,
                start_s0=args.start_s0,
                start_m=args.start_m,
                start_inclusive=start_inclusive,
            )
        ]
        if len(run_list) == 0 and not bool(args.skip_existing):
            continue

        for order_mode in order_mode_grid:
            order_values = [None] if order_mode == "none" else list(base_order_values)
            for order_value, (mu_init_v, mu_cycle_v), mu_rel_v, lr_v, gamma_v, tau_v, stau_v, barrier_on_v, hard_forbid_v, smnc_backend_v, cycle_head_v, hidden_token in product(
                order_values,
                mu_pairs,
                grid_mu_order,
                grid_lr,
                grid_smnc_gamma,
                grid_smnc_tau,
                grid_smnc_scale_tau,
                grid_barrier_on,
                grid_hard_forbid,
                grid_smnc_backend,
                grid_cycle_head,
                grid_hidden,
            ):
                # mode-specific hard/soft logic
                use_order = order_mode != "none"
                mu_rel_eff = float(mu_rel_v) if use_order else 0.0
                hard_eff = bool(hard_forbid_v) and use_order
                if bool(args.order_hard_only):
                    mu_rel_eff = 0.0
                    hard_eff = use_order

                z_init_eff = float(args.z_init_offdiag_G) if (str(barrier_on_v).upper() == "G" and args.z_init_offdiag_G is not None) else float(args.z_init_offdiag)
                if policy_name is None:
                    exp_name = _exp_name(
                        order_value=order_value,
                        order_mode=order_mode,
                        include_incomparable=bool(args.include_incomparable),
                        barrier_on=str(barrier_on_v).upper(),
                        mu_init=float(mu_init_v),
                        mu_cycle=float(mu_cycle_v),
                        mu_rel=float(mu_rel_eff),
                        lr=float(lr_v),
                        gamma=float(gamma_v),
                        smnc_tau=float(tau_v),
                        smnc_scale_tau=float(stau_v),
                        hard_forbid=bool(hard_eff),
                        hidden_token=str(hidden_token),
                        w_bound=float(args.w_bound),
                        z_init=float(z_init_eff),
                        smnc_backend=str(smnc_backend_v),
                        cycle_head=str(cycle_head_v),
                    )
                else:
                    exp_name = _policy_exp_name(
                        policy_name=policy_name,
                        order_mode=order_mode,
                        include_incomparable=bool(args.include_incomparable),
                        barrier_on=str(barrier_on_v).upper(),
                        mu_rel=float(mu_rel_eff),
                        lr=float(lr_v),
                        gamma=float(gamma_v),
                        smnc_tau=float(tau_v),
                        smnc_scale_tau=float(stau_v),
                        hard_forbid=bool(hard_eff),
                        hidden_token=str(hidden_token),
                        w_bound=float(args.w_bound),
                        z_init=float(z_init_eff),
                        cov_thresh=float(args.policy_cov_thresh),
                        smnc_backend=str(smnc_backend_v),
                        cycle_head=str(cycle_head_v),
                    )
                exp_dir = out_root / exp_name
                exp_dir.mkdir(parents=True, exist_ok=True)
                group_dir = exp_dir / f"d{int(d)}_s0{int(s0)}_er{int(er)}_result"
                group_dir.mkdir(parents=True, exist_ok=True)
                group_log = group_dir / "run.log"

                cfg_template = DagmaWGNewV2Config(
                    T=int(args.T),
                    mu_init=float(mu_init_v),
                    mu_factor=float(args.mu_factor),
                    s=tuple(float(x.strip()) for x in str(args.s).split(",") if x.strip()),
                    barrier_on=str(barrier_on_v).upper(),
                    cov_scale=bool(args.cov_scale),
                    cov_scale_mode=str(args.cov_scale_mode),
                    warm_iter=int(warm_iter_group),
                    max_iter=int(args.max_iter),
                    lr=float(lr_v),
                    checkpoint=int(args.checkpoint),
                    tol=float(args.tol),
                    lambda1=float(args.lambda1),
                    w_threshold=float(args.w_threshold),
                    lambda_g=float(args.lambda_g),
                    lambda_w2=float(args.lambda_w2),
                    beta_1=float(args.beta1),
                    beta_2=float(args.beta2),
                    adam_eps=float(args.adam_eps),
                    s_increase=float(args.s_increase),
                    lr_shrink=float(args.lr_shrink),
                    max_retry=int(args.max_retry),
                    inv_neg_tol=float(args.inv_neg_tol),
                    lr_min=float(args.lr_min),
                    tau_g=float(args.tau_g),
                    z_diag=float(args.z_diag),
                    z_init_offdiag=float(z_init_eff),
                    w_bound=float(args.w_bound),
                    m_init_scale=float(args.m_init_scale),
                    hard_forbid_direct_from_order=bool(hard_eff),
                    smnc_tau=float(tau_v),
                    smnc_scale_tau=float(stau_v),
                    smnc_gamma=float(gamma_v),
                    smnc_rounds=int(args.smnc_rounds),
                    smnc_logit_clip=float(args.smnc_logit_clip),
                    head_dtype=str(args.head_dtype),
                    smnc_matmul_backend=str(smnc_backend_v),
                    cycle_head=str(cycle_head_v),
                    cycle_scales=str(args.cycle_scales),
                    debug_head_stats=bool(args.debug_head_stats),
                    debug_head_stats_every=int(args.debug_head_stats_every),
                    mu_rel=float(mu_rel_eff),
                    mu_rel_factor=float(args.mu_rel_factor),
                    rel_every=int(args.rel_every),
                    rel_balance=bool(args.rel_balance),
                    rel_loss_mode="bce_logits",
                    mu_cycle=float(mu_cycle_v),
                    mu_cycle_factor=float(args.mu_cycle_factor),
                    cycle_every=int(args.cycle_every),
                    cycle_loss_mode="bce_logits",
                    log_rel_in_checkpoint=bool(args.log_rel_in_checkpoint),
                    verbose=bool(args.verbose),
                )

                raw_list: List[Dict[str, Any]] = []
                topk_list: List[Dict[str, Any]] = []
                missing_m: List[int] = []

                with tee_to(group_log):
                    print("\n" + "-" * 80)
                    print(f"[GROUP] {exp_name} d={d} s0={s0} er={er} (#datasets total_m={len(m_list)} run_now={len(run_list)})")
                    print(f"[GROUP_LOG] -> {group_log}")
                    print(f"[CFG_JSON] {json.dumps(_to_jsonable(asdict(cfg_template)), ensure_ascii=False)}")
                    print(f"[ORDER_MODE] order_mode={order_mode} order_value={order_value} hard_only={bool(args.order_hard_only)} include_incomparable={bool(args.include_incomparable)} exact_k={bool(args.exact_k)}")
                    if policy_name is not None:
                        print(f"[POLICY] name={policy_name} cov_thresh={float(args.policy_cov_thresh):.6g} (mu_init/mu_cycle resolved per dataset)")
                    print("-" * 80)

                    for idx, (mid, dataset_path) in enumerate(run_list, start=1):
                        m_dir = group_dir / f"m={int(mid)}"
                        metrics_path = m_dir / "metrics.json"
                        result_path = m_dir / "result.pt"
                        if bool(args.skip_existing) and metrics_path.exists() and result_path.exists():
                            payload = _load_json_file(metrics_path)
                            if payload is not None:
                                if "raw" in payload:
                                    raw_list.append({k: float(v) for k, v in payload["raw"].items()})
                                if "topk" in payload:
                                    topk_list.append({k: float(v) for k, v in payload["topk"].items()})
                            print(f"[SKIP] m={mid} existing -> {dataset_path.name}")
                            continue

                        seed = int(args.base_seed + 1000 * int(mid) + 10 * int(d) + int(s0))
                        print("\n" + "." * 80)
                        print(f"[DATA] m={mid} seed={seed} path={dataset_path.name} run_idx={idx}/{len(run_list)}")
                        print("." * 80)

                        dataset = safe_torch_load(dataset_path, map_location=device)
                        W_true = dataset["W_true"].to(device, dtype=torch.float64)
                        X = dataset["X"].to(device, dtype=torch.float64)
                        dataset_seed = int(dataset.get("seed", seed))
                        cov_cond = compute_cov_cond(X)
                        G_true_struct = (W_true.detach().cpu().numpy() != 0)
                        np.fill_diagonal(G_true_struct, False)
                        topk = int((W_true.detach().cpu()[~torch.eye(W_true.shape[0], dtype=torch.bool)] != 0).sum().item())

                        if policy_name is None:
                            cfg_run = cfg_template
                            policy_info = None
                        else:
                            mu_init_eff, mu_cycle_eff, policy_bucket = _resolve_policy_mu_pair(
                                policy_name=policy_name,
                                d=int(d),
                                s0=int(s0),
                                er=int(er),
                                mid=int(mid),
                                cov_cond=float(cov_cond),
                                cov_thresh=float(args.policy_cov_thresh),
                                fallback_mu_init=float(cfg_template.mu_init),
                                fallback_mu_cycle=float(cfg_template.mu_cycle),
                            )
                            cfg_run = replace(cfg_template, mu_init=float(mu_init_eff), mu_cycle=float(mu_cycle_eff))
                            policy_info = {
                                'name': str(policy_name),
                                'bucket': str(policy_bucket),
                                'cov_thresh': float(args.policy_cov_thresh),
                                'cov_cond': float(cov_cond),
                                'resolved_mu_init': float(mu_init_eff),
                                'resolved_mu_cycle': float(mu_cycle_eff),
                            }

                        order_bundle, order_source, ord_stats, forbidden_mask = _resolve_order_bundle(
                            args=args,
                            dataset=dataset,
                            order_mode=order_mode,
                            order_value=order_value,
                            cfg_group=cfg_run,
                            W_true=W_true,
                            dataset_seed=dataset_seed,
                            device=device,
                        )

                        m_dir.mkdir(parents=True, exist_ok=True)
                        set_all_seeds(seed)
                        model = DagmaTorchLinearWGNewV2(d=int(d), work_device=device, dtype=torch.float64, verbose=bool(cfg_run.verbose))
                        A_est = _fit_with_order(model, X, cfg_run, order_bundle if order_mode != "none" else None, order_mode)

                        A_abs = A_est.detach().abs().cpu().numpy()
                        G_hat = (A_abs > 0.0)
                        np.fill_diagonal(G_hat, False)
                        m_raw = eval_dag_metrics_whole(G_true_struct, G_hat)
                        if forbidden_mask is None:
                            m_raw["forbidden_direct_edge_rate"] = float("nan")
                            m_raw["forbidden_reach_violation"] = float("nan")
                        else:
                            m_raw["forbidden_direct_edge_rate"] = forbidden_direct_edge_rate(A_abs, forbidden_mask, threshold=0.0)
                            m_raw["forbidden_reach_violation"] = predicted_reach_violation_rate(A_abs, forbidden_mask, threshold=0.0)

                        A_raw = model.A_raw_est.detach().cpu() if model.A_raw_est is not None else A_est.detach().cpu()
                        topk_input = A_est if True else A_raw
                        A_topk = hard_adj_topk_global(A_est.contiguous(), k=int(topk))
                        A_topk_abs = A_topk.detach().abs().cpu().numpy()
                        G_hat_topk = (A_topk_abs > 0.0)
                        np.fill_diagonal(G_hat_topk, False)
                        m_topk = eval_dag_metrics_whole(G_true_struct, G_hat_topk)
                        if forbidden_mask is None:
                            m_topk["forbidden_direct_edge_rate"] = float("nan")
                            m_topk["forbidden_reach_violation"] = float("nan")
                        else:
                            m_topk["forbidden_direct_edge_rate"] = forbidden_direct_edge_rate(A_topk_abs, forbidden_mask, threshold=0.0)
                            m_topk["forbidden_reach_violation"] = predicted_reach_violation_rate(A_topk_abs, forbidden_mask, threshold=0.0)

                        raw_list.append({k: float(v) for k, v in m_raw.items()})
                        topk_list.append({k: float(v) for k, v in m_topk.items()})

                        metrics_payload = {
                            "d": int(d),
                            "s0": int(s0),
                            "er": int(er),
                            "m": int(mid),
                            "seed": int(seed),
                            "dataset_seed": int(dataset_seed),
                            "dataset_path": str(dataset_path),
                            "cov_cond": float(cov_cond),
                            "policy": policy_name,
                            "policy_info": _to_jsonable(policy_info),
                            "order_value": (None if order_value is None else float(order_value)),
                            "order_source": order_source,
                            "order_mode": str(order_mode),
                            "dataset_order_mode": str(args.dataset_order_mode),
                            "smnc_backend": str(smnc_backend_v),
                            "cycle_head": str(cycle_head_v),
                            "order_hard_only": bool(args.order_hard_only),
                            "include_incomparable": bool(args.include_incomparable),
                            "exact_k": bool(args.exact_k),
                            "order_seed_offset": int(args.order_seed_offset),
                            "hidden_used": (None if hidden_token == "na" else hidden_token),
                            "used_order": bool(order_bundle.get("use_order", False)),
                            "ord_stats": _to_jsonable(ord_stats),
                            "cfg_used": _to_jsonable(asdict(cfg_run)),
                            "cfg_template": _to_jsonable(asdict(cfg_template)) if policy_name is not None else None,
                            "raw": {k: float(m_raw[k]) for k in m_raw.keys()},
                            "topk": {k: float(m_topk[k]) for k in m_topk.keys()},
                        }
                        save_json(metrics_path, metrics_payload)
                        torch.save(
                            {
                                **metrics_payload,
                                "metrics_raw": m_raw,
                                "metrics_topk": m_topk,
                                "A_est": A_est.detach().cpu(),
                                "A_raw_est": A_raw.detach().cpu(),
                                "A_topk": A_topk.detach().cpu(),
                                "W_est": model.Wf_est.detach().cpu() if model.Wf_est is not None else None,
                                "Wf_est": model.Wf_est.detach().cpu() if model.Wf_est is not None else None,
                                "G_est": model.G_est.detach().cpu() if model.G_est is not None else None,
                                "M_est": model.M_est.detach().cpu() if model.M_est is not None else None,
                                "Z_est": model.Z_est.detach().cpu() if model.Z_est is not None else None,
                                "scale_scores_est": model.scale_scores_est.detach().cpu() if model.scale_scores_est is not None else None,
                                "S_all_est": model.S_all_est.detach().cpu() if model.S_all_est is not None else None,
                                "R_all_est": model.R_all_est.detach().cpu() if model.R_all_est is not None else None,
                                "raw_scale_scores_est": model.raw_scale_scores_est.detach().cpu() if getattr(model, "raw_scale_scores_est", None) is not None else None,
                                "S_cycle_est": model.S_cycle_est.detach().cpu() if getattr(model, "S_cycle_est", None) is not None else None,
                                "R_cycle_est": model.R_cycle_est.detach().cpu() if getattr(model, "R_cycle_est", None) is not None else None,
                                "head_debug": getattr(model, "_last_head_debug", {}),
                                "order_back": order_bundle.get("order_back").detach().cpu() if isinstance(order_bundle.get("order_back"), torch.Tensor) else None,
                                "back_mask": order_bundle.get("back_mask").detach().cpu() if isinstance(order_bundle.get("back_mask"), torch.Tensor) else None,
                                "order_reach": order_bundle.get("order_reach").detach().cpu() if isinstance(order_bundle.get("order_reach"), torch.Tensor) else None,
                                "reach_mask": order_bundle.get("reach_mask").detach().cpu() if isinstance(order_bundle.get("reach_mask"), torch.Tensor) else None,
                                "forbidden_mask": forbidden_mask.detach().cpu() if isinstance(forbidden_mask, torch.Tensor) else None,
                            },
                            result_path,
                        )
                        policy_msg = "" if policy_info is None else f" cov_cond={float(cov_cond):.6e} policy_bucket={policy_info['bucket']} mu={float(cfg_run.mu_init):g}/{float(cfg_run.mu_cycle):g}"
                        print(
                            f"[RESULT] m={mid} order_source={order_source} used_order={int(bool(order_bundle.get('use_order', False)))} "
                            f"nnz={int((A_est != 0).sum().item())} RAW pair_shd={m_raw['shd_structural']:.0f} "
                            f"dir_shd={m_raw['shd_directed_edgewise']:.0f} TOPK pair_shd={m_topk['shd_structural']:.0f} "
                            f"dir_shd={m_topk['shd_directed_edgewise']:.0f}{policy_msg}"
                        )

                        gk = f"d{int(d)}_s0{int(s0):04d}_er{int(er)}_m{int(mid)}"
                        leaderboard_groups.setdefault(gk, []).append({
                            "exp_name": exp_name,
                            "d": int(d),
                            "s0": int(s0),
                            "er": int(er),
                            "m": int(mid),
                            "cov_cond": float(cov_cond),
                            "policy": policy_name,
                            "policy_bucket": (None if policy_info is None else str(policy_info['bucket'])),
                            "resolved_mu_init": float(cfg_run.mu_init),
                            "resolved_mu_cycle": float(cfg_run.mu_cycle),
                            "order_value": (None if order_value is None else float(order_value)),
                            "order_mode": str(order_mode),
                            "smnc_backend": str(smnc_backend_v),
                            "cycle_head": str(cycle_head_v),
                            "raw_pair_shd": float(m_raw.get("shd_structural", float("inf"))),
                            "raw_dir_shd": float(m_raw.get("shd_directed_edgewise", float("inf"))),
                            "topk_pair_shd": float(m_topk.get("shd_structural", float("inf"))),
                            "metrics_path": str(metrics_path),
                        })

                    if len(raw_list) == 0 or len(topk_list) == 0:
                        print(f"[WARN] No usable metrics found on disk for {group_dir}; skip summary writing.")
                        continue
                    def _stack(metrics_list: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
                        keys = sorted(metrics_list[0].keys())
                        return {k: np.array([float(m[k]) for m in metrics_list], dtype=np.float64) for k in keys}
                    def _mean_std(per_key: Dict[str, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float]]:
                        mean: Dict[str, float] = {}
                        std: Dict[str, float] = {}
                        for k, v in per_key.items():
                            mean[k] = float(np.mean(v))
                            std[k] = float(np.std(v))
                        return mean, std
                    per_key_raw = _stack(raw_list)
                    per_key_topk = _stack(topk_list)
                    mean_raw, std_raw = _mean_std(per_key_raw)
                    mean_topk, std_topk = _mean_std(per_key_topk)
                    summary = {
                        "d": int(d),
                        "s0": int(s0),
                        "er": int(er),
                        "order_value": (None if order_value is None else float(order_value)),
                        "order_mode": str(order_mode),
                        "smnc_backend": str(smnc_backend_v),
                        "cycle_head": str(cycle_head_v),
                        "num_m_expected": int(len(m_list)),
                        "num_m_found": int(len(raw_list)),
                        "missing_m": [int(x) for x in missing_m],
                        "cfg_used": _to_jsonable(asdict(cfg_run)),
                        "raw_mean": mean_raw,
                        "raw_std": std_raw,
                        "topk_mean": mean_topk,
                        "topk_std": std_topk,
                    }
                    save_json(group_dir / "summary.json", summary)
                    print(f"[SUMMARY_STATUS] found={len(raw_list)}/{len(m_list)}")

    leaderboard_sorted_groups = {
        k: sorted(v, key=lambda x: (x["raw_pair_shd"], x["raw_dir_shd"], x["topk_pair_shd"], x["exp_name"]))
        for k, v in leaderboard_groups.items()
    }
    save_json(out_root / "leaderboard.json", {"group_order": sorted(leaderboard_sorted_groups.keys()), "groups": leaderboard_sorted_groups})


if __name__ == "__main__":
    main()
