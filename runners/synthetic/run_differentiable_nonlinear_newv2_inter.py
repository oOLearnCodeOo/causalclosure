from __future__ import annotations

import argparse
import ast
import inspect
import json
import random
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, fields, replace
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, get_args, get_origin

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from differentiable_nonlinear_newv2 import DagmaNonlinearNewV2Config, DagmaTorchNonlinearWGNewV2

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


def parse_float_list(s: Union[str, float, int]) -> Union[float, List[float]]:
    if isinstance(s, (float, int)):
        return float(s)
    ss = str(s).strip()
    if "," in ss:
        return [float(x) for x in ss.split(",") if x.strip()]
    return float(ss)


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


def auto_hidden_by_d(d: int, hidden_override: Optional[int]) -> int:
    if hidden_override is not None:
        return int(hidden_override)
    d = int(d)
    return 10 if d <= 30 else 20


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


def apply_cfg_overrides(cfg: DagmaNonlinearNewV2Config, overrides: Dict[str, Any]) -> DagmaNonlinearNewV2Config:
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
        return 0.0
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
        return 0.0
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
    d = adj.shape[0]
    topo = _topological_order_from_adj(adj)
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
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"W_true must be a square matrix, got shape={B.shape}")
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
    num_selected = int(selected_idx.size)
    comparable_pairs = 0
    incomparable_pairs = 0
    if num_selected >= 2:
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
        reach_mask_sub = (comp_ij | comp_ji)
        ridx, cidx = np.ix_(selected_idx, selected_idx)
        back_mask[ridx, cidx] = back_mask_sub.astype(np.float32)
        order_reach_sub = np.zeros((num_selected, num_selected), dtype=np.float32)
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
    else:
        if order_back is None or back_mask is None or order_reach is None or reach_mask is None:
            return None, None, None
        order_O = torch.where(reach_mask > 0, order_reach, torch.zeros_like(order_reach))
        order_M = torch.clamp(back_mask + reach_mask, min=0.0, max=1.0)
    forbidden_mask = _make_forbidden_mask(bundle)
    return order_O, order_M, forbidden_mask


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


def _fit_with_order(model: DagmaTorchNonlinearWGNewV2, X: torch.Tensor, cfg: DagmaNonlinearNewV2Config, bundle: Optional[OrderBundle], order_mode: str) -> torch.Tensor:
    if not bundle or not bundle.get("use_order", False):
        return model.fit(X, cfg)
    sig = inspect.signature(model.fit)
    params = set(sig.parameters.keys())
    if {"order_back", "back_mask", "order_reach", "reach_mask"}.issubset(params):
        kwargs = {
            "order_back": bundle["order_back"],
            "back_mask": bundle["back_mask"],
            "order_reach": bundle["order_reach"],
            "reach_mask": bundle["reach_mask"],
        }
        if "order_mode" in params:
            kwargs["order_mode"] = order_mode
        return model.fit(X, cfg, **kwargs)
    order_O, order_M, _ = _combine_order_for_legacy(order_mode, bundle)
    return model.fit(X, cfg, order_O=order_O, order_M=order_M)


def build_base_cfg(args: argparse.Namespace) -> DagmaNonlinearNewV2Config:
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
        bias=True,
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
        a_to_p_eps=float(args.a_to_p_eps),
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
        smnc_tau=float(args.smnc_tau),
        smnc_scale_tau=float(args.smnc_scale_tau),
        smnc_gamma=float(args.smnc_gamma),
        smnc_rounds=int(args.smnc_rounds),
        smnc_logit_clip=float(args.smnc_logit_clip),
        head_dtype=str(args.head_dtype),
    )
    valid = {f.name for f in fields(DagmaNonlinearNewV2Config)}
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in valid}
    return DagmaNonlinearNewV2Config(**cfg_kwargs)


def collect_group_metrics_from_disk(group_dir: Path, m_list: Sequence[Tuple[int, Path]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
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
        raw_list.append({k: float(v) for k, v in payload["raw"].items()})
        topk_list.append({k: float(v) for k, v in payload["topk"].items()})
    return raw_list, topk_list, missing_m


def stack_metrics(metrics_list: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    if len(metrics_list) == 0:
        return {}
    keys = sorted(metrics_list[0].keys())
    return {k: np.array([float(m[k]) for m in metrics_list], dtype=np.float64) for k in keys}


def mean_std(per_key: Dict[str, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float]]:
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for k, v in per_key.items():
        mean[k] = float(np.mean(v))
        std[k] = float(np.std(v))
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Nonlinear newv2 inter runner. Supports sampled back/reach order supervision, "
            "legacy fallback, grid search, resume-from-start_m, and disk-based summaries."
        )
    )
    parser.add_argument("--cfg-json", type=str, default=None)
    parser.add_argument("--cfg", action="append", default=None)

    parser.add_argument("--data-dir", type=Path, default=Path("/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_nonlinear"))
    parser.add_argument("--out-dir", type=Path, default=Path("gaussian_nonlinear_newv2_inter_output"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--default-er", type=int, default=None)

    parser.add_argument("--only-d", type=int, default=None)
    parser.add_argument("--only-s0", type=int, default=None)
    parser.add_argument("--only-er", type=int, default=None)
    parser.add_argument("--only-m", type=str, default=None)

    parser.add_argument("--start-d", type=int, default=None)
    parser.add_argument("--start-s0", type=int, default=None)
    parser.add_argument("--start-m", type=int, default=None)
    parser.add_argument("--start-exclusive", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")

    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--order", action="append", default=None, help="sampled node fraction(s)")
    parser.add_argument("--include-incomparable", type=int, default=0)
    parser.add_argument("--exact-k", type=int, default=0)
    parser.add_argument("--order-seed-offset", type=int, default=12345)
    parser.add_argument("--order-mode", type=str, default="both", choices=["none", "both", "only_back", "only_reach"], help="which sampled supervision to use")
    parser.add_argument("--dataset-order-mode", type=str, default="legacy", choices=["legacy", "none"], help="fallback when --order is omitted")
    parser.add_argument("--policy", type=str, default="standard", choices=["standard", "no_cycle"], help="standard: keep current behavior; no_cycle: force mu_cycle=0 while leaving all other hyperparameters unchanged")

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
    parser.add_argument("--hidden", type=int, default=None)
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
    parser.add_argument("--a-to-p-eps", type=float, default=1e-8)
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
    parser.add_argument("--hard-forbid-direct-from-order", type=int, default=1)
    parser.add_argument("--smnc-gamma", type=float, default=1.0)
    parser.add_argument("--smnc-tau", type=float, default=0.1)
    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)
    parser.add_argument("--smnc-rounds", type=int, default=0)
    parser.add_argument("--smnc-logit-clip", type=float, default=50.0)
    parser.add_argument("--head-dtype", type=str, default="float32")

    parser.add_argument("--grid-mu-init", action="append", default=None)
    parser.add_argument("--grid-mu-order", action="append", default=None)
    parser.add_argument("--grid-mu-cycle", action="append", default=None)
    parser.add_argument("--grid-lr", action="append", default=None)
    parser.add_argument("--grid-smnc-gamma", action="append", default=None)
    parser.add_argument("--grid-smnc-tau", action="append", default=None)
    parser.add_argument("--grid-smnc-scale-tau", action="append", default=None)
    parser.add_argument("--grid-barrier-on", action="append", default=None)
    parser.add_argument("--grid-hard-forbid", action="append", default=None)
    parser.add_argument("--grid-hidden", action="append", default=None)

    args = parser.parse_args()
    start_flags = [args.start_d is not None, args.start_s0 is not None, args.start_m is not None]
    if any(start_flags) and not all(start_flags):
        parser.error("--start-d, --start-s0, --start-m must be provided together")

    device = torch.device("cuda" if (args.device is None and torch.cuda.is_available()) else (args.device or "cpu"))
    only_m: Optional[List[int]] = None
    if args.only_m:
        only_m = [int(x) for x in args.only_m.split(",") if x.strip()]

    parsed_order_values = _parse_float_values(args.order)
    if str(args.order_mode) == "none":
        order_values: List[Optional[float]] = [None]
    else:
        order_values = parsed_order_values if len(parsed_order_values) > 0 else [None]

    cfg_base = build_base_cfg(args)
    cfg_base = apply_cfg_overrides(cfg_base, _load_json_overrides(args.cfg_json))
    cfg_base = apply_cfg_overrides(cfg_base, _parse_kv_overrides(args.cfg))

    grid_mu_init = _parse_float_values(args.grid_mu_init, [float(cfg_base.mu_init)])
    grid_mu_order = _parse_float_values(args.grid_mu_order, [float(cfg_base.mu_order)])
    grid_mu_cycle = [0.0] if str(args.policy) == "no_cycle" else _parse_float_values(args.grid_mu_cycle, [float(cfg_base.mu_cycle)])
    grid_lr = _parse_float_values(args.grid_lr, [float(cfg_base.lr)])
    grid_smnc_gamma = _parse_float_values(args.grid_smnc_gamma, [float(cfg_base.smnc_gamma)])
    grid_smnc_tau = _parse_float_values(args.grid_smnc_tau, [float(cfg_base.smnc_tau)])
    grid_smnc_scale_tau = _parse_float_values(args.grid_smnc_scale_tau, [float(cfg_base.smnc_scale_tau)])
    grid_barrier_on = _parse_str_values(args.grid_barrier_on, [str(cfg_base.barrier_on)])
    grid_hard_forbid = _parse_bool_values(args.grid_hard_forbid, [bool(cfg_base.hard_forbid_direct_from_order)])
    grid_hidden = [int(x) for x in _parse_float_values(args.grid_hidden, [])]

    items = find_datasets(args.data_dir.resolve(), recursive=bool(args.recursive), default_er=args.default_er)
    groups: Dict[Tuple[int, int, int], List[Tuple[int, Path]]] = {}
    only_m_set = set(map(int, only_m)) if only_m is not None else None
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
    start_inclusive = not bool(args.start_exclusive)
    hidden_grid_effective = [None] if len(grid_hidden) == 0 else [int(x) for x in grid_hidden]

    experiments = list(product(
        order_values,
        grid_mu_init,
        grid_mu_order,
        grid_mu_cycle,
        grid_lr,
        grid_smnc_gamma,
        grid_smnc_tau,
        grid_smnc_scale_tau,
        grid_barrier_on,
        grid_hard_forbid,
        hidden_grid_effective,
    ))

    for (order_value, mu_init_v, mu_order_v, mu_cycle_v, lr_v, gamma_v, tau_v, stau_v, barrier_on_v, hard_forbid_v, hidden_v) in experiments:
        sampled_order_enabled = (str(args.order_mode) != "none") and (order_value is not None)
        order_tag = "no_order" if str(args.order_mode) == "none" else ("dataset_fallback" if (order_value is None) else f"order={float(order_value):g}")
        hidden_tag = "auto" if hidden_v is None else f"{int(hidden_v)}"
        policy_tag = "" if str(args.policy) == "standard" else f"policy_{args.policy}__"
        exp_name = (
            f"{policy_tag}{order_tag}__mode={args.order_mode}__incmp={int(bool(args.include_incomparable))}__barrier={barrier_on_v}__"
            f"mu={mu_init_v:g}__muord={mu_order_v:g}__mucyc={mu_cycle_v:g}__lr={lr_v:g}__"
            f"gamma={gamma_v:g}__tau={tau_v:g}__stau={stau_v:g}__hard={int(bool(hard_forbid_v))}__hidden={hidden_tag}"
        )
        exp_dir = out_root / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            if (args.start_d is not None) and (int(d), int(s0)) < (int(args.start_d), int(args.start_s0)):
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

            hidden_override = int(hidden_v) if hidden_v is not None else args.hidden
            hidden_d = auto_hidden_by_d(int(d), hidden_override)
            cfg_group = replace(
                cfg_base,
                hidden=int(hidden_d),
                mu_init=float(mu_init_v),
                mu_order=float(mu_order_v),
                mu_cycle=float(mu_cycle_v),
                lr=float(lr_v),
                smnc_gamma=float(gamma_v),
                smnc_tau=float(tau_v),
                smnc_scale_tau=float(stau_v),
                barrier_on=str(barrier_on_v),
                hard_forbid_direct_from_order=bool(hard_forbid_v),
            )

            group_dir = exp_dir / f"d{d}_s0{s0}_er{er}_result"
            group_dir.mkdir(parents=True, exist_ok=True)
            group_log = group_dir / "run.log"

            with tee_to(group_log):
                print("\n" + "-" * 80)
                print(f"[GROUP] {order_tag} d={d} s0={s0} er={er} (#datasets total_m={len(m_list)} run_now={len(run_list)})")
                print(f"[GROUP_LOG] -> {group_log}")
                print(
                    f"[CFG] mu_init={cfg_group.mu_init} mu_order={cfg_group.mu_order} mu_cycle={cfg_group.mu_cycle} "
                    f"warm_iter={cfg_group.warm_iter} max_iter={cfg_group.max_iter} lr={cfg_group.lr} hidden={cfg_group.hidden} "
                    f"barrier_on={cfg_group.barrier_on} hard_forbid={cfg_group.hard_forbid_direct_from_order} "
                    f"gamma={cfg_group.smnc_gamma} tau={cfg_group.smnc_tau}/{cfg_group.smnc_scale_tau}"
                )
                print(f"[CFG_JSON] {json.dumps(_to_jsonable(asdict(cfg_group)), ensure_ascii=False)}")
                print(f"[POLICY] policy={args.policy} forced_mu_cycle_zero={int(str(args.policy) == 'no_cycle')}")
                print(f"[ORDER_MODE] sampled={sampled_order_enabled} order_mode={args.order_mode} include_incomparable={bool(args.include_incomparable)} exact_k={bool(args.exact_k)}")
                print(f"[RESUME] start_d={args.start_d} start_s0={args.start_s0} start_m={args.start_m} start_inclusive={start_inclusive} skip_existing={bool(args.skip_existing)}")
                print("-" * 80)

                for idx, (mid, dataset_path) in enumerate(run_list, start=1):
                    m_dir = group_dir / f"m={mid}"
                    metrics_path = m_dir / "metrics.json"
                    result_path = m_dir / "result.pt"
                    already_done = metrics_path.exists() and result_path.exists()
                    if bool(args.skip_existing) and already_done:
                        print("\n" + "." * 80)
                        print(f"[SKIP] m={mid} existing -> {dataset_path.name}")
                        print("." * 80)
                        continue

                    seed = int(args.base_seed + 1000 * mid + 10 * int(d) + int(s0))
                    print("\n" + "." * 80)
                    print(f"[DATA] m={mid} seed={seed} path={dataset_path.name} run_idx={idx}/{len(run_list)}")
                    print("." * 80)

                    dataset = torch.load(dataset_path, map_location=device)
                    W_true = dataset["W_true"].to(device)
                    X = dataset["X"].to(device)
                    dataset_seed = int(dataset.get("seed", seed))
                    G_true_struct = (W_true.detach().cpu().numpy() != 0)

                    order_bundle: OrderBundle = {"use_order": False}
                    order_source = "none"
                    ord_stats: Dict[str, Any] = {}
                    forbidden_mask: Optional[torch.Tensor] = None

                    if str(args.order_mode) == "none":
                        order_source = "none"
                    elif sampled_order_enabled:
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
                        (
                            order_back,
                            back_mask,
                            order_reach,
                            reach_mask,
                            _,
                            _,
                            reach_true,
                            ord_stats,
                        ) = out
                        order_bundle = {
                            "use_order": bool(float(cfg_group.mu_order) != 0.0 or bool(cfg_group.hard_forbid_direct_from_order)),
                            "order_back": order_back,
                            "back_mask": back_mask,
                            "order_reach": order_reach,
                            "reach_mask": reach_mask,
                            "reach_true": reach_true,
                        }
                        forbidden_mask = _make_forbidden_mask(order_bundle)
                        order_source = "sampled_inter"
                    elif str(args.order_mode) != "none" and args.dataset_order_mode == "legacy":
                        order_O_ds = dataset.get("G_obs", None)
                        order_M_ds = dataset.get("Mask", None)
                        if (order_O_ds is not None) and (order_M_ds is not None):
                            order_O = torch.as_tensor(order_O_ds, dtype=torch.float32, device=device)
                            order_M = torch.as_tensor(order_M_ds, dtype=torch.float32, device=device)
                            order_bundle = {
                                "use_order": bool(float(cfg_group.mu_order) != 0.0 or bool(cfg_group.hard_forbid_direct_from_order)),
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

                    m_dir.mkdir(parents=True, exist_ok=True)
                    set_all_seeds(seed)
                    model = DagmaTorchNonlinearWGNewV2(int(d), device=device, dtype=torch.float64, verbose=bool(cfg_group.verbose))
                    A_est = _fit_with_order(model, X, cfg_group, order_bundle if str(args.order_mode) != "none" else None, args.order_mode)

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

                    A_topk = hard_adj_topk_global(A_est.contiguous(), k=int(s0))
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

                    metrics_payload = {
                        "d": int(d),
                        "s0": int(s0),
                        "er": int(er),
                        "m": int(mid),
                        "seed": int(seed),
                        "dataset_seed": int(dataset_seed),
                        "dataset_path": str(dataset_path),
                        "order_value": (None if order_value is None else float(order_value)),
                        "order_source": order_source,
                        "order_mode": str(args.order_mode),
                        "dataset_order_mode": str(args.dataset_order_mode),
                        "include_incomparable": bool(args.include_incomparable),
                        "exact_k": bool(args.exact_k),
                        "order_seed_offset": int(args.order_seed_offset),
                        "hidden_used": int(hidden_d),
                        "used_order": bool(order_bundle.get("use_order", False)),
                        "ord_stats": _to_jsonable(ord_stats),
                        "cfg_used": _to_jsonable(asdict(cfg_group)),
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
                            "A_topk": A_topk.detach().cpu(),
                            "W_mag_est": model.W_mag_est.detach().cpu() if getattr(model, "W_mag_est", None) is not None else None,
                            "G_est": model.G_est.detach().cpu() if getattr(model, "G_est", None) is not None else None,
                            "scale_scores_est": model.scale_scores_est.detach().cpu() if getattr(model, "scale_scores_est", None) is not None else None,
                            "S_all_est": model.S_all_est.detach().cpu() if getattr(model, "S_all_est", None) is not None else None,
                            "R_all_est": model.R_all_est.detach().cpu() if getattr(model, "R_all_est", None) is not None else None,
                            "order_back": order_bundle.get("order_back").detach().cpu() if isinstance(order_bundle.get("order_back"), torch.Tensor) else None,
                            "back_mask": order_bundle.get("back_mask").detach().cpu() if isinstance(order_bundle.get("back_mask"), torch.Tensor) else None,
                            "order_reach": order_bundle.get("order_reach").detach().cpu() if isinstance(order_bundle.get("order_reach"), torch.Tensor) else None,
                            "reach_mask": order_bundle.get("reach_mask").detach().cpu() if isinstance(order_bundle.get("reach_mask"), torch.Tensor) else None,
                            "forbidden_mask": forbidden_mask.detach().cpu() if isinstance(forbidden_mask, torch.Tensor) else None,
                        },
                        result_path,
                    )
                    print(
                        f"[RESULT] m={mid} order_source={order_source} used_order={int(bool(order_bundle.get('use_order', False)))} "
                        f"nnz={int((A_est != 0).sum().item())} RAW pair_shd={m_raw['shd_structural']:.0f} "
                        f"dir_shd={m_raw['shd_directed_edgewise']:.0f} TOPK pair_shd={m_topk['shd_structural']:.0f} "
                        f"dir_shd={m_topk['shd_directed_edgewise']:.0f}"
                    )

                raw_list, topk_list, missing_m = collect_group_metrics_from_disk(group_dir, m_list)
                if len(raw_list) == 0 or len(topk_list) == 0:
                    print(f"[WARN] No usable metrics found on disk for {group_dir}; skip summary writing.")
                    continue
                per_key_raw = stack_metrics(raw_list)
                per_key_topk = stack_metrics(topk_list)
                mean_raw, std_raw = mean_std(per_key_raw)
                mean_topk, std_topk = mean_std(per_key_topk)
                summary = {
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "order_value": (None if order_value is None else float(order_value)),
                    "order_mode": str(args.order_mode),
                    "policy": str(args.policy),
                    "num_m_expected": int(len(m_list)),
                    "num_m_found": int(len(raw_list)),
                    "missing_m": [int(x) for x in missing_m],
                    "cfg_used": _to_jsonable(asdict(cfg_group)),
                    "raw_mean": mean_raw,
                    "raw_std": std_raw,
                    "topk_mean": mean_topk,
                    "topk_std": std_topk,
                }
                save_json(group_dir / "summary.json", summary)
                print(f"[SUMMARY_STATUS] found={len(raw_list)}/{len(m_list)} missing_m={missing_m if missing_m else '[]'}")
                print(f"[RAW] mean/std = {json.dumps(_to_jsonable(mean_raw), ensure_ascii=False)} / {json.dumps(_to_jsonable(std_raw), ensure_ascii=False)}")
                print(f"[TOPK] mean/std = {json.dumps(_to_jsonable(mean_topk), ensure_ascii=False)} / {json.dumps(_to_jsonable(std_topk), ensure_ascii=False)}")
                print(f"Saved group dir: {group_dir}")

    # Build per-dataset-instance leaderboard: each (d, s0, er, m) gets its own sorted list
    leaderboard_groups: Dict[str, List[Dict[str, Any]]] = {}
    for (d, s0, er), m_list in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        for mid, _ in m_list:
            gk = f"d{int(d)}_s0{int(s0):04d}_er{int(er)}_m{int(mid)}"
            rows_for_instance: List[Dict[str, Any]] = []
            for (order_value, mu_init_v, mu_order_v, mu_cycle_v, lr_v, gamma_v, tau_v, stau_v, barrier_on_v, hard_forbid_v, hidden_v) in experiments:
                sampled_order_enabled = order_value is not None
                order_tag = "no_order" if (sampled_order_enabled is False and str(args.order_mode) == "none") else ("dataset_fallback" if order_value is None else f"order={float(order_value):g}")
                hidden_tag = "auto" if hidden_v is None else f"{int(hidden_v)}"
                policy_tag = "" if str(args.policy) == "standard" else f"policy_{args.policy}__"
                exp_name = (
                    f"{policy_tag}{order_tag}__mode={str(args.order_mode)}__incmp={int(bool(args.include_incomparable))}__"
                    f"barrier={barrier_on_v}__mu={mu_init_v:g}__muord={mu_order_v:g}__"
                    f"mucyc={mu_cycle_v:g}__lr={lr_v:g}__gamma={gamma_v:g}__tau={tau_v:g}__stau={stau_v:g}__"
                    f"hard={int(bool(hard_forbid_v))}__hidden={hidden_tag}"
                )
                metrics_path = out_root / exp_name / f"d{int(d)}_s0{int(s0)}_er{int(er)}_result" / f"m={int(mid)}" / "metrics.json"
                payload = _load_json_file(metrics_path)
                if payload is None or ("raw" not in payload) or ("topk" not in payload):
                    continue
                rows_for_instance.append({
                    "exp_name": exp_name,
                    "d": int(d),
                    "s0": int(s0),
                    "er": int(er),
                    "m": int(mid),
                    "order_value": (None if order_value is None else float(order_value)),
                    "order_mode": str(args.order_mode),
                    "policy": str(args.policy),
                    "raw_pair_shd": float(payload["raw"].get("shd_structural", float("inf"))),
                    "raw_dir_shd": float(payload["raw"].get("shd_directed_edgewise", float("inf"))),
                    "topk_pair_shd": float(payload["topk"].get("shd_structural", float("inf"))),
                    "metrics_path": str(metrics_path),
                })
            leaderboard_groups[gk] = sorted(
                rows_for_instance,
                key=lambda x: (x["raw_pair_shd"], x["raw_dir_shd"], x["topk_pair_shd"], x["exp_name"]),
            )

    save_json(
        out_root / "leaderboard.json",
        {
            "group_order": sorted(leaderboard_groups.keys()),
            "groups": leaderboard_groups,
        },
    )


if __name__ == "__main__":
    main()
