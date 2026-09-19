#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_int_list(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    out: List[int] = []
    for token in str(value).split(","):
        token = token.strip()
        if token:
            out.append(int(token))
    return out


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(dict(payload)), f, ensure_ascii=False, indent=2, sort_keys=True)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stable_config_hash(config: Mapping[str, Any]) -> str:
    text = json.dumps(to_jsonable(dict(config)), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def git_commit(path: Path) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return proc.stdout.strip() or None
    except Exception:
        return None


def hardware_info(device: Optional[torch.device] = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cpu_model": platform.processor() or None,
        "cpu_count_logical": os.cpu_count(),
    }
    if device is not None:
        info["device"] = str(device)
        if device.type == "cuda" and torch.cuda.is_available():
            idx = device.index if device.index is not None else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            info.update(
                {
                    "cuda_available": True,
                    "cuda_device_index": int(idx),
                    "cuda_device_name": props.name,
                    "cuda_total_memory_bytes": int(props.total_memory),
                    "cuda_version": torch.version.cuda,
                }
            )
        else:
            info["cuda_available"] = bool(torch.cuda.is_available())
    return info


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def warm_up_torch(device: torch.device, dtype: torch.dtype = torch.float64) -> None:
    if device.type == "cuda":
        a = torch.randn((32, 32), device=device, dtype=dtype)
        _ = a @ a
        sync_device(device)


def is_dag_numpy(adj: np.ndarray) -> bool:
    graph = np.asarray(adj, dtype=bool).copy()
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        return False
    np.fill_diagonal(graph, False)
    indeg = graph.sum(axis=0).astype(np.int64)
    stack = np.flatnonzero(indeg == 0).tolist()
    visited = 0
    while stack:
        node = stack.pop()
        visited += 1
        for child in np.flatnonzero(graph[node]):
            indeg[child] -= 1
            if indeg[child] == 0:
                stack.append(int(child))
    return visited == graph.shape[0]


def hard_adj_topk_global(A: torch.Tensor, k: int) -> torch.Tensor:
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
    threshold = top_vals.min()
    keep = (A.abs() >= threshold) & mask
    if int(keep.sum().item()) > k:
        flat_abs = A.abs().masked_fill(~mask, -1.0).flatten()
        _, top_idx = torch.topk(flat_abs, k=k, largest=True, sorted=False)
        keep_flat = torch.zeros_like(flat_abs, dtype=torch.bool)
        keep_flat[top_idx] = True
        keep = keep_flat.view_as(A)
    out = torch.zeros_like(A)
    out[keep] = A[keep]
    return out


def eval_dag_metrics_whole(true_adj: np.ndarray, pred_adj: np.ndarray) -> Dict[str, float]:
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
    fpr_dir = fp_dir / max(fp_dir + tn_dir, 1)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "pred_size_und": float(int(pred_skel_u.sum())),
        "reversed": float(reversed_edges),
        "shd_structural": float(fp + fn + reversed_edges),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp_dir": float(tp_dir),
        "fp_dir": float(fp_dir),
        "fn_dir": float(fn_dir),
        "tn_dir": float(tn_dir),
        "pred_size_dir": float(int(pred_adj.sum())),
        "prec_dir": float(prec_dir),
        "rec_dir": float(rec_dir),
        "f1_dir": float(f1_dir),
        "fdr_dir": float(fdr_dir),
        "tpr_dir": float(rec_dir),
        "fpr_dir": float(fpr_dir),
        "shd_directed_edgewise": float(fp_dir + fn_dir),
    }


def flatten_metrics(prefix: str, metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(to_jsonable(value), sort_keys=True, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k, "")) for k in fields})


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def summarize_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_keys: Sequence[str],
    numeric_fields: Sequence[str],
) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        groups.setdefault(key, []).append(row)

    summary: List[Dict[str, Any]] = []
    for key, group in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        out: Dict[str, Any] = {k: v for k, v in zip(group_keys, key)}
        out["n_runs"] = len(group)
        for field in numeric_fields:
            vals = [v for v in (_as_float(row.get(field)) for row in group) if v is not None]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            out[f"{field}_mean"] = float(arr.mean())
            out[f"{field}_std_sample"] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            out[f"{field}_std_population"] = float(arr.std(ddof=0))
            out[f"{field}_min"] = float(arr.min())
            out[f"{field}_max"] = float(arr.max())
        summary.append(out)
    return summary


def default_summary_fields() -> List[str]:
    return [
        "runtime_fit_sec",
        "runtime_eval_sec",
        "runtime_total_sec",
        "raw_shd_structural",
        "raw_shd_directed_edgewise",
        "raw_f1_dir",
        "raw_pred_size_dir",
        "topk_shd_structural",
        "topk_shd_directed_edgewise",
        "topk_f1_dir",
        "topk_pred_size_dir",
        "is_dag_raw",
        "is_dag_topk",
    ]