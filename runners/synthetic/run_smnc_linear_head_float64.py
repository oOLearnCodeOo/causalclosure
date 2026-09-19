#!/usr/bin/env python3
"""Run the linear SMNC float64-head ablation from frozen per-task configs.

This runner treats the metrics files in a completed reference experiment as a
configuration manifest.  For every selected (d, s0, er, m) task it recreates
the exact stored ``cfg_used`` and changes exactly one field::

    head_dtype: "float32" -> "float64"

In particular, ``smnc_rounds`` remains zero, so the model still resolves the
full closure depth as ``ceil(log2(d))``.  CUDA is synchronized around
``model.fit`` so ``runtime_fit_sec`` is a useful paired wall-clock measurement
rather than asynchronous launch time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
if not (PROJECT_ROOT / "src").is_dir():
    # Allows pre-install validation from a temporary staging directory.
    PROJECT_ROOT = Path("/scratch/sfeng51/SMNC_proj")
SRC_DIR = PROJECT_ROOT / "src"
RUNNER_DIR = PROJECT_ROOT / "runners" / "synthetic"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

from differentiable_order_wg_newv2_debug import (  # noqa: E402
    DagmaTorchLinearWGNewV2,
    DagmaWGNewV2Config,
)
from run_differentiable_order_wg_newv2_debug import (  # noqa: E402
    compute_cov_cond,
    eval_dag_metrics_whole,
    hard_adj_topk_global,
    safe_torch_load,
)


DEFAULT_REFERENCE_ROOT = Path(
    "/scratch/sfeng51/SMNC_proj/results/smnc_rep_0807_per_m_lambda/"
    "policy_cov_03_03__mode=none__incmp=0__barrier=A__mu=adaptive__"
    "muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__"
    "hard=0__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__"
    "cyhead=smnc_final"
)
DEFAULT_OUT_DIR = Path("/scratch/sfeng51/SMNC_proj/results/smnc_linear_head_float64_per_m")
MODE_NAME = "head_float64"
REFERENCE_HEAD_DTYPE = "float32"
TEST_HEAD_DTYPE = "float64"
EXPECTED_CHANGED_CFG_FIELDS = frozenset({"head_dtype"})

GROUP_RE = re.compile(r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$")
M_RE = re.compile(r"^m=(?P<m>\d+)$")
CFG_FIELD_NAMES = {f.name for f in fields(DagmaWGNewV2Config)}


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def atomic_save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(jsonable(payload), handle, ensure_ascii=False, indent=2, allow_nan=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(dict(payload), tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def parse_int_set(raw: Optional[str]) -> Optional[set[int]]:
    if raw is None:
        return None
    values = {int(token.strip()) for token in raw.split(",") if token.strip()}
    if not values:
        raise ValueError("An integer filter was supplied but contained no values")
    return values


def full_rounds(d: int) -> int:
    return 0 if int(d) <= 1 else int(math.ceil(math.log2(int(d))))


def ablation_metadata(d: int) -> Dict[str, int | str]:
    k_full = full_rounds(d)
    return {
        "mode": MODE_NAME,
        "field": "head_dtype",
        "reference_value": REFERENCE_HEAD_DTYPE,
        "test_value": TEST_HEAD_DTYPE,
        "cfg_smnc_rounds": 0,
        "full_rounds": int(k_full),
        "resolved_smnc_rounds": int(k_full),
        "covered_path_hops": int(2**k_full),
        "rounds_formula": "cfg smnc_rounds=0 => ceil(log2(d))",
    }


def set_all_seeds(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def discover_reference_tasks(reference_root: Path) -> List[Dict[str, Any]]:
    reference_root = reference_root.resolve()
    if not reference_root.is_dir():
        raise FileNotFoundError(f"Reference experiment root does not exist: {reference_root}")
    tasks: List[Dict[str, Any]] = []
    seen: set[Tuple[int, int, int, int]] = set()
    for metrics_path in sorted(reference_root.glob("d*_s0*_er*_result/m=*/metrics.json")):
        group_match = GROUP_RE.fullmatch(metrics_path.parent.parent.name)
        m_match = M_RE.fullmatch(metrics_path.parent.name)
        if group_match is None or m_match is None:
            continue
        key = (
            int(group_match.group("d")),
            int(group_match.group("s0")),
            int(group_match.group("er")),
            int(m_match.group("m")),
        )
        if key in seen:
            raise RuntimeError(f"Duplicate reference task {key}: {metrics_path}")
        payload = load_json(metrics_path)
        payload_key = tuple(int(payload[name]) for name in ("d", "s0", "er", "m"))
        if payload_key != key:
            raise ValueError(f"Path/JSON task mismatch at {metrics_path}: {key} != {payload_key}")
        cfg_reference = payload.get("cfg_used")
        if not isinstance(cfg_reference, dict):
            raise ValueError(f"Missing cfg_used object: {metrics_path}")
        missing_cfg = sorted(CFG_FIELD_NAMES - set(cfg_reference))
        extra_cfg = sorted(set(cfg_reference) - CFG_FIELD_NAMES)
        if missing_cfg or extra_cfg:
            raise ValueError(
                f"Config schema mismatch at {metrics_path}: missing={missing_cfg}, extra={extra_cfg}"
            )
        reference_invariants = {
            "order_mode": payload.get("order_mode") == "none",
            "dataset_order_mode": payload.get("dataset_order_mode") == "none",
            "used_order": payload.get("used_order") is False,
            "smnc_backend": str(payload.get("smnc_backend")) == "stable_gemm",
            "cycle_head": str(payload.get("cycle_head")) == "smnc_final",
            "cfg_smnc_rounds": int(cfg_reference.get("smnc_rounds", -1)) == 0,
            "cfg_head_dtype": str(cfg_reference.get("head_dtype")) == REFERENCE_HEAD_DTYPE,
            "cfg_smnc_backend": str(cfg_reference.get("smnc_matmul_backend")) == "stable_gemm",
            "cfg_mu_rel": float(cfg_reference.get("mu_rel", float("nan"))) == 0.0,
            "cfg_hard_forbid": cfg_reference.get("hard_forbid_direct_from_order") is False,
        }
        failed_invariants = [name for name, ok in reference_invariants.items() if not ok]
        if failed_invariants:
            raise ValueError(
                f"Reference task is not the expected no-order stable SMNC-final baseline at "
                f"{metrics_path}; failed={failed_invariants}"
            )
        dataset_path = Path(str(payload.get("dataset_path", "")))
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset from reference metrics is missing: {dataset_path}")
        dataset_stat = dataset_path.stat()
        tasks.append(
            {
                "key": key,
                "metrics_path": metrics_path.resolve(),
                "payload": payload,
                "cfg_reference": cfg_reference,
                "cfg_reference_sha256": sha256_json(cfg_reference),
                "metrics_sha256": sha256_file(metrics_path),
                "dataset_path": dataset_path.resolve(),
                "dataset_size_bytes": int(dataset_stat.st_size),
                "dataset_mtime_ns": int(dataset_stat.st_mtime_ns),
            }
        )
        seen.add(key)
    if not tasks:
        raise RuntimeError(f"No reference metrics discovered under {reference_root}")
    tasks.sort(key=lambda item: item["key"])
    return tasks


def select_tasks(tasks: Sequence[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    only_d = parse_int_set(args.only_d)
    only_s0 = parse_int_set(args.only_s0)
    only_er = parse_int_set(args.only_er)
    only_m = parse_int_set(args.only_m)
    selected = []
    for task in tasks:
        d, s0, er, m = task["key"]
        if only_d is not None and d not in only_d:
            continue
        if only_s0 is not None and s0 not in only_s0:
            continue
        if only_er is not None and er not in only_er:
            continue
        if only_m is not None and m not in only_m:
            continue
        selected.append(task)
    if args.limit is not None:
        if int(args.limit) <= 0:
            raise ValueError("--limit must be positive")
        selected = selected[: int(args.limit)]
    if not selected:
        raise RuntimeError("The supplied filters selected no reference tasks")
    return selected


def changed_cfg_fields(
    reference_cfg: Mapping[str, Any], test_cfg: Mapping[str, Any]
) -> set[str]:
    keys = set(reference_cfg) | set(test_cfg)
    return {key for key in keys if reference_cfg.get(key) != test_cfg.get(key)}


def build_cfg(task: Mapping[str, Any]) -> Tuple[DagmaWGNewV2Config, Dict[str, Any]]:
    cfg_reference = dict(task["cfg_reference"])
    if int(cfg_reference.get("smnc_rounds", 0)) != 0:
        raise ValueError(
            f"Reference task {task['key']} has smnc_rounds={cfg_reference.get('smnc_rounds')}; "
            "this ablation requires the auto/full reference (smnc_rounds=0)"
        )
    if str(cfg_reference.get("head_dtype")) != REFERENCE_HEAD_DTYPE:
        raise ValueError(
            f"Reference task {task['key']} has head_dtype={cfg_reference.get('head_dtype')!r}; "
            f"expected {REFERENCE_HEAD_DTYPE!r}"
        )
    cfg_test = dict(cfg_reference)
    cfg_test["head_dtype"] = TEST_HEAD_DTYPE
    changed = changed_cfg_fields(cfg_reference, cfg_test)
    if changed != EXPECTED_CHANGED_CFG_FIELDS:
        raise RuntimeError(
            f"Float64-head intervention for {task['key']} changed {sorted(changed)}; "
            f"expected exactly {sorted(EXPECTED_CHANGED_CFG_FIELDS)}"
        )
    if int(cfg_test["smnc_rounds"]) != 0:
        raise RuntimeError(f"Float64-head intervention changed smnc_rounds for {task['key']}")
    cfg = DagmaWGNewV2Config(**cfg_test)
    cfg_materialized = asdict(cfg)
    materialized_changed = changed_cfg_fields(cfg_reference, cfg_materialized)
    if materialized_changed != EXPECTED_CHANGED_CFG_FIELDS:
        raise RuntimeError(
            f"Dataclass materialization for {task['key']} changed "
            f"{sorted(materialized_changed)}; expected only head_dtype"
        )
    return cfg, cfg_test


def output_paths(out_root: Path, key: Tuple[int, int, int, int]) -> Tuple[Path, Path, Path]:
    d, s0, er, m = key
    group_dir = out_root / MODE_NAME / f"d{d}_s0{s0}_er{er}_result"
    m_dir = group_dir / f"m={m}"
    return group_dir, m_dir / "metrics.json", m_dir / "result.pt"


def skip_payload_is_valid(
    payload: Mapping[str, Any], task: Mapping[str, Any], cfg_test: Mapping[str, Any]
) -> Tuple[bool, str]:
    expected_key = tuple(int(v) for v in task["key"])
    try:
        actual_key = tuple(int(payload[name]) for name in ("d", "s0", "er", "m"))
    except Exception:
        return False, "missing task identity"
    if actual_key != expected_key:
        return False, f"task identity {actual_key} != {expected_key}"
    ablation = payload.get("ablation")
    if not isinstance(ablation, Mapping):
        return False, "missing ablation metadata"
    expected_meta = ablation_metadata(expected_key[0])
    if str(ablation.get("mode")) != MODE_NAME:
        return False, f"mode={ablation.get('mode')}"
    for field, expected_value in expected_meta.items():
        if ablation.get(field) != expected_value:
            return False, f"ablation.{field}={ablation.get(field)!r} != {expected_value!r}"
    reference = payload.get("reference")
    if not isinstance(reference, Mapping):
        return False, "missing reference metadata"
    if str(reference.get("cfg_sha256")) != str(task["cfg_reference_sha256"]):
        return False, "reference config hash mismatch"
    if str(reference.get("metrics_sha256")) != str(task["metrics_sha256"]):
        return False, "reference metrics hash mismatch"
    if str(reference.get("dataset_path")) != str(task["dataset_path"]):
        return False, "reference dataset path mismatch"
    if int(reference.get("dataset_size_bytes", -1)) != int(task["dataset_size_bytes"]):
        return False, "reference dataset size mismatch"
    if int(reference.get("dataset_mtime_ns", -1)) != int(task["dataset_mtime_ns"]):
        return False, "reference dataset mtime mismatch"
    cfg_used = payload.get("cfg_used")
    if not isinstance(cfg_used, Mapping):
        return False, "missing cfg_used"
    if sha256_json(cfg_used) != sha256_json(cfg_test):
        return False, "float64-head config mismatch"
    if changed_cfg_fields(task["cfg_reference"], cfg_used) != EXPECTED_CHANGED_CFG_FIELDS:
        return False, "cfg_used does not differ from reference only in head_dtype"
    if str(cfg_used.get("head_dtype")) != TEST_HEAD_DTYPE:
        return False, f"cfg_used.head_dtype={cfg_used.get('head_dtype')!r}"
    if int(cfg_used.get("smnc_rounds", -1)) != 0:
        return False, f"cfg_used.smnc_rounds={cfg_used.get('smnc_rounds')!r}"
    return True, "ok"


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_task(
    task: Mapping[str, Any],
    *,
    out_root: Path,
    device: torch.device,
    skip_existing: bool,
) -> Dict[str, Any]:
    key = tuple(int(v) for v in task["key"])
    d, s0, er, m = key
    group_dir, metrics_path, result_path = output_paths(out_root, key)
    cfg, cfg_test = build_cfg(task)
    if metrics_path.exists() or result_path.exists():
        if not (metrics_path.is_file() and result_path.is_file()):
            if not skip_existing:
                raise RuntimeError(
                    f"Partial existing output for {key}: {metrics_path.parent}. "
                    "Pass --skip-existing to rerun and atomically repair it."
                )
            print(f"[REPAIR] key={key} partial output will be recomputed: {metrics_path.parent}")
        else:
            existing = load_json(metrics_path)
            valid, reason = skip_payload_is_valid(existing, task, cfg_test)
            if not valid:
                raise RuntimeError(f"Refusing to reuse incompatible output for {key}: {reason}")
            if not skip_existing:
                raise FileExistsError(
                    f"Output already exists for {key}; pass --skip-existing after validation: {metrics_path.parent}"
                )
            result_payload = safe_torch_load(result_path, map_location="cpu")
            if not isinstance(result_payload, Mapping):
                raise RuntimeError(f"Existing result.pt is not a mapping for {key}: {result_path}")
            result_valid, result_reason = skip_payload_is_valid(result_payload, task, cfg_test)
            if not result_valid:
                raise RuntimeError(
                    f"Refusing to reuse incompatible result.pt for {key}: {result_reason}"
                )
            print(
                f"[SKIP] key={key} validated existing output "
                f"runtime={existing.get('runtime_fit_sec')}s"
            )
            return existing

    reference_payload = task["payload"]
    seed = int(reference_payload["seed"])
    dataset_seed_expected = int(reference_payload["dataset_seed"])
    dataset_path = Path(task["dataset_path"])
    dataset = safe_torch_load(dataset_path, map_location=device)
    dataset_seed = int(dataset.get("seed", seed))
    if dataset_seed != dataset_seed_expected:
        raise ValueError(
            f"Dataset seed changed for {key}: file={dataset_seed}, reference={dataset_seed_expected}"
        )
    W_true = dataset["W_true"].to(device=device, dtype=torch.float64)
    X = dataset["X"].to(device=device, dtype=torch.float64)
    if tuple(W_true.shape) != (d, d) or int(X.shape[1]) != d:
        raise ValueError(f"Unexpected data shape for {key}: W={tuple(W_true.shape)} X={tuple(X.shape)}")
    # Match the reference runner's ordering: covariance diagnostics are
    # evaluated before seeding/model construction/fit.
    cov_cond_recomputed = float(compute_cov_cond(X))
    cov_cond_reference = float(reference_payload["cov_cond"])

    set_all_seeds(seed)
    model = DagmaTorchLinearWGNewV2(
        d=d, work_device=device, dtype=torch.float64, verbose=bool(cfg.verbose)
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cuda_sync(device)
    start = time.perf_counter()
    A_est = model.fit(
        X,
        cfg,
        return_device=torch.device("cpu"),
        order_O=None,
        order_M=None,
        extra_relations=None,
    )
    cuda_sync(device)
    runtime_fit_sec = float(time.perf_counter() - start)
    peak_cuda_memory_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )

    W_true_cpu = W_true.detach().cpu()
    G_true = W_true_cpu.numpy() != 0
    np.fill_diagonal(G_true, False)
    A_abs = A_est.detach().abs().cpu().numpy()
    G_hat = A_abs > 0.0
    np.fill_diagonal(G_hat, False)
    metrics_raw = eval_dag_metrics_whole(G_true, G_hat)
    metrics_raw["forbidden_direct_edge_rate"] = float("nan")
    metrics_raw["forbidden_reach_violation"] = float("nan")

    offdiag = ~torch.eye(d, dtype=torch.bool)
    topk = int((W_true_cpu[offdiag] != 0).sum().item())
    A_topk = hard_adj_topk_global(A_est.contiguous(), k=topk)
    G_hat_topk = A_topk.detach().abs().cpu().numpy() > 0.0
    np.fill_diagonal(G_hat_topk, False)
    metrics_topk = eval_dag_metrics_whole(G_true, G_hat_topk)
    metrics_topk["forbidden_direct_edge_rate"] = float("nan")
    metrics_topk["forbidden_reach_violation"] = float("nan")

    A_raw = model.A_raw_est.detach().cpu() if model.A_raw_est is not None else A_est.detach().cpu()
    ablation = ablation_metadata(d)
    reference_meta = {
        "metrics_path": str(task["metrics_path"]),
        "metrics_sha256": str(task["metrics_sha256"]),
        "cfg_sha256": str(task["cfg_reference_sha256"]),
        "dataset_path": str(task["dataset_path"]),
        "dataset_size_bytes": int(task["dataset_size_bytes"]),
        "dataset_mtime_ns": int(task["dataset_mtime_ns"]),
        "raw": reference_payload.get("raw"),
        "topk": reference_payload.get("topk"),
    }
    payload: Dict[str, Any] = {
        "d": d,
        "s0": s0,
        "er": er,
        "m": m,
        "seed": seed,
        "dataset_seed": dataset_seed,
        "dataset_path": str(dataset_path),
        "cov_cond": cov_cond_reference,
        "cov_cond_recomputed": cov_cond_recomputed,
        "cov_cond_recomputed_delta": cov_cond_recomputed - cov_cond_reference,
        "policy": reference_payload.get("policy"),
        "policy_info": reference_payload.get("policy_info"),
        "order_value": reference_payload.get("order_value"),
        "order_source": reference_payload.get("order_source"),
        "order_mode": reference_payload.get("order_mode", "none"),
        "dataset_order_mode": reference_payload.get("dataset_order_mode"),
        "smnc_backend": str(cfg.smnc_matmul_backend),
        "cycle_head": str(cfg.cycle_head),
        "cfg_used": asdict(cfg),
        "cfg_reference": dict(task["cfg_reference"]),
        "reference": reference_meta,
        "ablation": ablation,
        "runtime_fit_sec": runtime_fit_sec,
        "peak_cuda_memory_bytes": peak_cuda_memory_bytes,
        "device": str(device),
        "raw": {k: float(v) for k, v in metrics_raw.items()},
        "topk": {k: float(v) for k, v in metrics_topk.items()},
    }
    result_payload: Dict[str, Any] = {
        **payload,
        "metrics_raw": metrics_raw,
        "metrics_topk": metrics_topk,
        "A_est": A_est.detach().cpu(),
        "A_raw_est": A_raw,
        "A_topk": A_topk.detach().cpu(),
        "W_est": model.Wf_est.detach().cpu() if model.Wf_est is not None else None,
        "Wf_est": model.Wf_est.detach().cpu() if model.Wf_est is not None else None,
        "G_est": model.G_est.detach().cpu() if model.G_est is not None else None,
        "M_est": model.M_est.detach().cpu() if model.M_est is not None else None,
        "Z_est": model.Z_est.detach().cpu() if model.Z_est is not None else None,
        "scale_scores_est": (
            model.scale_scores_est.detach().cpu() if model.scale_scores_est is not None else None
        ),
        "S_all_est": model.S_all_est.detach().cpu() if model.S_all_est is not None else None,
        "R_all_est": model.R_all_est.detach().cpu() if model.R_all_est is not None else None,
        "raw_scale_scores_est": (
            model.raw_scale_scores_est.detach().cpu()
            if getattr(model, "raw_scale_scores_est", None) is not None
            else None
        ),
        "S_cycle_est": (
            model.S_cycle_est.detach().cpu()
            if getattr(model, "S_cycle_est", None) is not None
            else None
        ),
        "R_cycle_est": (
            model.R_cycle_est.detach().cpu()
            if getattr(model, "R_cycle_est", None) is not None
            else None
        ),
        "head_debug": getattr(model, "_last_head_debug", {}),
    }
    atomic_torch_save(result_path, result_payload)
    atomic_save_json(metrics_path, payload)
    print(
        f"[RESULT] key={key} head_dtype={cfg.head_dtype} "
        f"rounds=auto->{ablation['resolved_smnc_rounds']} "
        f"hops<={ablation['covered_path_hops']} "
        f"lambda1={cfg.lambda1:g} threshold={cfg.w_threshold:g} "
        f"dSHD={metrics_raw['shd_directed_edgewise']:.0f} "
        f"runtime={runtime_fit_sec:.3f}s peak={peak_cuda_memory_bytes / 2**20:.1f}MiB"
    )
    return payload


def mean_std(rows: Sequence[Mapping[str, Any]], section: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    keys = sorted(set.intersection(*(set(row[section]) for row in rows)))
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for key in keys:
        values = np.asarray([float(row[section][key]) for row in rows], dtype=np.float64)
        mean[key] = float(np.mean(values))
        std[key] = float(np.std(values))
    return mean, std


def rebuild_outputs(out_root: Path, reference_tasks: Sequence[Mapping[str, Any]]) -> None:
    expected_by_group: Dict[Tuple[int, int, int], set[int]] = defaultdict(set)
    reference_by_key: Dict[Tuple[int, int, int, int], Mapping[str, Any]] = {}
    for task in reference_tasks:
        d, s0, er, m = (int(v) for v in task["key"])
        expected_by_group[(d, s0, er)].add(m)
        reference_by_key[(d, s0, er, m)] = task

    leaderboard_rows: List[Dict[str, Any]] = []
    for group_dir in sorted((out_root / MODE_NAME).glob("d*_s0*_er*_result")):
        match = GROUP_RE.fullmatch(group_dir.name)
        if match is None:
            continue
        group_key = tuple(int(match.group(name)) for name in ("d", "s0", "er"))
        rows: List[Dict[str, Any]] = []
        seen_m: set[int] = set()
        for metrics_path in sorted(group_dir.glob("m=*/metrics.json")):
            payload = load_json(metrics_path)
            if str(payload.get("ablation", {}).get("mode")) != MODE_NAME:
                raise RuntimeError(f"Foreign result in float64-head output: {metrics_path}")
            payload_key = tuple(int(payload[name]) for name in ("d", "s0", "er", "m"))
            m_match = M_RE.fullmatch(metrics_path.parent.name)
            if payload_key[:3] != group_key or m_match is None or int(m_match.group("m")) != payload_key[3]:
                raise RuntimeError(
                    f"Output path/JSON identity mismatch at {metrics_path}: "
                    f"group={group_key}, payload={payload_key}"
                )
            if payload_key[3] in seen_m:
                raise RuntimeError(f"Duplicate m={payload_key[3]} in output group {group_dir}")
            seen_m.add(payload_key[3])
            reference_task = reference_by_key.get(payload_key)
            if reference_task is None:
                raise RuntimeError(f"Output has no matching reference task {payload_key}: {metrics_path}")
            _, cfg_test = build_cfg(reference_task)
            valid, reason = skip_payload_is_valid(payload, reference_task, cfg_test)
            if not valid:
                raise RuntimeError(f"Incompatible output at {metrics_path}: {reason}")
            rows.append(payload)
            leaderboard_rows.append(
                {
                    "d": int(payload["d"]),
                    "s0": int(payload["s0"]),
                    "er": int(payload["er"]),
                    "m": int(payload["m"]),
                    "raw_pair_shd": float(payload["raw"]["shd_structural"]),
                    "raw_dir_shd": float(payload["raw"]["shd_directed_edgewise"]),
                    "topk_pair_shd": float(payload["topk"]["shd_structural"]),
                    "runtime_fit_sec": float(payload["runtime_fit_sec"]),
                    "metrics_path": str(metrics_path.resolve()),
                }
            )
        if not rows:
            continue
        rows.sort(key=lambda row: int(row["m"]))
        found_m = {int(row["m"]) for row in rows}
        expected_m = expected_by_group.get(group_key, set(range(1, 6)))
        raw_mean, raw_std = mean_std(rows, "raw")
        topk_mean, topk_std = mean_std(rows, "topk")
        runtimes = np.asarray([float(row["runtime_fit_sec"]) for row in rows], dtype=np.float64)
        backends = {str(row["smnc_backend"]) for row in rows}
        cycle_heads = {str(row["cycle_head"]) for row in rows}
        if len(backends) != 1 or len(cycle_heads) != 1:
            raise RuntimeError(
                f"Mixed backend/head in {group_dir}: backends={backends}, heads={cycle_heads}"
            )
        cfg_hashes = {sha256_json(row["cfg_used"]) for row in rows}
        summary = {
            "d": group_key[0],
            "s0": group_key[1],
            "er": group_key[2],
            "mode": MODE_NAME,
            "order_value": None,
            "order_mode": "none",
            "smnc_backend": next(iter(backends)),
            "cycle_head": next(iter(cycle_heads)),
            "ablation": ablation_metadata(group_key[0]),
            "num_m_expected": len(expected_m),
            "num_m_found": len(found_m),
            "missing_m": sorted(expected_m - found_m),
            "cfg_used": rows[0]["cfg_used"] if len(cfg_hashes) == 1 else None,
            "cfg_used_by_m": {str(row["m"]): row["cfg_used"] for row in rows},
            "reference_cfg_sha256_by_m": {
                str(row["m"]): row["reference"]["cfg_sha256"] for row in rows
            },
            "runtime_fit_sec_mean": float(runtimes.mean()),
            "runtime_fit_sec_std": float(runtimes.std()),
            "runtime_fit_sec_sum": float(runtimes.sum()),
            "runtime_fit_sec_by_m": {
                str(row["m"]): float(row["runtime_fit_sec"]) for row in rows
            },
            "raw_mean": raw_mean,
            "raw_std": raw_std,
            "topk_mean": topk_mean,
            "topk_std": topk_std,
        }
        atomic_save_json(group_dir / "summary.json", summary)

    leaderboard_rows.sort(key=lambda row: (row["d"], row["s0"], row["er"], row["m"]))
    leaderboard_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in leaderboard_rows:
        group_key = f"d{row['d']}_s0{row['s0']:04d}_er{row['er']}_m{row['m']}"
        leaderboard_groups[group_key].append(row)
    group_order = sorted(leaderboard_groups)
    atomic_save_json(
        out_root / "leaderboard.json",
        {
            "mode": MODE_NAME,
            "num_tasks": len(leaderboard_rows),
            "rows": leaderboard_rows,
            "group_order": group_order,
            "groups": {key: leaderboard_groups[key] for key in group_order},
        },
    )


def print_preflight(
    reference_root: Path,
    all_tasks: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
) -> None:
    round_counts = Counter()
    hyper_counts = Counter()
    intervention_counts = Counter()
    groups = set()
    for task in selected:
        d, s0, er, _ = (int(v) for v in task["key"])
        groups.add((d, s0, er))
        _, cfg_test = build_cfg(task)
        meta = ablation_metadata(d)
        round_counts[(d, meta["resolved_smnc_rounds"], meta["covered_path_hops"])] += 1
        cfg = task["cfg_reference"]
        hyper_counts[(float(cfg["lambda1"]), float(cfg["w_threshold"]), int(cfg["warm_iter"]))] += 1
        intervention_counts[
            (
                str(cfg["head_dtype"]),
                str(cfg_test["head_dtype"]),
                int(cfg_test["smnc_rounds"]),
                str(cfg_test["smnc_matmul_backend"]),
            )
        ] += 1
    print(f"[PREFLIGHT] reference={reference_root.resolve()}")
    print(f"[PREFLIGHT] discovered={len(all_tasks)} selected={len(selected)} groups={len(groups)}")
    print(
        f"[PREFLIGHT] intervention head_dtype: "
        f"{REFERENCE_HEAD_DTYPE} -> {TEST_HEAD_DTYPE}; all other cfg fields frozen"
    )
    print("[PREFLIGHT] intervention counts (reference, test, cfg_rounds, backend -> tasks):")
    for key, count in sorted(intervention_counts.items()):
        print(f"  {key} -> {count}")
    print("[PREFLIGHT] full-round plan (d, resolved_rounds, covered_hops -> tasks):")
    for key, count in sorted(round_counts.items()):
        print(f"  {key} -> {count}")
    print("[PREFLIGHT] frozen hyperparameter counts (lambda1, threshold, warm_iter -> tasks):")
    for key, count in sorted(hyper_counts.items()):
        print(f"  {key} -> {count}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--only-d", type=str, default=None, help="Comma-separated d values")
    parser.add_argument("--only-s0", type=str, default=None, help="Comma-separated s0 values")
    parser.add_argument("--only-er", type=str, default=None, help="Comma-separated ER values")
    parser.add_argument("--only-m", type=str, default=None, help="Comma-separated m values")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N selected tasks")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--allow-incomplete-reference",
        action="store_true",
        help="Allow a reference root other than the expected 305 tasks / 61 groups",
    )
    return parser


def warm_up_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        return
    for dtype in (torch.float32, torch.float64):
        matrix = torch.eye(32, device=device, dtype=dtype)
        _ = matrix @ matrix
        _ = torch.linalg.slogdet(matrix)
    torch.cuda.synchronize(device)


def reference_manifest_sha256(tasks: Sequence[Mapping[str, Any]]) -> str:
    rows = [
        {
            "key": list(task["key"]),
            "metrics_path": str(task["metrics_path"]),
            "metrics_sha256": str(task["metrics_sha256"]),
            "cfg_sha256": str(task["cfg_reference_sha256"]),
            "dataset_path": str(task["dataset_path"]),
            "dataset_size_bytes": int(task["dataset_size_bytes"]),
            "dataset_mtime_ns": int(task["dataset_mtime_ns"]),
        }
        for task in tasks
    ]
    return sha256_json(rows)


def write_or_validate_manifest(
    out_root: Path,
    *,
    reference_root: Path,
    all_tasks: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> None:
    runner_path = Path(__file__).resolve()
    model_path = (SRC_DIR / "differentiable_order_wg_newv2_debug.py").resolve()
    device_identity: Dict[str, Any] = {"type": str(device.type)}
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else int(device.index)
        properties = torch.cuda.get_device_properties(index)
        device_identity.update(
            {
                "index": int(index),
                "name": str(properties.name),
                "capability": [int(properties.major), int(properties.minor)],
                "total_memory_bytes": int(properties.total_memory),
            }
        )
    immutable = {
        "mode": MODE_NAME,
        "intervention": {
            "field": "head_dtype",
            "reference_value": REFERENCE_HEAD_DTYPE,
            "test_value": TEST_HEAD_DTYPE,
            "changed_cfg_fields": sorted(EXPECTED_CHANGED_CFG_FIELDS),
        },
        "rounds": "cfg smnc_rounds=0 => full auto ceil(log2(d))",
        "reference_root": str(reference_root),
        "reference_tasks": len(all_tasks),
        "reference_manifest_sha256": reference_manifest_sha256(all_tasks),
        "runner_path": str(runner_path),
        "runner_sha256": sha256_file(runner_path),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "device": device_identity,
        "cuda_warmup": bool(device.type == "cuda"),
    }
    manifest_path = out_root / "experiment_manifest.json"
    invocations: List[Dict[str, Any]] = []
    if manifest_path.exists():
        existing = load_json(manifest_path)
        old_immutable = existing.get("immutable")
        if old_immutable != immutable:
            differing = sorted(
                key
                for key in set(immutable) | set(old_immutable or {})
                if (old_immutable or {}).get(key) != immutable.get(key)
            )
            raise RuntimeError(
                f"Refusing to mix a different experiment in {out_root}; manifest differs in {differing}"
            )
        old_invocations = existing.get("invocations", [])
        if isinstance(old_invocations, list):
            invocations = list(old_invocations)
    invocations.append(
        {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "selected_tasks": [list(task["key"]) for task in selected],
        }
    )
    atomic_save_json(manifest_path, {"immutable": immutable, "invocations": invocations})


def main() -> None:
    args = build_parser().parse_args()
    reference_root = args.reference_root.resolve()
    all_tasks = discover_reference_tasks(reference_root)
    all_groups = {tuple(task["key"][:3]) for task in all_tasks}
    if not args.allow_incomplete_reference and (len(all_tasks) != 305 or len(all_groups) != 61):
        raise RuntimeError(
            f"Expected complete 305-task/61-group reference; found {len(all_tasks)} tasks/"
            f"{len(all_groups)} groups. Pass --allow-incomplete-reference only intentionally."
        )
    selected = select_tasks(all_tasks, args)
    print_preflight(reference_root, all_tasks, selected)
    if args.preflight_only:
        print("[DONE] preflight only; no output was written")
        return

    device = torch.device(str(args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    write_or_validate_manifest(
        out_root,
        reference_root=reference_root,
        all_tasks=all_tasks,
        selected=selected,
        device=device,
    )
    warm_up_cuda(device)

    for index, task in enumerate(selected, start=1):
        print(f"\n[TASK {index}/{len(selected)}] key={task['key']} source={task['metrics_path']}")
        run_task(
            task,
            out_root=out_root,
            device=device,
            skip_existing=bool(args.skip_existing),
        )
        rebuild_outputs(out_root, all_tasks)
    print(f"[DONE] completed selected tasks={len(selected)} out={out_root}")


if __name__ == "__main__":
    main()
