#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot gaussian_linear comparisons from multiple method roots.

Benchmark variant policy
------------------------
This script compares two unified display variants:

1) main
   - GOLEM    -> processed
   - others   -> raw

2) topk
   - all methods -> topk

So the "main" comparison panel is method-aware:
GOLEM contributes its processed results, while other methods contribute raw results.

Typical usage
-------------
Use built-in defaults:
    python plots_gaussian_linear_benchmark_v2.py

Specify your own method roots explicitly:
    python plots_gaussian_linear_benchmark_v2.py \
        --ours-root 'old closure=/scratch/.../no_order' \
        --ours-root 'smnc with cycle=/scratch/.../with_cycle' \
        --ours-root 'smnc without cycle=/scratch/.../without_cycle' \
        --benchmark DAGMA:dagma=/scratch/.../noorder \
        --benchmark GOLEM:auto=/scratch/.../golem_results/ev \
        --benchmark COSMO:auto=/scratch/.../cosmo_results \
        --benchmark SDCD:auto=/scratch/.../sdcd_results

Later, when order is available:
    python plots_gaussian_linear_benchmark_v2.py \
        --ours-root 'old closure=/scratch/.../no_order' \
        --ours-root 'Ours-order=/scratch/.../order'
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


# =========================
# Defaults
# =========================
DEFAULT_OURS_ROOTS = [
    # (
    #     "Legacy WG +\nunnorm. closure",
    #     Path(
    #         "/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_output/mu_init=10_mu_cycle=1/no_order"
    #     ),
    # ),
    (
        "bounded WG +\nSMNC-cycle",
        Path(
            "/scratch/sfeng51/SMNC_proj/results/smnc_rep_0807_per_m_lambda/policy_cov_03_03__mode=none__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=0__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final"
        ),
    ),
    # (
    #     "smnc without cycle",
    #     Path(
    #         "/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_newv2_linear_output/no_cycle/policy_no_cycle__mode=none__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=0__hidden=na__wb=5__z=-5__covth=4.5e+08"
    #     ),
    # ),
]

DEFAULT_BENCHMARKS = [
    (
        "DAGMA",
        "auto",
        Path("/scratch/sfeng51/SMNC_proj/benchmark/dagma/results/noorder"),
    ),
    (
        "GOLEM",
        "auto",
        Path("/scratch/sfeng51/SMNC_proj/benchmark/golem/golem_results/ev"),
    ),
    (
        "COSMO",
        "auto",
        Path("/scratch/sfeng51/SMNC_proj/benchmark/cosmo-method/cosmo-main/cosmo_results/linear"),
    ),
    (
        "SDCD",
        "auto",
        Path("/scratch/sfeng51/uncertainty_proj/benchmark/sdcd_method/sdcd-master/sdcd_results/linear"),
    ),
    (
        "CoLiDE",
        "generic",
        Path("/scratch/sfeng51/SMNC_proj/benchmark/colide/results/noorder"),
    ),
    (
        "NOTEARS (DAGrad-Adam)",
        "generic",
        Path(
            "/scratch/sfeng51/SMNC_proj/benchmark/dagrad/results/linear/dagrad_notears_adam__loss=l2__lambda1=0.1__thr=0.3__outer=5__steps=1000__lr=0.001__htol=1e-08__device=cuda__dtype=float64"
        ),
    ),
]

DEFAULT_OUT_ROOT = None
DEFAULT_METRICS = "shd_structural,shd_directed_edgewise"
DEFAULT_LATEX_METRICS = "shd_structural,shd_directed_edgewise,f1,f1_dir"
DEFAULT_FIG_FORMATS = "pdf"
DEFAULT_LAYOUT = "auto"
DEFAULT_TASK_MODE = "benchmark"
DEFAULT_BENCHMARK_MAX_D = 100
DEFAULT_SELFMETHOD_MIN_D = 10
DEFAULT_SELFMETHOD_MAX_D = 200
SELF_METHOD_LABELS = [
    "Ours-Unnormalized closure head",
    "Ours-SMNC",
]

LEGEND_RENAME_MAP = {
    "Ours-noorder": "Ours-Legacy WG +\nunnorm. closure",
    "old closure": "Ours-Legacy WG +\nunnorm. closure",
    "legacy": "Ours-Legacy WG +\nunnorm. closure",
    "Legacy": "Ours-Legacy WG +\nunnorm. closure",
    "Unnormalized closure head": "Ours-Legacy WG +\nunnorm. closure",
    "smnc with cycle": "Ours-SMNC",
    "smnc": "Ours-SMNC",
    "SMNC": "Ours-SMNC",
}
LEGEND_RENAME_MAP_CASEFOLD = {str(k).casefold(): v for k, v in LEGEND_RENAME_MAP.items()}

METHOD_ABBREVIATION_MAP = {
    "Ours-Legacy WG +\nunnorm. closure": "U",
    "Unnormalized closure head": "U",
    "old closure": "U",
    "bounded WG +\nSMNC-cycle": "S",
    "Ours-SMNC": "S",
    "smnc": "S",
    "DAGMA": "DA",
    "GOLEM": "G",
    "COSMO": "C",
    "SDCD": "SD",
    "CoLiDE": "CL",
    "NOTEARS (DAGrad-Adam)": "NT",
}

# Stable, colorblind-friendly colors keep each method visually identical in
# every panel, even if a filtered plot is missing one of the methods.
METHOD_COLOR_MAP = {
    "bounded WG +\nSMNC-cycle": "#D55E00",
    "Ours-SMNC": "#D55E00",
    "DAGMA": "#0072B2",
    "GOLEM": "#009E73",
    "COSMO": "#CC79A7",
    "SDCD": "#E69F00",
    "CoLiDE": "#56B4E9",
    "NOTEARS (DAGrad-Adam)": "#4D4D4D",
}

ANNOTATION_TOP_K = 3
ANNOTATION_VALUE_FMT = "{:.1f}"
ANNOTATION_FONT_SIZE = 6
ANNOTATION_STEP_FRAC = 0.022


def normalize_method_label(label: str) -> str:
    text = str(label).strip()
    return LEGEND_RENAME_MAP.get(text, LEGEND_RENAME_MAP_CASEFOLD.get(text.casefold(), text))


def abbreviate_method_label(label: str) -> str:
    text = normalize_method_label(label)
    if text in METHOD_ABBREVIATION_MAP:
        return METHOD_ABBREVIATION_MAP[text]
    compact = re.sub(r"[^A-Za-z0-9]+", "", str(text))
    return compact[:2].upper() if compact else "M"

# NOTE:
# We now keep "processed" distinct. We do NOT collapse it into "raw".
VARIANT_CANONICAL_MAP = {
    "raw": "raw",
    "topk": "topk",
    "threshold": "raw",
    "processed": "processed",
    "postprocessed": "processed",
}

COMPARE_VARIANT_ORDER = ["main", "topk"]
COMPARE_VARIANT_LABEL = {
    "main": "MAIN (GOLEM=processed; others=raw)",
    "topk": "TOPK",
}

METRIC_LABEL = {
    "shd_structural": "SHD (structural)",
    "shd_directed_edgewise": "dSHD (directed edge-wise)",
    "f1": "F1",
    "f1_dir": "Directed F1",
    "pred_size_dir": "Predicted directed edges",
    "pred_size_und": "Predicted undirected edges",
    "tp": "TP",
    "fp": "FP",
    "fn": "FN",
    "reversed": "Reversed edges",
}

METRIC_LATEX_LABEL = {
    "shd_structural": "SHD",
    "shd_directed_edgewise": "dSHD",
    "f1": "F1",
    "f1_dir": "F1-dir",
    "pred_size_dir": "Pred-dir",
    "pred_size_und": "Pred-und",
    "tp": "TP",
    "fp": "FP",
    "fn": "FN",
    "reversed": "Rev",
}

LOWER_IS_BETTER_METRICS = {
    "shd_structural",
    "shd_directed_edgewise",
    "pred_size_dir",
    "pred_size_und",
    "fp",
    "fn",
    "reversed",
}

HIGHER_IS_BETTER_METRICS = {
    "f1",
    "f1_dir",
    "tp",
}


def metric_lower_is_better(metric: str) -> bool:
    metric = str(metric).strip().lower()
    if metric in HIGHER_IS_BETTER_METRICS:
        return False
    return True


GROUP_PATTERNS = [
    re.compile(r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$"),
    re.compile(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)_result$"),
]

M_DIR_PATTERN = re.compile(r"^m=(?P<m>\d+)$")
M_ANY_PATTERN = re.compile(r"(?:^|[^A-Za-z0-9])m(?:=|_|-|)?(?P<m>\d+)(?:[^A-Za-z0-9]|$)")
DAGMA_PER_NPZ = re.compile(r"^result_m=(?P<m>\d+)_gaussian_linear_noorder\.npz$")
DAGMA_ALLM_NPZ = re.compile(r"^results_allm_(?P<num_m>\d+)m_gaussian_linear_noorder\.npz$")

MARKERS = ["o", "s", "^", "D", "x", "v", "P", "*", "<", ">", "h", "8"]
LINESTYLES = ["-", "--", "-.", ":"]


# =========================
# Small helpers
# =========================
def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


@dataclass
class MethodSpec:
    label: str
    path: Path
    layout: str = DEFAULT_LAYOUT
    kind: str = "benchmark"  # "ours" or "benchmark"


def parse_metrics_csv(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def parse_fig_formats(s: str) -> List[str]:
    allowed = {"pdf", "png", "svg", "eps"}
    formats = [x.strip().lower() for x in str(s).split(",") if x.strip()]
    if not formats:
        formats = ["pdf"]
    bad = [x for x in formats if x not in allowed]
    if bad:
        raise ValueError(f"Unsupported fig format(s): {bad}. Allowed: {sorted(allowed)}")
    return formats


def parse_int_csv(s: Optional[str]) -> List[int]:
    if s is None:
        return []
    out: List[int] = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    return out


def parse_label_csv(s: Optional[str]) -> List[str]:
    if s is None:
        return []
    return [normalize_method_label(x.strip()) for x in str(s).split(",") if x.strip()]


def base_method_label(label: str) -> str:
    text = normalize_method_label(label)
    if text.endswith("-A") or text.endswith("-G"):
        return text[:-2]
    return text


def default_out_root_for_task_mode(task_mode: str) -> Path:
    task_mode = str(task_mode).strip().lower()
    if task_mode == "selfmethod":
        return Path("plots_selfmethod_legacy_vs_smnc")
    if task_mode == "all":
        return Path("plots_all_methods_unfiltered")
    return Path("plots_benchmark_withsmnc")


def resolve_task_mode_method_filter(args: argparse.Namespace) -> List[str]:
    explicit = parse_label_csv(getattr(args, "only_methods", None))
    if explicit:
        return explicit
    task_mode = str(getattr(args, "task_mode", DEFAULT_TASK_MODE)).strip().lower()
    if task_mode == "selfmethod":
        return [normalize_method_label(x) for x in SELF_METHOD_LABELS]
    return []


def resolve_task_mode_keep_d(args: argparse.Namespace) -> List[int]:
    explicit = parse_int_csv(getattr(args, "keep_d", None))
    if explicit:
        return explicit
    return []


def resolve_task_mode_min_d(args: argparse.Namespace) -> Optional[int]:
    explicit = getattr(args, "min_d", None)
    if explicit is not None:
        return int(explicit)
    task_mode = str(getattr(args, "task_mode", DEFAULT_TASK_MODE)).strip().lower()
    if task_mode == "selfmethod":
        return int(DEFAULT_SELFMETHOD_MIN_D)
    return None


def resolve_task_mode_max_d(args: argparse.Namespace) -> Optional[int]:
    explicit = getattr(args, "max_d", None)
    if explicit is not None:
        return int(explicit)
    task_mode = str(getattr(args, "task_mode", DEFAULT_TASK_MODE)).strip().lower()
    if task_mode == "benchmark":
        return int(DEFAULT_BENCHMARK_MAX_D)
    if task_mode == "selfmethod":
        return int(DEFAULT_SELFMETHOD_MAX_D)
    return None


def filter_method_specs_for_task_mode(
    specs: Sequence[MethodSpec],
    declared_order: Sequence[str],
    task_mode: str,
    requested_methods: Sequence[str],
) -> Tuple[List[MethodSpec], List[str]]:
    task_mode = str(task_mode).strip().lower()
    requested_base = {base_method_label(x) for x in requested_methods if str(x).strip()}

    kept_specs: List[MethodSpec] = []
    for spec in specs:
        if task_mode == "selfmethod" and spec.kind != "ours":
            continue
        if requested_base and base_method_label(spec.label) not in requested_base:
            continue
        kept_specs.append(spec)

    allowed_base = {base_method_label(spec.label) for spec in kept_specs}
    kept_order: List[str] = []
    seen = set()
    for name in declared_order:
        if allowed_base and base_method_label(name) not in allowed_base:
            continue
        if name not in seen:
            kept_order.append(name)
            seen.add(name)

    if not kept_order:
        for spec in kept_specs:
            if spec.label not in seen:
                kept_order.append(spec.label)
                seen.add(spec.label)

    return kept_specs, kept_order


def apply_dataframe_filters(
    df: pd.DataFrame,
    requested_methods: Sequence[str],
    keep_d: Sequence[int],
    min_d: Optional[int],
    max_d: Optional[int],
    keep_er: Sequence[int],
) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()

    requested_base = {base_method_label(x) for x in requested_methods if str(x).strip()}
    if requested_base and "method" in out.columns:
        out = out[out["method"].astype(str).map(base_method_label).isin(requested_base)].copy()

    if keep_d and "d" in out.columns:
        keep_d_set = {int(x) for x in keep_d}
        out = out[pd.to_numeric(out["d"], errors="coerce").isin(sorted(keep_d_set))].copy()

    if min_d is not None and "d" in out.columns:
        out = out[pd.to_numeric(out["d"], errors="coerce") >= int(min_d)].copy()

    if max_d is not None and "d" in out.columns:
        out = out[pd.to_numeric(out["d"], errors="coerce") <= int(max_d)].copy()

    if keep_er and "er" in out.columns:
        keep_er_set = {int(x) for x in keep_er}
        out = out[pd.to_numeric(out["er"], errors="coerce").isin(sorted(keep_er_set))].copy()

    return out.reset_index(drop=True)


def parse_group_name(name: str) -> Optional[Tuple[int, int, int]]:
    for pat in GROUP_PATTERNS:
        m = pat.match(name)
        if m:
            return int(m["d"]), int(m["s0"]), int(m["er"])
    return None


def canonical_gid(d: int, s0: int, er: int) -> str:
    return f"d{int(d)}_s{int(s0):03d}_er{int(er)}"


def gid_sort_key(gid: str) -> Tuple[int, int, int]:
    m = re.match(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)$", gid)
    if not m:
        return (10**9, 10**9, 10**9)
    return int(m["d"]), int(m["s0"]), int(m["er"])


def latex_escape(s: Any) -> str:
    text = str(s)
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for k, v in rep.items():
        text = text.replace(k, v)
    return text


def _safe_scalar_float(v: Any) -> Optional[float]:
    if isinstance(v, (bool, np.bool_)):
        return float(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        vv = float(v)
        return vv if math.isfinite(vv) else None
    if isinstance(v, np.ndarray) and v.ndim == 0:
        vv = float(v.item())
        return vv if math.isfinite(vv) else None
    return None


def _is_numeric_array_like(v: Any) -> bool:
    try:
        arr = np.asarray(v)
    except Exception:
        return False
    if arr.dtype == object:
        return False
    return np.issubdtype(arr.dtype, np.number)


def _as_1d_float_array(v: Any) -> Optional[np.ndarray]:
    if not _is_numeric_array_like(v):
        return None
    arr = np.asarray(v, dtype=float).reshape(-1)
    if arr.size == 0:
        return None
    return arr


def canonicalize_variant_name(name: Any) -> Optional[str]:
    if name is None:
        return None
    key = str(name).strip().lower()
    if not key:
        return None
    return VARIANT_CANONICAL_MAP.get(key)


def _normalize_metric_block(block: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in block.items():
        vv = _safe_scalar_float(v)
        if vv is not None:
            out[k] = vv
    return out


def _extract_meta_scalar(mapping: Dict[str, Any], key: str) -> Optional[int]:
    if key not in mapping:
        return None
    vv = _safe_scalar_float(mapping[key])
    if vv is None:
        return None
    return int(vv)


def _file_priority(path: Path) -> Tuple[int, str]:
    name = path.name.lower()
    if name == "metrics.json":
        return (0, name)
    if name == "result.pt":
        return (1, name)
    if name.endswith(".json"):
        return (2, name)
    if name.endswith(".pt"):
        return (3, name)
    if name.endswith(".npz"):
        return (4, name)
    return (9, name)


def _resolve_root_for_scan(root: Path) -> Path:
    root = root.resolve()
    if not root.exists():
        return root

    if any(parse_group_name(p.name) is not None for p in root.iterdir() if p.is_dir()):
        return root

    for child_name in ["noorder", "no_order", "order"]:
        child = root / child_name
        if child.exists() and child.is_dir():
            if any(parse_group_name(p.name) is not None for p in child.iterdir() if p.is_dir()):
                return child
    return root


def find_group_dirs(root: Path) -> List[Path]:
    root = _resolve_root_for_scan(root)
    if not root.exists():
        return []
    group_dirs = [p for p in root.rglob("*_result") if p.is_dir() and parse_group_name(p.name) is not None]
    return sorted(set(group_dirs), key=lambda p: (gid_sort_key(canonical_gid(*parse_group_name(p.name))), str(p)))


def build_style_maps(method_order: Sequence[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    marker_map: Dict[str, str] = {}
    linestyle_map: Dict[str, str] = {}
    for idx, method in enumerate(method_order):
        marker_map[method] = MARKERS[idx % len(MARKERS)]
        linestyle_map[method] = LINESTYLES[(idx // len(MARKERS)) % len(LINESTYLES)]
    return marker_map, linestyle_map


def is_golem_method(method_label: str) -> bool:
    return "golem" in str(method_label).lower()


def display_variant_label(variant: str) -> str:
    return COMPARE_VARIANT_LABEL.get(str(variant), str(variant).upper())


# =========================
# Parsing CLI specs
# =========================
def parse_labeled_path_spec(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Spec must be LABEL=PATH, got: {spec}")
    label, path = spec.split("=", 1)
    label = normalize_method_label(label.strip())
    path = path.strip()
    if not label or not path:
        raise ValueError(f"Bad spec: {spec}")
    return label, Path(path)


def parse_benchmark_spec(spec: str) -> MethodSpec:
    if "=" not in spec:
        raise ValueError(f"Benchmark spec must be LABEL=PATH or LABEL:TYPE=PATH, got: {spec}")
    left, path = spec.split("=", 1)
    left = left.strip()
    path = path.strip()
    if not left or not path:
        raise ValueError(f"Bad benchmark spec: {spec}")
    if ":" in left:
        label, layout = left.split(":", 1)
        label = normalize_method_label(label.strip())
        layout = layout.strip().lower()
    else:
        label = normalize_method_label(left.strip())
        layout = DEFAULT_LAYOUT
    if layout not in {"auto", "dagma", "generic"}:
        raise ValueError(f"Unsupported benchmark layout '{layout}' in spec: {spec}")
    return MethodSpec(label=label, path=Path(path), layout=layout, kind="benchmark")


def collect_method_specs(args: argparse.Namespace) -> Tuple[List[MethodSpec], List[str]]:
    specs: List[MethodSpec] = []
    declared_order: List[str] = []

    ours_specs = list(args.ours_root or [])
    benchmark_specs = list(args.benchmark or [])

    def declared_names_for_ours(label: str) -> List[str]:
        label = normalize_method_label(label)
        if args.include_barrier_g:
            return [f"{label}-A", f"{label}-G"]
        return [label]

    if not ours_specs:
        for label, path in DEFAULT_OURS_ROOTS:
            label = normalize_method_label(label)
            specs.append(MethodSpec(label=label, path=path, layout="ours", kind="ours"))
            declared_order.extend(declared_names_for_ours(label))
    else:
        for spec in ours_specs:
            label, path = parse_labeled_path_spec(spec)
            specs.append(MethodSpec(label=label, path=path, layout="ours", kind="ours"))
            declared_order.extend(declared_names_for_ours(label))

    if not benchmark_specs and not bool(args.no_default_benchmarks):
        for label, layout, path in DEFAULT_BENCHMARKS:
            label = normalize_method_label(label)
            specs.append(MethodSpec(label=label, path=path, layout=layout, kind="benchmark"))
            declared_order.append(label)
    else:
        for spec in benchmark_specs:
            ms = parse_benchmark_spec(spec)
            specs.append(ms)
            declared_order.append(ms.label)

    dedup_order: List[str] = []
    seen = set()
    for x in declared_order:
        if x not in seen:
            dedup_order.append(x)
            seen.add(x)
    return specs, dedup_order


# =========================
# Payload extraction
# =========================
def _extract_variant_blocks_from_mapping(mapping: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, Dict[str, float]]]:
    meta: Dict[str, int] = {}
    for key in ["d", "s0", "er", "m"]:
        vv = _extract_meta_scalar(mapping, key)
        if vv is not None:
            meta[key] = vv

    blocks: Dict[str, Dict[str, float]] = {}

    # 1) nested raw/topk/processed-like dicts
    for src_key, block in mapping.items():
        variant = canonicalize_variant_name(src_key)
        if variant is None or not isinstance(block, dict):
            continue
        norm = _normalize_metric_block(block)
        if norm:
            blocks[variant] = {**blocks.get(variant, {}), **norm}

    # 2) nested metrics_raw / metrics_topk / metrics_processed dicts
    alias_map = {
        "metrics_raw": "raw",
        "metrics_topk": "topk",
        "metrics_threshold": "raw",
        "metrics_processed": "processed",
        "metrics_postprocessed": "processed",
    }
    for src_key, variant in alias_map.items():
        block = mapping.get(src_key)
        if isinstance(block, dict):
            norm = _normalize_metric_block(block)
            if norm:
                blocks[variant] = {**blocks.get(variant, {}), **norm}

    # 3) flat raw_xxx / topk_xxx / processed_xxx keys
    flat_variant_blocks: Dict[str, Dict[str, float]] = {}
    for k, v in mapping.items():
        m = re.match(r"^([A-Za-z][A-Za-z0-9]*)_(.+)$", str(k))
        if not m:
            continue
        variant = canonicalize_variant_name(m.group(1))
        if variant is None:
            continue
        vv = _safe_scalar_float(v)
        if vv is None:
            continue
        metric = m.group(2)
        flat_variant_blocks.setdefault(variant, {})[metric] = vv
    for variant, block in flat_variant_blocks.items():
        blocks[variant] = {**blocks.get(variant, {}), **block}

    # 4) plain scalar metric dict -> assume raw if no explicit variant block exists
    if not blocks:
        plain = {}
        for k, v in mapping.items():
            if k in {"d", "s0", "er", "m", "dataset_path", "group", "gid", "variant", "method"}:
                continue
            vv = _safe_scalar_float(v)
            if vv is not None:
                plain[str(k)] = vv
        if plain:
            blocks["raw"] = plain

    return meta, blocks


def _extract_array_blocks_from_npz(npz_obj: Any) -> Tuple[Dict[str, int], Dict[str, Dict[str, np.ndarray]]]:
    files = list(npz_obj.files)
    meta: Dict[str, int] = {}
    for key in ["d", "s0", "er", "m"]:
        if key in files:
            vv = _safe_scalar_float(npz_obj[key])
            if vv is not None:
                meta[key] = int(vv)

    variant_arrays: Dict[str, Dict[str, np.ndarray]] = {}

    for key in files:
        m = re.match(r"^([A-Za-z][A-Za-z0-9]*)_(.+)$", key)
        if not m:
            continue
        variant = canonicalize_variant_name(m.group(1))
        if variant is None:
            continue
        arr = _as_1d_float_array(npz_obj[key])
        if arr is None:
            continue
        metric = m.group(2)
        variant_arrays.setdefault(variant, {})[metric] = arr

    if not variant_arrays:
        plain: Dict[str, np.ndarray] = {}
        for key in files:
            if key in {"d", "s0", "er", "m", "num_m"}:
                continue
            arr = _as_1d_float_array(npz_obj[key])
            if arr is None:
                continue
            plain[key] = arr
        if plain:
            variant_arrays["raw"] = plain

    return meta, variant_arrays


def _load_json_payload(path: Path) -> Optional[Tuple[Dict[str, int], Dict[str, Dict[str, float]]]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as exc:
        eprint(f"[WARN] failed to read JSON: {path} ({exc})")
        return None
    if not isinstance(obj, dict):
        return None
    return _extract_variant_blocks_from_mapping(obj)


def _load_pt_payload(path: Path) -> Optional[Tuple[Dict[str, int], Dict[str, Dict[str, float]]]]:
    try:
        import torch
        obj = torch.load(path, map_location="cpu")
    except Exception as exc:
        eprint(f"[WARN] failed to read PT: {path} ({exc})")
        return None
    if not isinstance(obj, dict):
        return None
    return _extract_variant_blocks_from_mapping(obj)


def _load_npz_payload_scalar(path: Path) -> Optional[Tuple[Dict[str, int], Dict[str, Dict[str, float]]]]:
    try:
        z = np.load(path, allow_pickle=True)
    except Exception as exc:
        eprint(f"[WARN] failed to read NPZ: {path} ({exc})")
        return None

    mapping: Dict[str, Any] = {}
    for key in z.files:
        val = z[key]
        if isinstance(val, np.ndarray) and val.ndim == 0:
            mapping[key] = val.item()
        else:
            vv = _safe_scalar_float(val)
            if vv is not None:
                mapping[key] = vv

    if not mapping:
        return None
    return _extract_variant_blocks_from_mapping(mapping)


def _load_any_scalar_payload(path: Path) -> Optional[Tuple[Dict[str, int], Dict[str, Dict[str, float]]]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _load_json_payload(path)
    if suffix == ".pt":
        return _load_pt_payload(path)
    if suffix == ".npz":
        return _load_npz_payload_scalar(path)
    return None


# =========================
# Ours loader
# =========================
def load_ours_outputs(spec: MethodSpec, include_barrier_g: bool = False) -> pd.DataFrame:
    """
    Support two "ours" directory layouts:

    1) legacy barrier layout
       group_dir/m=*/barrier_A/{metrics.json,result.pt,...}
       group_dir/m=*/barrier_G/{metrics.json,result.pt,...}

    2) direct-per-m layout (used by newer SMNC runs)
       group_dir/m=*/{metrics.json,result.pt,*.json,*.pt,*.npz}

    The new SMNC roots encode barrier=A in the experiment root name, so they may
    not contain an extra barrier_A subdirectory under each m=. In that case, the
    old loader skipped the method entirely, which is why the SMNC curves were
    missing from the legend and plots.
    """
    root = _resolve_root_for_scan(spec.path)
    if not root.exists():
        eprint(f"[WARN] missing ours root, skip: {root}")
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for group_dir in find_group_dirs(root):
        parsed = parse_group_name(group_dir.name)
        if parsed is None:
            continue
        d_dir, s0_dir, er_dir = parsed
        m_dirs = sorted(
            [p for p in group_dir.iterdir() if p.is_dir() and M_DIR_PATTERN.match(p.name)],
            key=lambda p: int(M_DIR_PATTERN.match(p.name)["m"]),
        )
        for m_dir in m_dirs:
            m_from_dir = int(M_DIR_PATTERN.match(m_dir.name)["m"])

            load_targets: List[Tuple[str, Path]] = []
            if include_barrier_g:
                for barrier_name, method_name in {
                    "barrier_A": f"{spec.label}-A",
                    "barrier_G": f"{spec.label}-G",
                }.items():
                    bdir = m_dir / barrier_name
                    if bdir.exists() and bdir.is_dir():
                        load_targets.append((method_name, bdir))
            else:
                bdir = m_dir / "barrier_A"
                if bdir.exists() and bdir.is_dir():
                    load_targets.append((spec.label, bdir))

            # Fallback for newer runs that write metrics directly under m=*
            # (or somewhere underneath m=*) without an extra barrier_A folder.
            if not load_targets:
                load_targets.append((spec.label if not include_barrier_g else f"{spec.label}-A", m_dir))

            for method_name, source_dir in load_targets:
                best_file = _choose_best_file_in_mdir(source_dir)
                if best_file is None:
                    continue
                payload = _load_any_scalar_payload(best_file)
                if payload is None:
                    continue
                meta, blocks = payload
                d = int(meta.get("d", d_dir))
                s0 = int(meta.get("s0", s0_dir))
                er = int(meta.get("er", er_dir))
                m = int(meta.get("m", m_from_dir))
                base = {
                    "method": method_name,
                    "group": group_dir.name,
                    "gid": canonical_gid(d, s0, er),
                    "d": d,
                    "s0": s0,
                    "er": er,
                    "m": m,
                    "group_dir": str(group_dir),
                    "m_dir": str(m_dir),
                    "source_path": str(best_file),
                    "layout": "ours",
                }
                for variant, block in blocks.items():
                    row = dict(base)
                    row["variant"] = variant
                    row.update(block)
                    rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    for col in ["d", "s0", "er", "m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(int)
    return df.sort_values(["d", "s0", "er", "m", "method", "variant"]).reset_index(drop=True)


# =========================
# DAGMA loader
# =========================
def _load_dagma_from_allm_npz(group_dir: Path, allm_npz: Path, method_label: str, d_dir: int, s0_dir: int, er_dir: int) -> pd.DataFrame:
    z = np.load(allm_npz, allow_pickle=True)
    meta, arrays_by_variant = _extract_array_blocks_from_npz(z)

    d = int(meta.get("d", d_dir))
    s0 = int(meta.get("s0", s0_dir))
    er = int(meta.get("er", er_dir))
    gid = canonical_gid(d, s0, er)

    max_len = 0
    for metric_map in arrays_by_variant.values():
        for arr in metric_map.values():
            max_len = max(max_len, int(arr.shape[0]))
    if max_len == 0:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for m_idx in range(max_len):
        base = {
            "method": method_label,
            "group": group_dir.name,
            "gid": gid,
            "d": d,
            "s0": s0,
            "er": er,
            "m": m_idx + 1,
            "group_dir": str(group_dir),
            "m_dir": None,
            "source_path": str(allm_npz),
            "layout": "dagma",
        }
        for variant, metric_map in arrays_by_variant.items():
            row = dict(base)
            row["variant"] = variant
            found = False
            for metric, arr in metric_map.items():
                if m_idx < len(arr):
                    val = _safe_scalar_float(arr[m_idx])
                    if val is not None:
                        row[metric] = val
                        found = True
            if found:
                rows.append(row)
    return pd.DataFrame(rows)


def _load_dagma_from_per_npz(group_dir: Path, method_label: str, d_dir: int, s0_dir: int, er_dir: int) -> pd.DataFrame:
    per_npzs = sorted(
        [p for p in group_dir.glob("result_m=*gaussian_linear_noorder.npz") if p.is_file()],
        key=lambda p: int(DAGMA_PER_NPZ.match(p.name)["m"]) if DAGMA_PER_NPZ.match(p.name) else 10**9,
    )

    rows: List[Dict[str, Any]] = []
    for npz_path in per_npzs:
        mm = DAGMA_PER_NPZ.match(npz_path.name)
        if mm is None:
            continue
        m_from_name = int(mm["m"])
        payload = _load_npz_payload_scalar(npz_path)
        if payload is None:
            continue
        meta, blocks = payload
        d = int(meta.get("d", d_dir))
        s0 = int(meta.get("s0", s0_dir))
        er = int(meta.get("er", er_dir))
        m = int(meta.get("m", m_from_name))
        base = {
            "method": method_label,
            "group": group_dir.name,
            "gid": canonical_gid(d, s0, er),
            "d": d,
            "s0": s0,
            "er": er,
            "m": m,
            "group_dir": str(group_dir),
            "m_dir": None,
            "source_path": str(npz_path),
            "layout": "dagma",
        }
        for variant, block in blocks.items():
            row = dict(base)
            row["variant"] = variant
            row.update(block)
            rows.append(row)
    return pd.DataFrame(rows)


def load_dagma_outputs(spec: MethodSpec) -> pd.DataFrame:
    root = _resolve_root_for_scan(spec.path)
    if not root.exists():
        eprint(f"[WARN] missing DAGMA root, skip: {root}")
        return pd.DataFrame()

    dfs: List[pd.DataFrame] = []
    for group_dir in find_group_dirs(root):
        parsed = parse_group_name(group_dir.name)
        if parsed is None:
            continue
        d_dir, s0_dir, er_dir = parsed

        allm_files = sorted(
            [p for p in group_dir.glob("results_allm_*m_gaussian_linear_noorder.npz") if p.is_file()],
            key=lambda p: int(DAGMA_ALLM_NPZ.match(p.name)["num_m"]) if DAGMA_ALLM_NPZ.match(p.name) else -1,
            reverse=True,
        )
        df_group = pd.DataFrame()
        if allm_files:
            df_group = _load_dagma_from_allm_npz(group_dir, allm_files[0], spec.label, d_dir, s0_dir, er_dir)
        if df_group.empty:
            df_group = _load_dagma_from_per_npz(group_dir, spec.label, d_dir, s0_dir, er_dir)
        if not df_group.empty:
            dfs.append(df_group)

    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    for col in ["d", "s0", "er", "m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(int)
    return df.sort_values(["d", "s0", "er", "m", "method", "variant"]).reset_index(drop=True)


# =========================
# Generic benchmark loader
# =========================
def _choose_allm_npz(group_dir: Path) -> Optional[Path]:
    candidates = []
    for p in group_dir.glob("*.npz"):
        name = p.name.lower()
        score = 99
        if "allm" in name:
            score = 0
        elif "summary" in name:
            score = 50
        if score < 99:
            candidates.append((score, name, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]


def _load_generic_from_allm_npz(group_dir: Path, npz_path: Path, method_label: str, d_dir: int, s0_dir: int, er_dir: int) -> pd.DataFrame:
    try:
        z = np.load(npz_path, allow_pickle=True)
    except Exception as exc:
        eprint(f"[WARN] failed to read generic allm npz: {npz_path} ({exc})")
        return pd.DataFrame()

    meta, arrays_by_variant = _extract_array_blocks_from_npz(z)
    if not arrays_by_variant:
        return pd.DataFrame()

    d = int(meta.get("d", d_dir))
    s0 = int(meta.get("s0", s0_dir))
    er = int(meta.get("er", er_dir))
    gid = canonical_gid(d, s0, er)

    max_len = 0
    for metric_map in arrays_by_variant.values():
        for arr in metric_map.values():
            max_len = max(max_len, int(arr.shape[0]))
    if max_len == 0:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for m_idx in range(max_len):
        base = {
            "method": method_label,
            "group": group_dir.name,
            "gid": gid,
            "d": d,
            "s0": s0,
            "er": er,
            "m": m_idx + 1,
            "group_dir": str(group_dir),
            "m_dir": None,
            "source_path": str(npz_path),
            "layout": "generic-allm-npz",
        }
        for variant, metric_map in arrays_by_variant.items():
            row = dict(base)
            row["variant"] = variant
            found = False
            for metric, arr in metric_map.items():
                if m_idx < len(arr):
                    val = _safe_scalar_float(arr[m_idx])
                    if val is not None:
                        row[metric] = val
                        found = True
            if found:
                rows.append(row)
    return pd.DataFrame(rows)


def _choose_best_file_in_mdir(m_dir: Path) -> Optional[Path]:
    candidates = [p for p in m_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".pt", ".npz"}]
    if not candidates:
        return None
    bad_keywords = {"summary", "aggregate", "allm", "mean", "std"}
    filtered = [p for p in candidates if not any(k in p.name.lower() for k in bad_keywords)]
    use = filtered if filtered else candidates
    return sorted(use, key=_file_priority)[0]


def _extract_m_from_path(path: Path) -> Optional[int]:
    for part in [path.name] + [p.name for p in path.parents]:
        mm = M_DIR_PATTERN.match(part)
        if mm is not None:
            return int(mm["m"])
        mm2 = M_ANY_PATTERN.search(part)
        if mm2 is not None:
            return int(mm2["m"])
    return None


def _load_generic_from_per_mdirs(group_dir: Path, method_label: str, d_dir: int, s0_dir: int, er_dir: int) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    m_dirs = sorted(
        [p for p in group_dir.iterdir() if p.is_dir() and M_DIR_PATTERN.match(p.name)],
        key=lambda p: int(M_DIR_PATTERN.match(p.name)["m"]),
    )
    for m_dir in m_dirs:
        m_from_dir = int(M_DIR_PATTERN.match(m_dir.name)["m"])
        best_file = _choose_best_file_in_mdir(m_dir)
        if best_file is None:
            continue
        payload = _load_any_scalar_payload(best_file)
        if payload is None:
            continue
        meta, blocks = payload
        d = int(meta.get("d", d_dir))
        s0 = int(meta.get("s0", s0_dir))
        er = int(meta.get("er", er_dir))
        m = int(meta.get("m", m_from_dir))
        base = {
            "method": method_label,
            "group": group_dir.name,
            "gid": canonical_gid(d, s0, er),
            "d": d,
            "s0": s0,
            "er": er,
            "m": m,
            "group_dir": str(group_dir),
            "m_dir": str(m_dir),
            "source_path": str(best_file),
            "layout": f"generic-per-m:{best_file.suffix.lower()}",
        }
        for variant, block in blocks.items():
            row = dict(base)
            row["variant"] = variant
            row.update(block)
            rows.append(row)
    return pd.DataFrame(rows)


def _load_generic_from_group_files(group_dir: Path, method_label: str, d_dir: int, s0_dir: int, er_dir: int) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    candidates = []
    for p in group_dir.glob("*"):
        if not p.is_file() or p.suffix.lower() not in {".json", ".pt", ".npz"}:
            continue
        if "allm" in p.name.lower() or "summary" in p.name.lower():
            continue
        m_guess = _extract_m_from_path(p)
        if m_guess is None:
            continue
        candidates.append((m_guess, _file_priority(p), p))

    if not candidates:
        return pd.DataFrame()

    per_m_best: Dict[int, Path] = {}
    for m_guess, _prio, path in sorted(candidates, key=lambda x: (x[0], x[1])):
        per_m_best.setdefault(m_guess, path)

    for m_guess, path in sorted(per_m_best.items()):
        payload = _load_any_scalar_payload(path)
        if payload is None:
            continue
        meta, blocks = payload
        d = int(meta.get("d", d_dir))
        s0 = int(meta.get("s0", s0_dir))
        er = int(meta.get("er", er_dir))
        m = int(meta.get("m", m_guess))
        base = {
            "method": method_label,
            "group": group_dir.name,
            "gid": canonical_gid(d, s0, er),
            "d": d,
            "s0": s0,
            "er": er,
            "m": m,
            "group_dir": str(group_dir),
            "m_dir": None,
            "source_path": str(path),
            "layout": f"generic-group-files:{path.suffix.lower()}",
        }
        for variant, block in blocks.items():
            row = dict(base)
            row["variant"] = variant
            row.update(block)
            rows.append(row)
    return pd.DataFrame(rows)


def load_generic_outputs(spec: MethodSpec) -> pd.DataFrame:
    root = _resolve_root_for_scan(spec.path)
    if not root.exists():
        eprint(f"[WARN] missing benchmark root, skip: {root}")
        return pd.DataFrame()

    dfs: List[pd.DataFrame] = []
    for group_dir in find_group_dirs(root):
        parsed = parse_group_name(group_dir.name)
        if parsed is None:
            continue
        d_dir, s0_dir, er_dir = parsed

        df_group = pd.DataFrame()
        allm_npz = _choose_allm_npz(group_dir)
        if allm_npz is not None:
            df_group = _load_generic_from_allm_npz(group_dir, allm_npz, spec.label, d_dir, s0_dir, er_dir)
        if df_group.empty:
            df_group = _load_generic_from_per_mdirs(group_dir, spec.label, d_dir, s0_dir, er_dir)
        if df_group.empty:
            df_group = _load_generic_from_group_files(group_dir, spec.label, d_dir, s0_dir, er_dir)
        if not df_group.empty:
            dfs.append(df_group)

    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    for col in ["d", "s0", "er", "m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(int)
    return df.sort_values(["d", "s0", "er", "m", "method", "variant"]).reset_index(drop=True)


def load_method_outputs(spec: MethodSpec, include_barrier_g: bool = False) -> pd.DataFrame:
    if spec.kind == "ours" or spec.layout == "ours":
        df_ours = load_ours_outputs(spec, include_barrier_g=include_barrier_g)
        if not df_ours.empty:
            return df_ours
        eprint(f"[INFO] fallback to generic loader for ours-like root: {spec.label} | {spec.path}")
        return load_generic_outputs(spec)
    if spec.layout == "dagma":
        return load_dagma_outputs(spec)
    if spec.layout == "generic":
        return load_generic_outputs(spec)

    # auto
    df_dagma = load_dagma_outputs(spec)
    if not df_dagma.empty:
        return df_dagma
    return load_generic_outputs(spec)


def _duplicate_variant_rows(df: pd.DataFrame, src_variant: str, dst_variant: str, reason: str) -> pd.DataFrame:
    if df.empty or "variant" not in df.columns:
        return df
    src_mask = df["variant"].astype(str).str.lower() == str(src_variant).lower()
    dst_mask = df["variant"].astype(str).str.lower() == str(dst_variant).lower()
    if not src_mask.any() or dst_mask.any():
        return df
    dup = df.loc[src_mask].copy()
    dup["variant"] = dst_variant
    dup["variant_source"] = reason
    if "variant_source" not in df.columns:
        df = df.copy()
        df["variant_source"] = "original"
    return pd.concat([df, dup], ignore_index=True)


def _fill_metric_from_candidates(df: pd.DataFrame, target: str, candidates: Sequence[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if target not in out.columns:
        out[target] = np.nan
    current = pd.to_numeric(out[target], errors="coerce")
    for cand in candidates:
        if cand == target or cand not in out.columns:
            continue
        vals = pd.to_numeric(out[cand], errors="coerce")
        fill_mask = current.isna() & vals.notna()
        if bool(fill_mask.any()):
            out.loc[fill_mask, target] = vals.loc[fill_mask]
            current = pd.to_numeric(out[target], errors="coerce")
    return out


def harmonize_metric_columns(df: pd.DataFrame, method_label: str) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    lower_map = {str(c).lower(): c for c in out.columns}

    def pick(*names: str) -> List[str]:
        picked: List[str] = []
        seen = set()
        for name in names:
            col = lower_map.get(str(name).lower())
            if col is not None and col not in seen:
                picked.append(col)
                seen.add(col)
        return picked

    out = _fill_metric_from_candidates(
        out,
        "shd_structural",
        [
            "shd_structural",
            *pick(
                "shd", "structural_shd", "skeleton_shd", "undirected_shd",
                "processed_shd", "threshold_shd", "topk_shd", "raw_shd",
                "mean", "score", "metric", "value",
            ),
        ],
    )
    out = _fill_metric_from_candidates(
        out,
        "shd_directed_edgewise",
        [
            "shd_directed_edgewise",
            *pick(
                "dshd", "directed_shd", "edgewise_shd", "shd_dir", "fdr_shd",
                "processed_dshd", "threshold_dshd", "topk_dshd", "raw_dshd",
                "processed_shd", "threshold_shd", "topk_shd", "raw_shd",
                "shd", "structural_shd", "mean", "score", "metric", "value",
            ),
        ],
    )
    out = _fill_metric_from_candidates(
        out,
        "f1",
        [
            "f1",
            *pick("f1_score", "f1_structural", "f1_undirected", "score_f1"),
        ],
    )
    out = _fill_metric_from_candidates(
        out,
        "f1_dir",
        [
            "f1_dir",
            *pick("f1_directed", "directed_f1", "f1_orientation", "f1_oriented"),
        ],
    )
    return out


def _variant_source_priority(method_label: str, raw_variant: str) -> int:
    method_label = str(method_label).lower()
    raw_variant = str(raw_variant).lower()

    if raw_variant == "topk":
        return 0

    if is_golem_method(method_label):
        rank = {
            "processed": 0,
            "raw": 1,
        }
        return rank.get(raw_variant, 9)

    rank = {
        "raw": 0,
        "processed": 1,
    }
    return rank.get(raw_variant, 9)


def apply_benchmark_variant_policy(df: pd.DataFrame, method_label: str) -> pd.DataFrame:
    """
    Unified comparison policy:
      main:
        - GOLEM    -> processed (fallback raw if processed missing)
        - others   -> raw       (fallback processed if raw missing)
      topk:
        - all methods -> topk
    """
    if df.empty:
        return df

    out = df.copy()

    if "variant" not in out.columns:
        out["variant"] = "raw"

    out["variant"] = out["variant"].map(lambda x: canonicalize_variant_name(x) or str(x).lower())
    if "variant_source" not in out.columns:
        out["variant_source"] = "original"

    # Fallback duplication only when the preferred variant is missing.
    if is_golem_method(method_label):
        out = _duplicate_variant_rows(out, "raw", "processed", "duplicated-from-raw-for-golem-main")
    else:
        out = _duplicate_variant_rows(out, "processed", "raw", "duplicated-from-processed-for-nongolem-main")

    # SDCD often only has one of raw/topk; keep old friendly fallback.
    if "sdcd" in str(method_label).lower():
        out = _duplicate_variant_rows(out, "raw", "topk", "duplicated-from-raw-for-sdcd")
        out = _duplicate_variant_rows(out, "topk", "raw", "duplicated-from-topk-for-sdcd")

    out["variant_original"] = out["variant"]

    def _to_compare_variant(v: str) -> Optional[str]:
        v = str(v).lower()
        if v in {"raw", "processed"}:
            return "main"
        if v == "topk":
            return "topk"
        return None

    out["variant"] = out["variant_original"].map(_to_compare_variant)
    out = out[out["variant"].notna()].copy()

    out["_variant_priority"] = out["variant_original"].map(lambda v: _variant_source_priority(method_label, str(v)))

    dedup_key = [c for c in ["method", "gid", "d", "s0", "er", "m", "variant"] if c in out.columns]
    if dedup_key:
        out = out.sort_values(dedup_key + ["_variant_priority"]).drop_duplicates(subset=dedup_key, keep="first")

    out = out.drop(columns=["_variant_priority"])
    out = harmonize_metric_columns(out, method_label)

    dedup_cols = [c for c in out.columns if c not in {"variant_source"}]
    out = out.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    return out


def harmonize_method_variants(df: pd.DataFrame, method_label: str) -> pd.DataFrame:
    if df.empty:
        return df
    return apply_benchmark_variant_policy(df, method_label)


def place_legend_outside(fig: plt.Figure, ax: plt.Axes, right_frac: float = 0.80) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=True,
            borderaxespad=0.0,
        )
        fig.tight_layout(rect=[0.0, 0.0, right_frac, 1.0])
    else:
        fig.tight_layout()


# =========================
# Summary / plotting / tables
# =========================
def infer_available_metrics(df: pd.DataFrame, requested_metrics: Sequence[str]) -> List[str]:
    return [m for m in requested_metrics if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any()]


def infer_available_variants(df: pd.DataFrame) -> List[str]:
    vals = [str(v) for v in df.get("variant", pd.Series(dtype=str)).dropna().unique().tolist()]
    preferred = [v for v in COMPARE_VARIANT_ORDER if v in vals]
    others = sorted([v for v in vals if v not in preferred])
    out = preferred + others
    return out if out else ["main"]


def build_group_mean_std(df_long: pd.DataFrame, metrics: Sequence[str], method_order: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    group_cols = ["method", "group", "gid", "d", "s0", "er", "variant"]
    for key, sub in df_long.groupby(group_cols, sort=True, observed=False):
        row = dict(zip(group_cols, key))
        row["num_m"] = int(sub["m"].nunique())
        for metric in metrics:
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy(dtype=float) if metric in sub.columns else np.array([], dtype=float)
            row[f"{metric}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            row[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["method"] = pd.Categorical(out["method"], categories=list(method_order), ordered=True)
    return out.sort_values(["er", "d", "s0", "method", "variant"]).reset_index(drop=True)


def autoscale_with_pad(ax: plt.Axes, values: Sequence[float], pad_frac: float = 0.08) -> None:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if vals.size == 0:
        return
    ymin = float(np.min(vals))
    ymax = float(np.max(vals))
    if ymax == ymin:
        pad = max(1.0, abs(ymax) * pad_frac, 0.5)
        ymin -= pad
        ymax += pad
    else:
        pad = (ymax - ymin) * pad_frac
        ymin -= pad
        ymax += pad
    if ymin >= 0:
        ymin = max(0.0, ymin)
    ax.set_ylim(ymin, ymax)


def annotate_points_smart(
    ax: plt.Axes,
    x_to_vals: Dict[float, List[Tuple[float, str]]],
    fmt: str = ANNOTATION_VALUE_FMT,
    fontsize: int = ANNOTATION_FONT_SIZE,
    step_frac: float = ANNOTATION_STEP_FRAC,
) -> None:
    ymin, ymax = ax.get_ylim()
    yspan = max(ymax - ymin, 1e-8)
    base_step = step_frac * yspan
    for x, items in x_to_vals.items():
        for rank, (y, label_text) in enumerate(sorted(items, key=lambda t: t[0])):
            if np.isfinite(y):
                ax.text(
                    x,
                    y + (rank + 1) * base_step,
                    label_text if label_text else fmt.format(y),
                    fontsize=fontsize,
                    ha="center",
                    va="bottom",
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", alpha=0.55, edgecolor="none"),
                )


def build_extreme_annotations_for_panel(
    panel_df: pd.DataFrame,
    mean_col: str,
    metric: str,
    top_k: int = ANNOTATION_TOP_K,
    value_fmt: str = ANNOTATION_VALUE_FMT,
) -> Dict[float, List[Tuple[float, str]]]:
    """
    For each dataset (d, s0) in the current panel, only annotate:
      - the top_k best methods
      - the single worst method

    Labels are rendered as compact method abbreviations plus the numeric value,
    e.g. U14.0, S3.2, DA20.4.

    For SHD-like metrics, smaller is better. For F1-like metrics, larger is better.
    The return format matches annotate_points_smart().
    """
    required_cols = {"d", "s0", "method", mean_col}
    if panel_df.empty or not required_cols.issubset(panel_df.columns):
        return {}

    lower_is_better = metric_lower_is_better(metric)
    work = panel_df[["d", "s0", "method", mean_col]].copy()
    work[mean_col] = pd.to_numeric(work[mean_col], errors="coerce")
    work = work[np.isfinite(work[mean_col])].copy()
    if work.empty:
        return {}

    x_to_vals: Dict[float, List[Tuple[float, str]]] = {}
    for (_d, _s0), sub in work.groupby(["d", "s0"], sort=True, observed=False):
        if sub.empty:
            continue
        sub_sorted = sub.sort_values([mean_col, "method"], ascending=[lower_is_better, True]).reset_index(drop=True)
        best = sub_sorted.head(max(0, int(top_k)))
        worst = sub_sorted.tail(1)
        chosen = pd.concat([best, worst], ignore_index=True).drop_duplicates(subset=["method"], keep="first")
        for _, row in chosen.iterrows():
            x = float(row["d"])
            y = float(row[mean_col])
            method_abbr = abbreviate_method_label(str(row["method"]))
            label_text = f"{method_abbr}{value_fmt.format(y)}"
            x_to_vals.setdefault(x, []).append((y, label_text))
    return x_to_vals


def save_figure_in_formats(fig: plt.Figure, out_base: Path, fig_formats: Sequence[str], dpi: int) -> int:
    count = 0
    for fmt in fig_formats:
        out_path = out_base.with_suffix(f".{fmt}")
        kwargs = {"bbox_inches": "tight"}
        if fmt == "png":
            kwargs["dpi"] = dpi
        fig.savefig(out_path, **kwargs)
        count += 1
    return count


def save_per_m_plots(
    df_long: pd.DataFrame,
    metrics: Sequence[str],
    variants: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    method_order: Sequence[str],
    marker_map: Dict[str, str],
    linestyle_map: Dict[str, str],
    require_all_methods: bool = False,
    dpi: int = 220,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    gids = sorted(df_long["gid"].dropna().unique().tolist(), key=gid_sort_key)
    required_n = len(method_order)

    for gid in gids:
        sub = df_long[df_long["gid"] == gid].copy()
        if sub.empty:
            continue
        if require_all_methods and sub["method"].nunique() < required_n:
            continue
        d = int(sub["d"].iloc[0])
        s0 = int(sub["s0"].iloc[0])
        er = int(sub["er"].iloc[0])
        m_ticks = sorted(pd.to_numeric(sub["m"], errors="coerce").dropna().astype(int).unique().tolist())

        for variant in variants:
            for metric in metrics:
                fig, ax = plt.subplots(figsize=(7.4, 5.2))
                panel_vals: List[float] = []
                plotted_any = False
                for method in method_order:
                    sm = sub[(sub["method"] == method) & (sub["variant"] == variant)].copy()
                    if sm.empty or metric not in sm.columns:
                        continue
                    sm = sm.sort_values("m")
                    x = pd.to_numeric(sm["m"], errors="coerce").to_numpy(dtype=int)
                    y = pd.to_numeric(sm[metric], errors="coerce").to_numpy(dtype=float)
                    mask = np.isfinite(y)
                    x, y = x[mask], y[mask]
                    if len(y) == 0:
                        continue
                    ax.plot(
                        x,
                        y,
                        marker=marker_map.get(str(method), "o"),
                        linestyle=linestyle_map.get(str(method), "-"),
                        color=METHOD_COLOR_MAP.get(normalize_method_label(str(method))),
                        label=str(method),
                    )
                    panel_vals.extend(y.tolist())
                    plotted_any = True
                if not plotted_any:
                    plt.close(fig)
                    continue
                ax.set_title(
                    f"{gid} | d={d}, s0={s0}, er={er}\n"
                    f"{display_variant_label(variant)} | {METRIC_LABEL.get(metric, metric)} | per-m comparison"
                )
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.set_xlabel("m")
                ax.grid(True, alpha=0.3)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.set_xticks(m_ticks)
                autoscale_with_pad(ax, panel_vals)
                place_legend_outside(fig, ax)
                out_base = out_dir / f"{gid}_{variant}_{metric}_per_m"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)
    return saved


def save_mean_std_plots(
    df_summary: pd.DataFrame,
    metrics: Sequence[str],
    variants: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    method_order: Sequence[str],
    marker_map: Dict[str, str],
    linestyle_map: Dict[str, str],
    require_all_methods: bool = False,
    annotate: bool = True,
    dpi: int = 220,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    required_n = len(method_order)

    for er in sorted(pd.to_numeric(df_summary["er"], errors="coerce").dropna().astype(int).unique().tolist()):
        sub_er = df_summary[df_summary["er"] == er].copy()
        if require_all_methods:
            keep_ds = [
                int(d)
                for d in sorted(pd.to_numeric(sub_er["d"], errors="coerce").dropna().astype(int).unique().tolist())
                if int(sub_er[sub_er["d"] == d]["method"].nunique()) >= required_n
            ]
            sub_er = sub_er[sub_er["d"].isin(keep_ds)].copy()
        if sub_er.empty:
            continue

        for variant in variants:
            for metric in metrics:
                mean_col, std_col = f"{metric}_mean", f"{metric}_std"
                if mean_col not in sub_er.columns or std_col not in sub_er.columns:
                    continue

                fig, ax = plt.subplots(figsize=(7.6, 5.4))
                panel_vals: List[float] = []
                panel_df = sub_er[sub_er["variant"] == variant].copy()
                plotted_any = False

                for method in method_order:
                    sm = sub_er[(sub_er["method"] == method) & (sub_er["variant"] == variant)].copy()
                    if sm.empty:
                        continue
                    sm = sm.sort_values(["d", "s0"])
                    x = pd.to_numeric(sm["d"], errors="coerce").to_numpy(dtype=float)
                    y = pd.to_numeric(sm[mean_col], errors="coerce").to_numpy(dtype=float)
                    e = pd.to_numeric(sm[std_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    mask = np.isfinite(x) & np.isfinite(y)
                    x, y, e = x[mask], y[mask], e[mask]
                    if len(y) == 0:
                        continue
                    ax.errorbar(
                        x,
                        y,
                        yerr=e,
                        marker=marker_map.get(str(method), "o"),
                        linestyle=linestyle_map.get(str(method), "-"),
                        color=METHOD_COLOR_MAP.get(normalize_method_label(str(method))),
                        capsize=3,
                        label=str(method),
                    )
                    panel_vals.extend((y - e).tolist())
                    panel_vals.extend((y + e).tolist())
                    plotted_any = True
                if not plotted_any:
                    plt.close(fig)
                    continue

                ax.set_title(
                    f"ER={er} | {display_variant_label(variant)} | {METRIC_LABEL.get(metric, metric)}\n"
                    f"mean ± std over m"
                )
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.set_xlabel("d")
                ax.grid(True, alpha=0.3)
                ax.set_xticks(sorted(pd.to_numeric(sub_er["d"], errors="coerce").dropna().astype(int).unique().tolist()))
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                autoscale_with_pad(ax, panel_vals)
                if annotate:
                    selected_x_to_vals = build_extreme_annotations_for_panel(
                        panel_df=panel_df,
                        mean_col=mean_col,
                        metric=metric,
                        top_k=ANNOTATION_TOP_K,
                        value_fmt=ANNOTATION_VALUE_FMT,
                    )
                    if selected_x_to_vals:
                        annotate_points_smart(
                            ax,
                            selected_x_to_vals,
                            fmt=ANNOTATION_VALUE_FMT,
                            fontsize=ANNOTATION_FONT_SIZE,
                            step_frac=ANNOTATION_STEP_FRAC,
                        )
                place_legend_outside(fig, ax)
                out_base = out_dir / f"ER{er}_{variant}_{metric}_mean_std"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)
    return saved


def format_mean_std(mean_val: Any, std_val: Any, precision: int = 2, nan_placeholder: str = "--") -> str:
    mean_num = pd.to_numeric(pd.Series([mean_val]), errors="coerce").iloc[0]
    std_num = pd.to_numeric(pd.Series([std_val]), errors="coerce").iloc[0]
    if pd.isna(mean_num):
        return nan_placeholder
    if pd.isna(std_num):
        return f"{float(mean_num):.{precision}f}"
    return f"{float(mean_num):.{precision}f} $\\pm$ {float(std_num):.{precision}f}"


def build_latex_source_table(df_summary: pd.DataFrame, latex_metrics: Sequence[str]) -> pd.DataFrame:
    rows = []
    for _, row in df_summary.iterrows():
        base = {
            "er": int(row["er"]),
            "d": int(row["d"]),
            "s0": int(row["s0"]),
            "gid": row["gid"],
            "variant": str(row["variant"]),
            "method": str(row["method"]),
            "num_m": int(row["num_m"]),
        }
        for metric in latex_metrics:
            base[f"{metric}_mean"] = row.get(f"{metric}_mean", np.nan)
            base[f"{metric}_std"] = row.get(f"{metric}_std", np.nan)
            base[metric] = format_mean_std(base[f"{metric}_mean"], base[f"{metric}_std"])
        rows.append(base)
    return pd.DataFrame(rows).sort_values(["er", "variant", "d", "s0", "method"]).reset_index(drop=True)


def dataframe_to_latex_tabular(
    df_disp: pd.DataFrame,
    caption: str,
    label: str,
    column_format: Optional[str] = None,
    use_resizebox: bool = True,
) -> str:
    ncols = len(df_disp.columns)
    if column_format is None:
        column_format = "ll" + "c" * max(0, ncols - 2)

    header_cols = [latex_escape(c) for c in df_disp.columns]
    body_lines = []
    for _, row in df_disp.iterrows():
        cells = [latex_escape(v) if not isinstance(v, str) or "$\\pm$" not in v else v for v in row.tolist()]
        body_lines.append("        " + " & ".join(cells) + r" \\")
    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
    ]
    if use_resizebox:
        lines.append(r"    \resizebox{\textwidth}{!}{%")
    lines.extend(
        [
            f"    \\begin{{tabular}}{{{column_format}}}",
            r"        \toprule",
            "        " + " & ".join(header_cols) + r" \\",
            r"        \midrule",
        ]
    )
    lines.extend(body_lines if body_lines else [r"        -- \\"])
    lines.extend([r"        \bottomrule", r"    \end{tabular}"])
    if use_resizebox:
        lines.append(r"    }")
    lines.append(r"\end{table}")
    return "\n".join(lines)

def resolve_present_method_order(method_order: Sequence[str], present_methods: Sequence[str]) -> List[str]:
    present = [str(m) for m in present_methods if str(m)]
    ordered: List[str] = []
    seen = set()
    for method in method_order:
        key = str(method)
        if key in present and key not in seen:
            ordered.append(key)
            seen.add(key)
    for method in present:
        if method not in seen:
            ordered.append(method)
            seen.add(method)
    return ordered



def write_latex_tables(
    df_summary: pd.DataFrame,
    latex_metrics: Sequence[str],
    variants: Sequence[str],
    out_tables_dir: Path,
    method_order: Sequence[str],
    tex_filename: str = "table.tex",
) -> Path:
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    df_src = build_latex_source_table(df_summary, latex_metrics)
    df_src.to_csv(out_tables_dir / "latex_source_table.csv", index=False)

    present_methods = df_src["method"].astype(str).dropna().unique().tolist() if not df_src.empty else []
    table_method_order = resolve_present_method_order(method_order, present_methods)

    parts = [
        "% Auto-generated by plots_gaussian_linear_benchmark_v2.py",
        "% Require in LaTeX preamble: \\usepackage{booktabs}, \\usepackage{graphicx}",
        "",
    ]
    for er in sorted(df_src["er"].dropna().astype(int).unique().tolist()):
        parts.extend([f"% ==================== ER = {er} ====================", f"\\subsection*{{ER = {er}}}", ""])
        sub_er = df_src[df_src["er"] == er].copy()
        for variant in variants:
            sub = sub_er[sub_er["variant"] == variant].copy()
            if sub.empty:
                continue
            variant_present_methods = sub["method"].astype(str).dropna().unique().tolist()
            variant_method_order = resolve_present_method_order(table_method_order, variant_present_methods)

            disp_rows = []
            for (d, s0), sg in sub.groupby(["d", "s0"], sort=True):
                row_out = {"d": int(d), "s0": int(s0)}
                for method in variant_method_order:
                    sm = sg[sg["method"].astype(str) == str(method)]
                    if sm.empty:
                        for metric in latex_metrics:
                            row_out[f"{method}-{METRIC_LATEX_LABEL.get(metric, metric)}"] = "--"
                    else:
                        rr = sm.iloc[0]
                        for metric in latex_metrics:
                            row_out[f"{method}-{METRIC_LATEX_LABEL.get(metric, metric)}"] = rr.get(metric, "--")
                disp_rows.append(row_out)
            if not disp_rows:
                continue
            df_disp = pd.DataFrame(disp_rows).sort_values(["d", "s0"]).reset_index(drop=True)
            caption = (
                f"Gaussian linear comparison for ER={er}, display-variant={variant}. "
                f"For main: GOLEM uses processed and others use raw. "
                f"Each entry is mean $\\pm$ std over $m$."
            )
            label = f"tab:gaussian_linear_er{er}_{variant}"
            parts.append(
                dataframe_to_latex_tabular(
                    df_disp,
                    caption,
                    label,
                    column_format="ll" + "c" * (len(df_disp.columns) - 2),
                    use_resizebox=True,
                )
            )
            parts.append("")
    tex_path = out_tables_dir / tex_filename
    tex_path.write_text("\n".join(parts), encoding="utf-8")
    return tex_path


def write_method_manifest(df_long: pd.DataFrame, out_tables: Path) -> Path:
    cols = [
        "method", "variant", "variant_original", "er", "d", "s0", "m", "gid",
        "source_path", "layout", "variant_source"
    ]
    keep = [c for c in cols if c in df_long.columns]
    manifest = (
        df_long[keep]
        .drop_duplicates()
        .sort_values([c for c in ["method", "variant", "variant_original", "er", "d", "s0", "m"] if c in keep])
        .reset_index(drop=True)
    )
    out_path = out_tables / "method_manifest.csv"
    manifest.to_csv(out_path, index=False)
    return out_path


def print_data_summary(df_long: pd.DataFrame, method_order: Sequence[str]) -> None:
    eprint("\n[INFO] detected methods and available data:")
    key_metrics = ["shd_structural", "shd_directed_edgewise", "f1", "f1_dir"]
    for method in method_order:
        sub = df_long[df_long["method"] == method]
        if sub.empty:
            continue
        variants = sorted(sub["variant"].astype(str).unique().tolist())
        raw_variants = sorted(sub["variant_original"].astype(str).unique().tolist()) if "variant_original" in sub.columns else []
        n_groups = int(sub["gid"].nunique())
        n_rows = int(len(sub))
        m_min = int(sub["m"].min())
        m_max = int(sub["m"].max())
        metric_hits = []
        for metric in key_metrics:
            if metric in sub.columns and pd.to_numeric(sub[metric], errors="coerce").notna().any():
                metric_hits.append(metric)
        eprint(
            f"  - {method:20s} groups={n_groups:3d} rows={n_rows:5d} "
            f"display_variants={variants} source_variants={raw_variants} "
            f"m-range=[{m_min},{m_max}] metrics={metric_hits}"
        )
    eprint("")


# =========================
# Main
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot gaussian_linear figures for either benchmark comparison or legacy-vs-SMNC self comparison.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--task-mode", choices=["benchmark", "selfmethod", "all"], default=DEFAULT_TASK_MODE, help="benchmark: ours + benchmark baselines, default d<=100; selfmethod: only legacy/SMNC, default 10<=d<=200; all: no preset filtering")
    parser.add_argument("--ours-root", action="append", default=None, help="Repeatable. Format: LABEL=PATH")
    parser.add_argument("--benchmark", action="append", default=None, help="Repeatable. Format: LABEL=PATH or LABEL:TYPE=PATH")
    parser.add_argument("--no-default-benchmarks", action="store_true", help="Do not use built-in benchmark defaults when --benchmark is omitted")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="Output directory. If omitted, a mode-specific directory name is used.")
    parser.add_argument("--only-methods", type=str, default=None, help="Comma-separated method labels to keep after normalization, e.g. 'legacy,smnc'")
    parser.add_argument("--keep-d", type=str, default=None, help="Comma-separated d values to keep, e.g. '10,20,30,40,50'. Overrides the mode default d-range.")
    parser.add_argument("--min-d", type=int, default=None, help="Keep only rows with d >= min_d. selfmethod mode defaults to 10.")
    parser.add_argument("--max-d", type=int, default=None, help="Keep only rows with d <= max_d. benchmark mode defaults to 100; selfmethod mode defaults to 200.")
    parser.add_argument("--keep-er", type=str, default=None, help="Comma-separated er values to keep, e.g. '8' or '4,8'")
    parser.add_argument("--metrics", type=str, default=DEFAULT_METRICS)
    parser.add_argument("--latex-metrics", type=str, default=DEFAULT_LATEX_METRICS)
    parser.add_argument("--fig-formats", type=str, default=DEFAULT_FIG_FORMATS)
    parser.add_argument("--include-barrier-g", action="store_true", help="Include barrier_G for Ours")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--require-all-methods", action="store_true", help="Only plot groups where all declared methods are present")
    parser.add_argument("--no-annotate", action="store_true")
    parser.add_argument("--tex-filename", type=str, default="table.tex")
    args = parser.parse_args()

    requested_metrics = parse_metrics_csv(args.metrics)
    requested_latex_metrics = parse_metrics_csv(args.latex_metrics)
    fig_formats = parse_fig_formats(args.fig_formats)
    annotate = not bool(args.no_annotate)

    requested_methods = resolve_task_mode_method_filter(args)
    keep_d = resolve_task_mode_keep_d(args)
    min_d = resolve_task_mode_min_d(args)
    max_d = resolve_task_mode_max_d(args)
    keep_er = parse_int_csv(args.keep_er)

    specs, declared_method_order = collect_method_specs(args)
    specs, declared_method_order = filter_method_specs_for_task_mode(
        specs=specs,
        declared_order=declared_method_order,
        task_mode=str(args.task_mode).lower(),
        requested_methods=requested_methods,
    )
    if not specs:
        raise RuntimeError("No method specs found after task-mode / method filtering.")

    dfs: List[pd.DataFrame] = []
    for spec in specs:
        eprint(f"[INFO] loading {spec.kind:9s} | {spec.label:15s} | layout={spec.layout:7s} | root={spec.path}")
        df_method = load_method_outputs(spec, include_barrier_g=bool(args.include_barrier_g))
        df_method = harmonize_method_variants(df_method, spec.label)
        if df_method.empty:
            eprint(f"[WARN] no readable outputs found for {spec.label}")
            continue
        dfs.append(df_method)

    if not dfs:
        raise RuntimeError("No readable outputs found in any input root.")

    df_long = pd.concat(dfs, ignore_index=True)
    df_long = apply_dataframe_filters(
        df=df_long,
        requested_methods=requested_methods,
        keep_d=keep_d,
        min_d=min_d,
        max_d=max_d,
        keep_er=keep_er,
    )
    if df_long.empty:
        raise RuntimeError("No rows remain after applying task/method/dataset filters.")
    df_long = df_long.sort_values(["er", "d", "s0", "m", "method", "variant"]).reset_index(drop=True)

    present_methods = df_long["method"].astype(str).dropna().unique().tolist()
    method_order = [m for m in declared_method_order if m in present_methods]
    if not method_order:
        method_order = sorted(present_methods)

    marker_map, linestyle_map = build_style_maps(method_order)

    available_metrics = infer_available_metrics(df_long, requested_metrics)
    available_latex_metrics = infer_available_metrics(df_long, requested_latex_metrics)
    variants = infer_available_variants(df_long)

    if not available_metrics:
        raise RuntimeError(f"No requested plot metrics found. Columns={list(df_long.columns)}")
    if not available_latex_metrics:
        raise RuntimeError(f"No requested LaTeX metrics found. Columns={list(df_long.columns)}")

    out_root = (args.out_root or default_out_root_for_task_mode(str(args.task_mode).lower())).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    out_per_m = out_root / "per_m"
    out_mean = out_root / "mean_std"
    out_tables = out_root / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    df_long.to_csv(out_tables / "per_m_metrics_long.csv", index=False)
    write_method_manifest(df_long, out_tables)

    summary_metric_union = sorted(set(available_metrics).union(set(available_latex_metrics)))
    df_summary = build_group_mean_std(df_long, summary_metric_union, method_order=method_order)
    df_summary.to_csv(out_tables / "group_mean_std.csv", index=False)

    print_data_summary(df_long, method_order)

    n_per_m = save_per_m_plots(
        df_long=df_long,
        metrics=available_metrics,
        variants=variants,
        out_dir=out_per_m,
        fig_formats=fig_formats,
        method_order=method_order,
        marker_map=marker_map,
        linestyle_map=linestyle_map,
        require_all_methods=bool(args.require_all_methods),
        dpi=int(args.dpi),
    )
    n_mean = save_mean_std_plots(
        df_summary=df_summary,
        metrics=available_metrics,
        variants=variants,
        out_dir=out_mean,
        fig_formats=fig_formats,
        method_order=method_order,
        marker_map=marker_map,
        linestyle_map=linestyle_map,
        require_all_methods=bool(args.require_all_methods),
        annotate=annotate,
        dpi=int(args.dpi),
    )
    tex_path = write_latex_tables(
        df_summary=df_summary,
        latex_metrics=available_latex_metrics,
        variants=variants,
        out_tables_dir=out_tables,
        method_order=method_order,
        tex_filename=str(args.tex_filename),
    )

    print(f"[DONE] task mode               : {args.task_mode}")
    print(f"[DONE] methods used            : {method_order}")
    print(f"[DONE] requested methods       : {requested_methods if requested_methods else 'ALL'}")
    print(f"[DONE] keep d                  : {keep_d if keep_d else 'ALL'}")
    print(f"[DONE] max d                   : {max_d if max_d is not None else 'NONE'}")
    print(f"[DONE] keep er                 : {keep_er if keep_er else 'ALL'}")
    print(f"[DONE] display variants used   : {variants}")
    print(f"[DONE] plot metrics            : {available_metrics}")
    print(f"[DONE] latex metrics           : {available_latex_metrics}")
    print(f"[DONE] saved figure files      : {n_per_m + n_mean}")
    print(f"[DONE] saved per-m figure files: {n_per_m}")
    print(f"[DONE] saved mean±std files    : {n_mean}")
    print(f"[DONE] tables dir              : {out_tables}")
    print(f"[DONE] tex file                : {tex_path}")


if __name__ == "__main__":
    main()
