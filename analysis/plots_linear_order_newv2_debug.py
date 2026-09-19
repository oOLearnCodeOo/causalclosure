#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot gaussian_linear NEW v2 results for OUR method under different order settings.

What this script supports
-------------------------
1) Regular numeric order runs under a common base root, e.g.
      order=0.1, order=0.3, ..., order=0.9
2) no_order treated as order=0
3) Extra custom result roots that join the comparison with a custom legend label,
   e.g. an additional directory shown as "ancestry cue"
4) Legend outside the figure
5) ER-level comparison plots in benchmark style:
      same ER in one figure, x-axis = d, one line per order / custom source label
6) Flexible parser for future additions:
      --extra-series "LEGEND NAME=/path/to/result_root"

Default directories
-------------------
By default the script loads the NEW v2 explicit roots:
  - bound WG backbone: gaussian_linear_newv2_cov32e8_mu10_to_03_no_cycle_no_order
  - p-node = 0.3: gaussian_linear_newv2_cov32e8_mu10_01_to_03_03_order03
  - p-node = 0.6: gaussian_linear_newv2_cov32e8_mu10_01_to_03_03_order06
  - p-node = 0.9: gaussian_linear_newv2_cov32e8_mu10_01_to_03_03_order09
  - SMNC: policy_cov_03_03__...__mucyc=adaptive__...__cyhead=smnc_final

It still supports the old base-root mode via --base-root and --orders.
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
DEFAULT_BASE_ROOT = None
DEFAULT_ORDERS = ""
DEFAULT_NO_ORDER_DIRNAME = "no_order"
DEFAULT_NEWV2_SERIES = [
    # (
    #     "bound WG backbone",
    #     Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_newv2_cov32e8_mu10_to_03_no_cycle_no_order")
    #     / "policy_cov_03_no_cycle__mode=none__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=0__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final",
    #     "extra",
    #     None,
    #     0.0,
    # ),
    (
        "p-node = 0.3",
        Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_newv2_cov32e8_mu10_01_to_03_03_order03")
        / "policy_cov_03_03__mode=only_back__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final",
        "extra",
        None,
        0.0,
    ),
    # (
    #     "p-node = 0.6",
    #     Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_newv2_cov32e8_mu10_01_to_03_03_order06")
    #     / "policy_cov_03_03__mode=only_back__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final",
    #     "extra",
    #     None,
    #     0.3,
    # ),
    (
        "p-node = 0.9",
        Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_newv2_cov32e8_mu10_01_to_03_03_order09")
        / "policy_cov_03_03__mode=only_back__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final",
        "extra",
        None,
        0.3,
    ),
    (
        "bounded WG + SMNC-cycle",
        Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_newv2_cov32e8_mu10_01_to_03_03")
        / "policy_cov_03_03__mode=none__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=0__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final",
        "extra",
        None,
        0.6,
    ),
]
DEFAULT_BARRIERS = ["A"]
DEFAULT_OUT_ROOT = Path("plots_linear_order_outputs_newv2_debug")
DEFAULT_METRICS = "shd_structural,shd_directed_edgewise,f1,f1_dir"
DEFAULT_FIG_FORMATS = "pdf"
DEFAULT_VARIANTS = "main,topk"
DEFAULT_EXTRA_SERIES = []

VARIANT_CANONICAL_MAP = {
    "raw": "raw",
    "threshold": "raw",
    "processed": "processed",
    "postprocessed": "processed",
    "topk": "topk",
}

COMPARE_VARIANT_ORDER = ["main", "topk"]
COMPARE_VARIANT_LABEL = {
    "main": "MAIN (raw preferred; processed fallback)",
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

GROUP_PATTERNS = [
    re.compile(r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$"),
    re.compile(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)_result$"),
]
M_DIR_PATTERN = re.compile(r"^m=(?P<m>\d+)$")

MARKERS = ["o", "s", "^", "D", "x", "v", "P", "*", "<", ">", "h", "8"]
LINESTYLES = ["-", "--", "-.", ":"]


# =========================
# Data specs
# =========================
@dataclass
class SourceSpec:
    label: str
    root: Path
    source_kind: str  # "no_order", "order", "extra"
    order_value: Optional[float] = None
    sort_key: float = 0.0


# =========================
# Small helpers
# =========================
def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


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


def parse_float_list(s: str) -> List[float]:
    out: List[float] = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
    return out


def parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def parse_labeled_path_spec(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Spec must be LABEL=PATH, got: {spec}")
    label, path = spec.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise ValueError(f"Bad spec: {spec}")
    return label, Path(path)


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


def find_group_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    group_dirs = [p for p in root.rglob("*_result") if p.is_dir() and parse_group_name(p.name) is not None]
    return sorted(set(group_dirs), key=lambda p: (gid_sort_key(canonical_gid(*parse_group_name(p.name))), str(p)))


def build_style_maps(keys: Sequence[Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
    marker_map: Dict[str, str] = {}
    linestyle_map: Dict[str, str] = {}
    for idx, key in enumerate([str(x) for x in keys]):
        marker_map[key] = MARKERS[idx % len(MARKERS)]
        linestyle_map[key] = LINESTYLES[(idx // len(MARKERS)) % len(LINESTYLES)]
    return marker_map, linestyle_map


def display_variant_label(variant: str) -> str:
    return COMPARE_VARIANT_LABEL.get(str(variant), str(variant).upper())


def format_order_label(order: float) -> str:
    if abs(float(order)) < 1e-12:
        return "0"
    return f"{float(order):g}"


def format_order_legend_label(order: float) -> str:
    if abs(float(order)) < 1e-12:
        return "order=0 (no_order)"
    return f"order={float(order):g}"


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

    for src_key, block in mapping.items():
        variant = canonicalize_variant_name(src_key)
        if variant is None or not isinstance(block, dict):
            continue
        norm = _normalize_metric_block(block)
        if norm:
            blocks[variant] = {**blocks.get(variant, {}), **norm}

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
# Loading outputs
# =========================
def _barrier_dir_name(barrier: str) -> str:
    barrier = str(barrier).strip().upper()
    if barrier not in {"A", "G"}:
        raise ValueError(f"Unsupported barrier: {barrier}. Use A or G.")
    return f"barrier_{barrier}"


def _select_best_result_file(bdir: Path) -> Optional[Path]:
    candidates = [p for p in bdir.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".pt", ".npz"}]
    if not candidates:
        return None
    return sorted(candidates, key=_file_priority)[0]


def _infer_m_from_path(path: Path, default: int = 0) -> int:
    """Infer m from any ancestor named m=<int>. If absent, use default.

    The NEW v2 folders sometimes do not have the old m=<int>/barrier_A layout.
    Using m=0 keeps the downstream mean/std code working without dropping data.
    """
    for parent in [path.parent, *path.parents]:
        m = M_DIR_PATTERN.match(parent.name)
        if m:
            return int(m["m"])
    return int(default)


def _infer_barrier_from_path(path: Path, requested_barriers: Sequence[str]) -> str:
    """Infer barrier from a barrier_A / barrier_G ancestor; fallback to first requested barrier."""
    for parent in [path.parent, *path.parents]:
        name = parent.name.lower()
        if name == "barrier_a":
            return "A"
        if name == "barrier_g":
            return "G"
    return str(requested_barriers[0]).upper() if requested_barriers else "A"


def _candidate_result_files_under_group(group_dir: Path) -> List[Path]:
    """Return readable scalar result files under one d*_s*_er*_result group.

    Old script assumed:
        group_dir/m=<int>/barrier_A/{metrics.json,result.pt,...}

    Your NEW v2 outputs may be one level different, so this function searches
    recursively inside the group directory. It still gives priority to the old
    canonical filenames and avoids obvious large/raw input files.
    """
    suffixes = {".json", ".pt", ".npz"}
    skip_name_tokens = {
        "adj", "graph", "x", "data", "dataset", "samples", "theta", "true", "noise",
    }
    candidates: List[Path] = []
    for p in group_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in suffixes:
            continue
        low = p.name.lower()
        # Keep canonical files no matter what. For non-canonical files, avoid
        # obvious raw data / graph dumps that can be huge or not scalar metrics.
        if low not in {"metrics.json", "result.pt"}:
            if any(tok in low for tok in skip_name_tokens) and not any(tok in low for tok in ["metric", "result", "eval", "summary"]):
                continue
        candidates.append(p)
    return sorted(candidates, key=lambda x: (_file_priority(x), len(str(x)), str(x)))


def load_source_outputs(spec: SourceSpec, barriers: Sequence[str]) -> pd.DataFrame:
    root = spec.root
    if not root.exists():
        eprint(f"[WARN] missing source root, skip: {root}")
        return pd.DataFrame()

    group_dirs = find_group_dirs(root)
    if not group_dirs:
        eprint(f"[WARN] no d*_s*_er*_result directories found under: {root}")
        examples = [p for p in root.rglob("*") if p.is_dir()][:10]
        if examples:
            eprint("[DEBUG] first directories under root:")
            for p in examples:
                eprint(f"        {p}")
        return pd.DataFrame()

    eprint(f"[DEBUG] found {len(group_dirs)} group dirs under {root}")

    rows: List[Dict[str, Any]] = []
    groups_with_files = 0
    files_tried = 0
    files_loaded = 0

    for group_dir in group_dirs:
        parsed = parse_group_name(group_dir.name)
        if parsed is None:
            continue
        d_dir, s0_dir, er_dir = parsed

        candidate_files = _candidate_result_files_under_group(group_dir)
        if not candidate_files:
            continue
        groups_with_files += 1

        for best_file in candidate_files:
            barrier_from_file = _infer_barrier_from_path(best_file, barriers)
            if barrier_from_file not in {str(b).upper() for b in barriers}:
                continue

            files_tried += 1
            payload = _load_any_scalar_payload(best_file)
            if payload is None:
                continue
            meta, blocks = payload
            if not blocks:
                continue
            files_loaded += 1

            d = int(meta.get("d", d_dir))
            s0 = int(meta.get("s0", s0_dir))
            er = int(meta.get("er", er_dir))
            m = int(meta.get("m", _infer_m_from_path(best_file, default=0)))

            if spec.source_kind == "extra":
                series_label = spec.label
                order_value = np.nan
                order_label = spec.label
            else:
                ov = float(spec.order_value or 0.0)
                series_label = format_order_legend_label(ov)
                order_value = ov
                order_label = format_order_label(ov)

            base = {
                "source_kind": spec.source_kind,
                "series_label": series_label,
                "series_sort_key": float(spec.sort_key),
                "order": order_value,
                "order_label": order_label,
                "barrier": barrier_from_file,
                "group": group_dir.name,
                "gid": canonical_gid(d, s0, er),
                "d": d,
                "s0": s0,
                "er": er,
                "m": m,
                "group_dir": str(group_dir),
                "m_dir": str(best_file.parent),
                "source_path": str(best_file),
            }
            for variant, block in blocks.items():
                row = dict(base)
                row["variant_original"] = variant
                row.update(block)
                rows.append(row)

    if not rows:
        eprint(
            f"[WARN] found {len(group_dirs)} group dirs and {groups_with_files} groups with candidate result files, "
            f"but loaded 0 metric rows under: {root}"
        )
        # Print a few concrete files to remove guesswork on the next run.
        sample_files: List[Path] = []
        for gd in group_dirs[:5]:
            sample_files.extend(_candidate_result_files_under_group(gd)[:5])
            if len(sample_files) >= 10:
                break
        if sample_files:
            eprint("[DEBUG] candidate files seen but not parsed:")
            for p in sample_files[:10]:
                eprint(f"        {p}")
        else:
            eprint("[DEBUG] no .json/.pt/.npz candidate files found inside group dirs.")
        return pd.DataFrame()

    eprint(f"[DEBUG] tried {files_tried} files, loaded {files_loaded} files, produced {len(rows)} rows for {spec.label}")

    df = pd.DataFrame(rows)
    for col in ["d", "s0", "er", "m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["series_sort_key"] = pd.to_numeric(df["series_sort_key"], errors="coerce").astype(float)
    return df.sort_values(["er", "d", "s0", "series_sort_key", "m", "barrier", "variant_original"]).reset_index(drop=True)


# =========================
# Variant / metric harmonization
# =========================
def _duplicate_variant_rows(df: pd.DataFrame, src_variant: str, dst_variant: str, reason: str) -> pd.DataFrame:
    if df.empty or "variant_original" not in df.columns:
        return df
    src_mask = df["variant_original"].astype(str).str.lower() == str(src_variant).lower()
    dst_mask = df["variant_original"].astype(str).str.lower() == str(dst_variant).lower()
    if not src_mask.any() or dst_mask.any():
        return df
    dup = df.loc[src_mask].copy()
    dup["variant_original"] = dst_variant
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
    lower_map = {str(c).lower(): c for c in out.columns}
    for cand in candidates:
        col = lower_map.get(str(cand).lower(), cand)
        if col == target or col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        fill_mask = current.isna() & vals.notna()
        if bool(fill_mask.any()):
            out.loc[fill_mask, target] = vals.loc[fill_mask]
            current = pd.to_numeric(out[target], errors="coerce")
    return out


def harmonize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out = _fill_metric_from_candidates(
        out,
        "shd_structural",
        ["shd_structural", "shd", "structural_shd", "skeleton_shd", "undirected_shd"],
    )
    out = _fill_metric_from_candidates(
        out,
        "shd_directed_edgewise",
        ["shd_directed_edgewise", "dshd", "directed_shd", "edgewise_shd", "shd_dir", "fdr_shd", "shd"],
    )
    out = _fill_metric_from_candidates(
        out,
        "f1",
        ["f1", "f1_score", "f1_structural", "f1_undirected", "score_f1"],
    )
    out = _fill_metric_from_candidates(
        out,
        "f1_dir",
        ["f1_dir", "f1_directed", "directed_f1", "f1_orientation", "f1_oriented"],
    )
    return out


def apply_ours_variant_policy(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    if "variant_original" not in out.columns:
        out["variant_original"] = "raw"
    out["variant_original"] = out["variant_original"].map(lambda x: canonicalize_variant_name(x) or str(x).lower())

    if "variant_source" not in out.columns:
        out["variant_source"] = "original"

    out = _duplicate_variant_rows(out, "processed", "raw", "duplicated-from-processed-for-main")

    def _to_compare_variant(v: str) -> Optional[str]:
        v = str(v).lower()
        if v in {"raw", "processed"}:
            return "main"
        if v == "topk":
            return "topk"
        return None

    out["variant"] = out["variant_original"].map(_to_compare_variant)
    out = out[out["variant"].notna()].copy()

    priority_map = {"raw": 0, "processed": 1, "topk": 0}
    out["_variant_priority"] = out["variant_original"].map(lambda x: priority_map.get(str(x), 9))

    dedup_key = [c for c in ["gid", "d", "s0", "er", "series_label", "m", "barrier", "variant"] if c in out.columns]
    out = out.sort_values(dedup_key + ["_variant_priority"]).drop_duplicates(subset=dedup_key, keep="first")
    out = out.drop(columns=["_variant_priority"])
    out = harmonize_metric_columns(out)
    return out.reset_index(drop=True)


# =========================
# Summary / plotting
# =========================
def infer_available_metrics(df: pd.DataFrame, requested_metrics: Sequence[str]) -> List[str]:
    return [m for m in requested_metrics if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any()]


def infer_available_variants(df: pd.DataFrame, requested_variants: Sequence[str]) -> List[str]:
    vals = [str(v) for v in df.get("variant", pd.Series(dtype=str)).dropna().unique().tolist()]
    preferred = [v for v in requested_variants if v in vals]
    others = [v for v in COMPARE_VARIANT_ORDER if v not in preferred and v in vals]
    out = preferred + others
    return out if out else sorted(vals)


def build_order_mean_std(df_long: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    group_cols = ["gid", "group", "d", "s0", "er", "barrier", "variant", "series_label", "series_sort_key"]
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
    return out.sort_values(["er", "d", "s0", "barrier", "variant", "series_sort_key", "series_label"]).reset_index(drop=True)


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


def annotate_points_smart(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, fmt: str = "{:.2f}", fontsize: int = 7) -> None:
    ymin, ymax = ax.get_ylim()
    yspan = max(ymax - ymin, 1e-8)
    step = 0.025 * yspan
    for x, y in zip(xs, ys):
        if np.isfinite(x) and np.isfinite(y):
            ax.text(
                x,
                y + step,
                fmt.format(y),
                fontsize=fontsize,
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.65, edgecolor="none"),
            )


def place_legend_outside(fig: plt.Figure, ax: plt.Axes, right_frac: float = 0.78) -> None:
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


def save_per_series_per_m_plots(
    df_long: pd.DataFrame,
    metrics: Sequence[str],
    variants: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    dpi: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    gids = sorted(df_long["gid"].dropna().unique().tolist(), key=gid_sort_key)
    all_m_values = sorted(pd.to_numeric(df_long["m"], errors="coerce").dropna().astype(int).unique().tolist())
    marker_map, linestyle_map = build_style_maps(all_m_values)

    barriers = sorted(df_long["barrier"].astype(str).dropna().unique().tolist())
    for gid in gids:
        sub_gid = df_long[df_long["gid"] == gid].copy()
        if sub_gid.empty:
            continue
        d = int(sub_gid["d"].iloc[0])
        s0 = int(sub_gid["s0"].iloc[0])
        er = int(sub_gid["er"].iloc[0])

        series_ticks = sorted(sub_gid[["series_label", "series_sort_key"]].drop_duplicates().values.tolist(), key=lambda x: (float(x[1]), str(x[0])))
        xtick_labels = [str(x[0]) for x in series_ticks]
        xtick_pos = np.arange(len(series_ticks), dtype=float)
        series_to_x = {str(label): float(i) for i, (label, _sortkey) in enumerate(series_ticks)}

        for barrier in barriers:
            sub_barrier = sub_gid[sub_gid["barrier"] == barrier].copy()
            if sub_barrier.empty:
                continue

            for variant in variants:
                for metric in metrics:
                    fig, ax = plt.subplots(figsize=(10.4, 6.2))
                    plotted_any = False
                    panel_vals: List[float] = []

                    for m_val in all_m_values:
                        sm = sub_barrier[(sub_barrier["variant"] == variant) & (sub_barrier["m"] == m_val)].copy()
                        if sm.empty or metric not in sm.columns:
                            continue
                        sm = sm.sort_values(["series_sort_key", "series_label"])
                        x = sm["series_label"].map(series_to_x).to_numpy(dtype=float)
                        y = pd.to_numeric(sm[metric], errors="coerce").to_numpy(dtype=float)
                        mask = np.isfinite(x) & np.isfinite(y)
                        x, y = x[mask], y[mask]
                        if len(y) == 0:
                            continue
                        ax.plot(
                            x,
                            y,
                            marker=marker_map.get(str(m_val), "o"),
                            linestyle=linestyle_map.get(str(m_val), "-"),
                            label=f"m={m_val}",
                        )
                        panel_vals.extend(y.tolist())
                        plotted_any = True

                    if not plotted_any:
                        plt.close(fig)
                        continue

                    ax.set_title(
                        f"{gid} | d={d}, s0={s0}, er={er} | barrier_{barrier}\n"
                        f"{display_variant_label(variant)} | {METRIC_LABEL.get(metric, metric)} | per-m across series"
                    )
                    ax.set_xlabel("series")
                    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                    ax.grid(True, alpha=0.3)
                    ax.set_xticks(xtick_pos)
                    ax.set_xticklabels(xtick_labels, rotation=0)
                    autoscale_with_pad(ax, panel_vals)
                    place_legend_outside(fig, ax)
                    out_base = out_dir / f"{gid}_barrier{barrier}_{variant}_{metric}_per_series_per_m"
                    saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                    plt.close(fig)
    return saved


def save_per_series_mean_std_plots(
    df_summary: pd.DataFrame,
    metrics: Sequence[str],
    variants: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    annotate: bool,
    dpi: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    gids = sorted(df_summary["gid"].dropna().unique().tolist(), key=gid_sort_key)
    barriers = sorted(df_summary["barrier"].astype(str).dropna().unique().tolist())
    marker_map, linestyle_map = build_style_maps(barriers)

    for gid in gids:
        sub_gid = df_summary[df_summary["gid"] == gid].copy()
        if sub_gid.empty:
            continue
        d = int(sub_gid["d"].iloc[0])
        s0 = int(sub_gid["s0"].iloc[0])
        er = int(sub_gid["er"].iloc[0])

        series_ticks = sorted(sub_gid[["series_label", "series_sort_key"]].drop_duplicates().values.tolist(), key=lambda x: (float(x[1]), str(x[0])))
        xtick_labels = [str(x[0]) for x in series_ticks]
        xtick_pos = np.arange(len(series_ticks), dtype=float)
        series_to_x = {str(label): float(i) for i, (label, _sortkey) in enumerate(series_ticks)}

        for variant in variants:
            for metric in metrics:
                mean_col = f"{metric}_mean"
                std_col = f"{metric}_std"
                if mean_col not in sub_gid.columns or std_col not in sub_gid.columns:
                    continue

                fig, ax = plt.subplots(figsize=(10.4, 6.2))
                plotted_any = False
                panel_vals: List[float] = []

                for barrier in barriers:
                    sm = sub_gid[(sub_gid["variant"] == variant) & (sub_gid["barrier"] == barrier)].copy()
                    if sm.empty:
                        continue
                    sm = sm.sort_values(["series_sort_key", "series_label"])
                    x = sm["series_label"].map(series_to_x).to_numpy(dtype=float)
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
                        marker=marker_map.get(str(barrier), "o"),
                        linestyle=linestyle_map.get(str(barrier), "-"),
                        capsize=3,
                        label=f"barrier_{barrier}",
                    )
                    panel_vals.extend((y - e).tolist())
                    panel_vals.extend((y + e).tolist())
                    plotted_any = True
                    if annotate:
                        annotate_points_smart(ax, x, y, fmt="{:.2f}", fontsize=8)

                if not plotted_any:
                    plt.close(fig)
                    continue

                ax.set_title(
                    f"{gid} | d={d}, s0={s0}, er={er}\n"
                    f"{display_variant_label(variant)} | {METRIC_LABEL.get(metric, metric)} | mean ± std over m across series"
                )
                ax.set_xlabel("series")
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.grid(True, alpha=0.3)
                ax.set_xticks(xtick_pos)
                ax.set_xticklabels(xtick_labels, rotation=0)
                autoscale_with_pad(ax, panel_vals)
                place_legend_outside(fig, ax)
                out_base = out_dir / f"{gid}_{variant}_{metric}_per_series_mean_std"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)
    return saved


def save_by_er_across_d_mean_std_plots(
    df_summary: pd.DataFrame,
    metrics: Sequence[str],
    variants: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    annotate: bool,
    dpi: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    ers = sorted(pd.to_numeric(df_summary["er"], errors="coerce").dropna().astype(int).unique().tolist())
    barriers = sorted(df_summary["barrier"].astype(str).dropna().unique().tolist())
    series_order_df = df_summary[["series_label", "series_sort_key"]].drop_duplicates().sort_values(["series_sort_key", "series_label"])
    series_keys = series_order_df["series_label"].astype(str).tolist()
    marker_map, linestyle_map = build_style_maps(series_keys)

    for er in ers:
        sub_er = df_summary[df_summary["er"] == er].copy()
        if sub_er.empty:
            continue
        d_ticks = sorted(pd.to_numeric(sub_er["d"], errors="coerce").dropna().astype(int).unique().tolist())

        for barrier in barriers:
            sub_barrier = sub_er[sub_er["barrier"] == barrier].copy()
            if sub_barrier.empty:
                continue

            for variant in variants:
                for metric in metrics:
                    mean_col = f"{metric}_mean"
                    std_col = f"{metric}_std"
                    if mean_col not in sub_barrier.columns or std_col not in sub_barrier.columns:
                        continue

                    fig, ax = plt.subplots(figsize=(10.8, 6.4))
                    plotted_any = False
                    panel_vals: List[float] = []

                    for series_label in series_keys:
                        sm = sub_barrier[(sub_barrier["variant"] == variant) & (sub_barrier["series_label"] == series_label)].copy()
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
                            marker=marker_map.get(str(series_label), "o"),
                            linestyle=linestyle_map.get(str(series_label), "-"),
                            capsize=3,
                            label=str(series_label),
                        )
                        panel_vals.extend((y - e).tolist())
                        panel_vals.extend((y + e).tolist())
                        plotted_any = True
                        if annotate:
                            annotate_points_smart(ax, x, y, fmt="{:.2f}", fontsize=8)

                    if not plotted_any:
                        plt.close(fig)
                        continue

                    ax.set_title(
                        f"ER={er} | barrier_{barrier}\n"
                        f"{display_variant_label(variant)} | {METRIC_LABEL.get(metric, metric)} | mean ± std over m across d"
                    )
                    ax.set_xlabel("d")
                    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                    ax.grid(True, alpha=0.3)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    ax.set_xticks(d_ticks)
                    autoscale_with_pad(ax, panel_vals)
                    place_legend_outside(fig, ax)
                    out_base = out_dir / f"ER{er}_barrier{barrier}_{variant}_{metric}_across_d"
                    saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                    plt.close(fig)
    return saved


def print_data_summary(df_long: pd.DataFrame) -> None:
    eprint("\n[INFO] detected series data:")
    key_metrics = ["shd_structural", "shd_directed_edgewise", "f1", "f1_dir"]
    series = (
        df_long[["series_label", "series_sort_key"]]
        .drop_duplicates()
        .sort_values(["series_sort_key", "series_label"])
    )
    variants = sorted(df_long["variant"].astype(str).dropna().unique().tolist()) if "variant" in df_long.columns else []
    barriers = sorted(df_long["barrier"].astype(str).dropna().unique().tolist()) if "barrier" in df_long.columns else []
    gids = sorted(df_long["gid"].astype(str).dropna().unique().tolist(), key=gid_sort_key)
    metric_hits = []
    for metric in key_metrics:
        if metric in df_long.columns and pd.to_numeric(df_long[metric], errors="coerce").notna().any():
            metric_hits.append(metric)
    eprint(f"  - groups   : {gids}")
    eprint(f"  - series   : {series['series_label'].astype(str).tolist()}")
    eprint(f"  - barriers : {barriers}")
    eprint(f"  - variants : {variants}")
    eprint(f"  - metrics  : {metric_hits}")
    eprint(f"  - rows     : {len(df_long)}")
    eprint("")


# =========================
# Source collection
# =========================
def collect_source_specs(args: argparse.Namespace) -> List[SourceSpec]:
    specs: List[SourceSpec] = []

    # Default NEW v2 mode: use the four explicit result roots from this experiment.
    # Legacy/base-root mode is still available via --base-root.
    if args.base_root is None:
        for label, root, source_kind, order_value, sort_key in DEFAULT_NEWV2_SERIES:
            if bool(args.skip_no_order) and source_kind == "no_order":
                continue
            specs.append(
                SourceSpec(
                    label=label,
                    root=root,
                    source_kind=source_kind,
                    order_value=order_value,
                    sort_key=sort_key,
                )
            )
    else:
        if not bool(args.skip_no_order):
            specs.append(
                SourceSpec(
                    label="order=0 (no_order)",
                    root=args.base_root / DEFAULT_NO_ORDER_DIRNAME,
                    source_kind="no_order",
                    order_value=0.0,
                    sort_key=0.0,
                )
            )

        for order_value in parse_float_list(args.orders):
            specs.append(
                SourceSpec(
                    label=format_order_legend_label(order_value),
                    root=args.base_root / f"order={order_value:g}",
                    source_kind="order",
                    order_value=float(order_value),
                    sort_key=float(order_value),
                )
            )

    if not bool(args.no_default_extra_series):
        for i, (label, path) in enumerate(DEFAULT_EXTRA_SERIES, start=1):
            specs.append(
                SourceSpec(
                    label=label,
                    root=Path(path),
                    source_kind="extra",
                    order_value=None,
                    sort_key=1000.0 + i,
                )
            )

    for i, spec in enumerate(args.extra_series or [], start=1):
        label, path = parse_labeled_path_spec(spec)
        specs.append(
            SourceSpec(
                label=label,
                root=path,
                source_kind="extra",
                order_value=None,
                sort_key=2000.0 + i,
            )
        )

    dedup: List[SourceSpec] = []
    seen = set()
    for spec in specs:
        key = (str(spec.root.resolve()) if spec.root.exists() else str(spec.root), spec.label, spec.source_kind)
        if key in seen:
            continue
        dedup.append(spec)
        seen.add(key)
    return dedup


# =========================
# Main
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot gaussian_linear results for OUR method under different order values.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT, help="Optional base directory containing no_order and order=... subdirectories. If omitted, use the NEW v2 explicit result roots.")
    parser.add_argument("--orders", type=str, default=DEFAULT_ORDERS, help="Comma-separated order values for --base-root mode, e.g. 0.3,0.6,0.9")
    parser.add_argument("--skip-no-order", action="store_true", help="Do not include no_order as order=0")
    parser.add_argument("--barriers", type=str, default=",".join(DEFAULT_BARRIERS), help="Comma-separated barriers: A or A,G")
    parser.add_argument("--metrics", type=str, default=DEFAULT_METRICS)
    parser.add_argument("--variants", type=str, default=DEFAULT_VARIANTS, help="Comma-separated display variants to try: main,topk")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--fig-formats", type=str, default=DEFAULT_FIG_FORMATS)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--no-annotate", action="store_true", help="Do not annotate mean±std points")
    parser.add_argument("--no-default-extra-series", action="store_true", help="Disable built-in extra series")
    parser.add_argument("--extra-series", action="append", default=None, help='Repeatable. Format: "LEGEND NAME=/path/to/result_root"')
    args = parser.parse_args()

    barriers = [x.upper() for x in parse_str_list(args.barriers)]
    requested_metrics = parse_metrics_csv(args.metrics)
    requested_variants = parse_str_list(args.variants)
    fig_formats = parse_fig_formats(args.fig_formats)
    annotate = not bool(args.no_annotate)

    bad_barriers = [x for x in barriers if x not in {"A", "G"}]
    if bad_barriers:
        raise ValueError(f"Unsupported barriers: {bad_barriers}. Use A or G.")

    specs = collect_source_specs(args)
    if not specs:
        raise RuntimeError("No source specs found.")

    dfs: List[pd.DataFrame] = []
    for spec in specs:
        eprint(f"[INFO] loading {spec.label} | kind={spec.source_kind} | root={spec.root}")
        df_src = load_source_outputs(spec=spec, barriers=barriers)
        if df_src.empty:
            eprint(f"[WARN] no readable outputs found for {spec.label}")
            continue
        dfs.append(df_src)

    if not dfs:
        raise RuntimeError("No readable outputs found in any source root.")

    df_long = pd.concat(dfs, ignore_index=True)
    df_long = apply_ours_variant_policy(df_long)
    df_long = df_long.sort_values(["er", "d", "s0", "series_sort_key", "m", "barrier", "variant"]).reset_index(drop=True)

    available_metrics = infer_available_metrics(df_long, requested_metrics)
    available_variants = infer_available_variants(df_long, requested_variants)

    if not available_metrics:
        raise RuntimeError(f"No requested metrics found. Columns={list(df_long.columns)}")
    if not available_variants:
        raise RuntimeError(f"No requested variants found. Existing variants={df_long['variant'].dropna().unique().tolist()}")

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    # Paper figures only: one figure per (ER, barrier, variant, metric).
    # This matches the desired output, e.g. ER2_barrierA_topk_shd_directed_edgewise_across_d.pdf:
    # x-axis=d, lines=all methods/series, y=mean +/- std over m.
    out_by_er = out_root / "by_er_across_d_mean_std"
    out_tables = out_root / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    # Keep CSV tables for checking/reproducibility, but do not generate debug figures.
    df_long.to_csv(out_tables / "per_m_metrics_long.csv", index=False)

    summary_metric_union = available_metrics
    df_summary = build_order_mean_std(df_long, summary_metric_union)
    df_summary.to_csv(out_tables / "series_mean_std.csv", index=False)

    print_data_summary(df_long)

    n_by_er = save_by_er_across_d_mean_std_plots(
        df_summary=df_summary,
        metrics=available_metrics,
        variants=available_variants,
        out_dir=out_by_er,
        fig_formats=fig_formats,
        annotate=annotate,
        dpi=int(args.dpi),
    )

    print(f"[DONE] series used           : {df_summary[['series_label','series_sort_key']].drop_duplicates().sort_values(['series_sort_key','series_label'])['series_label'].tolist()}")
    print(f"[DONE] barriers used         : {sorted(df_long['barrier'].dropna().unique().tolist())}")
    print(f"[DONE] display variants used : {available_variants}")
    print(f"[DONE] plot metrics          : {available_metrics}")
    print(f"[DONE] saved by-er figures   : {n_by_er}")
    print(f"[DONE] figures dir           : {out_by_er}")
    print(f"[DONE] tables dir            : {out_tables}")

if __name__ == "__main__":
    main()
