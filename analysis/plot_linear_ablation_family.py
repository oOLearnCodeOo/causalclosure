#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot and tabulate Gaussian-linear clean cue-free WG/closure-family ablations.

Default series:
  b = bounded WG backbone
  s = bounded WG + SMNC-cycle
  u = bounded WG + unnormalized closure
  l = legacy WG + unnormalized closure

Outputs:
  <out-root>/by_er_across_d_mean_std/*.pdf
  <out-root>/tables/per_m_metrics_long.csv
  <out-root>/tables/series_mean_std.csv
  <out-root>/tables/tables.tex

Main figure behavior:
  - one figure per (ER, barrier, variant, metric)
  - x-axis = d
  - one line per method
  - mean ± std over m
  - annotations only for best/worst at each d
  - smaller numeric value label is below; larger numeric value label is above

LaTeX table behavior:
  - default table env is table[htbp], not table*
  - no extra closing brace in captions
  - compact d=100 summary tables and across-d tables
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
DEFAULT_SERIES = [
    # (
    #     "bounded WG backbone",
    #     Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_newv2_cov32e8_mu10_to_03_no_cycle_no_order")
    #     / "policy_cov_03_no_cycle__mode=none__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=0__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final",
    #     0.0,
    # ),
    (
        "bounded WG + SMNC-cycle",
        Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_newv2_cov32e8_mu10_01_to_03_03")
        / "policy_cov_03_03__mode=none__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=0__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=smnc_final",
        1.0,
    ),
    (
        "bounded WG + unnormalized closure",
        Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_bwg_unnorm_cycle")
        / "policy_cov_03_03__mode=none__incmp=0__barrier=A__mu=adaptive__muord=0__mucyc=adaptive__lr=0.005__gamma=1__tau=0.1__stau=0.1__hard=0__hidden=na__wb=5__z=-5__covth=3.2e+08__backend=stable_gemm__cyhead=unnorm",
        2.0,
    ),
    # (
    #     "legacy WG + unnormalized closure",
    #     Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_linear_output/mu_init=10_mu_cycle=1/no_order"),
    #     3.0,
    # ),
]

DEFAULT_BARRIERS = "A"
DEFAULT_OUT_ROOT = Path("plots_linear_ablation_family")
DEFAULT_METRICS = "shd_directed_edgewise,f1_dir,shd_structural,f1"
DEFAULT_VARIANTS = "topk,main"
DEFAULT_FIG_FORMATS = "pdf"

VARIANT_CANONICAL_MAP = {
    "raw": "raw",
    "threshold": "raw",
    "processed": "processed",
    "postprocessed": "processed",
    "topk": "topk",
}

COMPARE_VARIANT_ORDER = ["topk", "main"]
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

LATEX_METRIC_LABEL = {
    "shd_structural": r"SHD $\downarrow$",
    "shd_directed_edgewise": r"dSHD $\downarrow$",
    "f1": r"F1 $\uparrow$",
    "f1_dir": r"F1-dir $\uparrow$",
}

LATEX_VARIANT_LABEL = {
    "main": r"MAIN",
    "topk": r"TOPK",
}

LATEX_METHOD_LABEL = {
    "bounded WG backbone": r"bounded WG backbone",
    "bounded WG + SMNC-cycle": r"bounded WG + SMNC-cycle",
    "bounded WG + unnormalized closure": r"bounded WG + unnormalized closure",
    "legacy WG + unnormalized closure": r"legacy WG + unnormalized closure",
}

SERIES_ABBR = {
    "bounded WG backbone": "b",
    "bounded WG + SMNC-cycle": "s",
    "bounded WG + unnormalized closure": "u",
    "legacy WG + unnormalized closure": "l",
}

GROUP_PATTERNS = [
    re.compile(r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$"),
    re.compile(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)_result$"),
]
M_DIR_PATTERN = re.compile(r"^m=(?P<m>\d+)$")

MARKERS = ["o", "s", "^", "D", "x", "v", "P", "*", "<", ">", "h", "8"]
LINESTYLES = ["-", "--", "-.", ":"]


@dataclass
class SourceSpec:
    label: str
    root: Path
    sort_key: float


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def parse_csv(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def parse_fig_formats(s: str) -> List[str]:
    allowed = {"pdf", "png", "svg", "eps"}
    out = [x.strip().lower() for x in str(s).split(",") if x.strip()]
    if not out:
        out = ["pdf"]
    bad = [x for x in out if x not in allowed]
    if bad:
        raise ValueError(f"Unsupported fig format(s): {bad}. Allowed: {sorted(allowed)}")
    return out


def parse_labeled_path_spec(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f'Extra series must be "LABEL=PATH", got: {spec}')
    label, path = spec.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise ValueError(f"Bad extra series spec: {spec}")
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
    m = re.match(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)$", str(gid))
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
            out[str(k)] = vv
    return out


def _extract_meta_scalar(mapping: Dict[str, Any], key: str) -> Optional[int]:
    if key not in mapping:
        return None
    vv = _safe_scalar_float(mapping[key])
    return int(vv) if vv is not None else None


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
        "metrics_threshold": "raw",
        "metrics_processed": "processed",
        "metrics_postprocessed": "processed",
        "metrics_topk": "topk",
    }
    for src_key, variant in alias_map.items():
        block = mapping.get(src_key)
        if isinstance(block, dict):
            norm = _normalize_metric_block(block)
            if norm:
                blocks[variant] = {**blocks.get(variant, {}), **norm}

    # Flat keys like topk_shd_directed_edgewise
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
        plain: Dict[str, float] = {}
        skip = {"d", "s0", "er", "m", "dataset_path", "group", "gid", "variant", "method"}
        for k, v in mapping.items():
            if str(k) in skip:
                continue
            vv = _safe_scalar_float(v)
            if vv is not None:
                plain[str(k)] = vv
        if plain:
            blocks["raw"] = plain

    return meta, blocks


def _load_json_payload(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as exc:
        eprint(f"[WARN] failed to read JSON: {path} ({exc})")
        return None
    if not isinstance(obj, dict):
        return None
    return _extract_variant_blocks_from_mapping(obj)


def _load_pt_payload(path: Path):
    try:
        import torch
        obj = torch.load(path, map_location="cpu")
    except Exception as exc:
        eprint(f"[WARN] failed to read PT: {path} ({exc})")
        return None
    if not isinstance(obj, dict):
        return None
    return _extract_variant_blocks_from_mapping(obj)


def _load_npz_payload(path: Path):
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


def _load_any_payload(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _load_json_payload(path)
    if suffix == ".pt":
        return _load_pt_payload(path)
    if suffix == ".npz":
        return _load_npz_payload(path)
    return None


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
    dirs = [p for p in root.rglob("*_result") if p.is_dir() and parse_group_name(p.name) is not None]
    return sorted(set(dirs), key=lambda p: (gid_sort_key(canonical_gid(*parse_group_name(p.name))), str(p)))


def _infer_m_from_path(path: Path, default: int = 0) -> int:
    for parent in [path.parent, *path.parents]:
        m = M_DIR_PATTERN.match(parent.name)
        if m:
            return int(m["m"])
    return int(default)


def _infer_barrier_from_path(path: Path, requested_barriers: Sequence[str]) -> str:
    for parent in [path.parent, *path.parents]:
        low = parent.name.lower()
        if low == "barrier_a":
            return "A"
        if low == "barrier_g":
            return "G"
    return str(requested_barriers[0]).upper() if requested_barriers else "A"


def _candidate_result_files_under_group(group_dir: Path) -> List[Path]:
    suffixes = {".json", ".pt", ".npz"}
    skip_name_tokens = {"adj", "graph", "x", "data", "dataset", "samples", "theta", "true", "noise"}
    candidates: List[Path] = []
    for p in group_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in suffixes:
            continue
        low = p.name.lower()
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
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    barrier_set = {str(b).upper() for b in barriers}

    eprint(f"[INFO] {spec.label}: found {len(group_dirs)} group dirs")

    for group_dir in group_dirs:
        parsed = parse_group_name(group_dir.name)
        if parsed is None:
            continue
        d_dir, s0_dir, er_dir = parsed

        for file_path in _candidate_result_files_under_group(group_dir):
            barrier = _infer_barrier_from_path(file_path, barriers)
            if barrier not in barrier_set:
                continue

            payload = _load_any_payload(file_path)
            if payload is None:
                continue

            meta, blocks = payload
            if not blocks:
                continue

            d = int(meta.get("d", d_dir))
            s0 = int(meta.get("s0", s0_dir))
            er = int(meta.get("er", er_dir))
            m = int(meta.get("m", _infer_m_from_path(file_path, default=0)))

            base = {
                "series_label": spec.label,
                "series_sort_key": float(spec.sort_key),
                "barrier": barrier,
                "group": group_dir.name,
                "gid": canonical_gid(d, s0, er),
                "d": d,
                "s0": s0,
                "er": er,
                "m": m,
                "source_path": str(file_path),
            }

            for variant, block in blocks.items():
                row = dict(base)
                row["variant_original"] = variant
                row.update(block)
                rows.append(row)

    if not rows:
        eprint(f"[WARN] no metric rows parsed for {spec.label}: {root}")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    for col in ["d", "s0", "er", "m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["series_sort_key"] = pd.to_numeric(df["series_sort_key"], errors="coerce").astype(float)
    return df.sort_values(["er", "d", "s0", "series_sort_key", "m", "barrier", "variant_original"]).reset_index(drop=True)


def _duplicate_variant_rows(df: pd.DataFrame, src_variant: str, dst_variant: str) -> pd.DataFrame:
    if df.empty or "variant_original" not in df.columns:
        return df
    src = df["variant_original"].astype(str).str.lower() == src_variant.lower()
    dst = df["variant_original"].astype(str).str.lower() == dst_variant.lower()
    if not src.any() or dst.any():
        return df
    dup = df.loc[src].copy()
    dup["variant_original"] = dst_variant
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
        mask = current.isna() & vals.notna()
        if mask.any():
            out.loc[mask, target] = vals.loc[mask]
            current = pd.to_numeric(out[target], errors="coerce")
    return out


def harmonize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out = _fill_metric_from_candidates(out, "shd_structural", ["shd_structural", "shd", "structural_shd", "skeleton_shd", "undirected_shd"])
    out = _fill_metric_from_candidates(out, "shd_directed_edgewise", ["shd_directed_edgewise", "dshd", "directed_shd", "edgewise_shd", "shd_dir", "fdr_shd"])
    out = _fill_metric_from_candidates(out, "f1", ["f1", "f1_score", "f1_structural", "f1_undirected"])
    out = _fill_metric_from_candidates(out, "f1_dir", ["f1_dir", "f1_directed", "directed_f1", "f1_orientation", "f1_oriented"])
    return out


def apply_variant_policy(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["variant_original"] = out.get("variant_original", "raw")
    out["variant_original"] = out["variant_original"].map(lambda x: canonicalize_variant_name(x) or str(x).lower())
    out = _duplicate_variant_rows(out, "processed", "raw")

    def _display_variant(v: str) -> Optional[str]:
        v = str(v).lower()
        if v in {"raw", "processed"}:
            return "main"
        if v == "topk":
            return "topk"
        return None

    out["variant"] = out["variant_original"].map(_display_variant)
    out = out[out["variant"].notna()].copy()

    priority = {"raw": 0, "processed": 1, "topk": 0}
    out["_variant_priority"] = out["variant_original"].map(lambda x: priority.get(str(x), 9))
    key = [c for c in ["gid", "d", "s0", "er", "series_label", "m", "barrier", "variant"] if c in out.columns]
    out = out.sort_values(key + ["_variant_priority"]).drop_duplicates(subset=key, keep="first")
    out = out.drop(columns=["_variant_priority"])
    out = harmonize_metric_columns(out)
    return out.reset_index(drop=True)


def infer_available_metrics(df: pd.DataFrame, requested: Sequence[str]) -> List[str]:
    return [m for m in requested if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any()]


def infer_available_variants(df: pd.DataFrame, requested: Sequence[str]) -> List[str]:
    vals = [str(v) for v in df.get("variant", pd.Series(dtype=str)).dropna().unique().tolist()]
    preferred = [v for v in requested if v in vals]
    others = [v for v in COMPARE_VARIANT_ORDER if v not in preferred and v in vals]
    return preferred + others if (preferred or others) else sorted(vals)


def build_mean_std(df_long: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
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


def build_style_maps(keys: Sequence[Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
    marker_map: Dict[str, str] = {}
    linestyle_map: Dict[str, str] = {}
    for idx, key in enumerate([str(x) for x in keys]):
        marker_map[key] = MARKERS[idx % len(MARKERS)]
        linestyle_map[key] = LINESTYLES[(idx // len(MARKERS)) % len(LINESTYLES)]
    return marker_map, linestyle_map


def metric_lower_is_better(metric: str) -> bool:
    return str(metric).lower() not in {"f1", "f1_dir"}


def metric_decimal_places(metric: str) -> int:
    return 2 if str(metric).lower() in {"f1", "f1_dir"} else 1


def series_abbr(label: Any) -> str:
    return SERIES_ABBR.get(str(label), str(label))


def fmt_metric_value(value: float, metric: str) -> str:
    return f"{float(value):.{metric_decimal_places(metric)}f}"


def collect_tied_abbrs(items: Sequence[Tuple[str, float]], target: float) -> List[str]:
    out: List[str] = []
    for label, value in items:
        if np.isfinite(value) and np.isclose(float(value), float(target), atol=1e-12, rtol=1e-9):
            out.append(series_abbr(label))
    return out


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


def annotate_best_worst_by_d(ax: plt.Axes, values_by_d: Dict[float, List[Tuple[str, float]]], metric: str, fontsize: int = 8) -> None:
    """Annotate best/worst at each d.

    Numeric placement:
      smaller value -> below
      larger value  -> above
    """
    ymin, ymax = ax.get_ylim()
    yspan = max(float(ymax - ymin), 1e-8)
    offset = 0.035 * yspan
    lower_is_better = metric_lower_is_better(metric)

    for x in sorted(values_by_d.keys()):
        items = [(label, float(value)) for label, value in values_by_d[x] if np.isfinite(value)]
        if not items:
            continue
        vals = np.asarray([v for _label, v in items], dtype=float)

        best_value = float(np.min(vals)) if lower_is_better else float(np.max(vals))
        worst_value = float(np.max(vals)) if lower_is_better else float(np.min(vals))

        best_text = f"{','.join(collect_tied_abbrs(items, best_value))}: {fmt_metric_value(best_value, metric)}"
        worst_text = f"{','.join(collect_tied_abbrs(items, worst_value))}: {fmt_metric_value(worst_value, metric)}"

        if np.isclose(best_value, worst_value, atol=1e-12, rtol=1e-9):
            ax.text(
                x, best_value + offset, best_text,
                fontsize=fontsize, ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.78, edgecolor="none"),
                zorder=20,
            )
            continue

        low_value = min(best_value, worst_value)
        high_value = max(best_value, worst_value)
        low_text = best_text if np.isclose(best_value, low_value, atol=1e-12, rtol=1e-9) else worst_text
        high_text = best_text if np.isclose(best_value, high_value, atol=1e-12, rtol=1e-9) else worst_text

        ax.text(
            x, low_value - offset, low_text,
            fontsize=fontsize, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.78, edgecolor="none"),
            zorder=20,
        )
        ax.text(
            x, high_value + offset, high_text,
            fontsize=fontsize, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.78, edgecolor="none"),
            zorder=20,
        )


def place_legend_outside(fig: plt.Figure, ax: plt.Axes, right_frac: float = 0.78) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, borderaxespad=0.0)
        fig.tight_layout(rect=[0.0, 0.0, right_frac, 1.0])
    else:
        fig.tight_layout()


def save_figure_in_formats(fig: plt.Figure, out_base: Path, fig_formats: Sequence[str], dpi: int) -> int:
    n = 0
    for fmt in fig_formats:
        out_path = out_base.with_suffix(f".{fmt}")
        kwargs = {"bbox_inches": "tight"}
        if fmt == "png":
            kwargs["dpi"] = dpi
        fig.savefig(out_path, **kwargs)
        n += 1
    return n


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
    series_order = df_summary[["series_label", "series_sort_key"]].drop_duplicates().sort_values(["series_sort_key", "series_label"])
    series_keys = series_order["series_label"].astype(str).tolist()
    marker_map, linestyle_map = build_style_maps(series_keys)

    for er in ers:
        sub_er = df_summary[df_summary["er"] == er].copy()
        if sub_er.empty:
            continue
        d_ticks = sorted(pd.to_numeric(sub_er["d"], errors="coerce").dropna().astype(int).unique().tolist())

        for barrier in barriers:
            sub_barrier = sub_er[sub_er["barrier"].astype(str) == str(barrier)].copy()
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
                    values_by_d: Dict[float, List[Tuple[str, float]]] = {}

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
                            x, y, yerr=e,
                            marker=marker_map.get(str(series_label), "o"),
                            linestyle=linestyle_map.get(str(series_label), "-"),
                            capsize=3,
                            label=str(series_label),
                        )
                        for xv, yv in zip(x, y):
                            values_by_d.setdefault(float(xv), []).append((str(series_label), float(yv)))
                        panel_vals.extend((y - e).tolist())
                        panel_vals.extend((y + e).tolist())
                        plotted_any = True

                    if not plotted_any:
                        plt.close(fig)
                        continue

                    ax.set_title(
                        f"ER={er} | barrier_{barrier}\n"
                        f"{COMPARE_VARIANT_LABEL.get(variant, variant.upper())} | {METRIC_LABEL.get(metric, metric)} | mean ± std over m across d"
                    )
                    ax.set_xlabel("d")
                    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                    ax.grid(True, alpha=0.3)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    ax.set_xticks(d_ticks)
                    autoscale_with_pad(ax, panel_vals)
                    if annotate:
                        annotate_best_worst_by_d(ax, values_by_d, metric=metric, fontsize=8)
                    place_legend_outside(fig, ax)
                    out_base = out_dir / f"ER{er}_barrier{barrier}_{variant}_{metric}_across_d"
                    saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                    plt.close(fig)
    return saved


# =========================
# LaTeX table output
# =========================
def latex_escape_text(s: Any) -> str:
    raw = str(s)
    if raw in LATEX_METHOD_LABEL:
        return LATEX_METHOD_LABEL[raw]
    repl = {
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
    return "".join(repl.get(ch, ch) for ch in raw)


def latex_metric_label(metric: str) -> str:
    return LATEX_METRIC_LABEL.get(str(metric), latex_escape_text(metric))


def latex_variant_label(variant: str) -> str:
    return LATEX_VARIANT_LABEL.get(str(variant), latex_escape_text(str(variant).upper()))


def latex_label_token(s: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", str(s).strip().lower()).strip("_")
    return token or "x"


def latex_mean_std_cell(mean_val: Any, std_val: Any, metric: str) -> str:
    mean_f = _safe_scalar_float(mean_val)
    std_f = _safe_scalar_float(std_val)
    if mean_f is None:
        return "--"
    if std_f is None:
        std_f = 0.0
    nd = metric_decimal_places(metric)
    return rf"{mean_f:.{nd}f} $\pm$ {std_f:.{nd}f}"


def get_series_order(df_summary: pd.DataFrame) -> List[str]:
    if df_summary.empty:
        return []
    series_order = df_summary[["series_label", "series_sort_key"]].drop_duplicates().sort_values(["series_sort_key", "series_label"])
    return series_order["series_label"].astype(str).tolist()


def lookup_summary_cell(
    df_summary: pd.DataFrame,
    *,
    er: int,
    d: int,
    variant: str,
    metric: str,
    series_label: str,
    barrier: str,
) -> str:
    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"
    sub = df_summary[
        (pd.to_numeric(df_summary["er"], errors="coerce") == int(er))
        & (pd.to_numeric(df_summary["d"], errors="coerce") == int(d))
        & (df_summary["variant"].astype(str) == str(variant))
        & (df_summary["series_label"].astype(str) == str(series_label))
        & (df_summary["barrier"].astype(str) == str(barrier))
    ]
    if sub.empty or mean_col not in sub.columns:
        return "--"
    row = sub.iloc[0]
    return latex_mean_std_cell(row.get(mean_col), row.get(std_col), metric)


def begin_table_lines(table_env: str, placement: str) -> List[str]:
    env = str(table_env).strip()
    if env not in {"table", "table*"}:
        raise ValueError("--latex-table-env must be table or table*")
    return [rf"\begin{{{env}}}[{placement}]", r"    \centering"]


def end_table_line(table_env: str) -> str:
    env = str(table_env).strip()
    return rf"\end{{{env}}}"


def build_latex_summary_at_d(
    df_summary: pd.DataFrame,
    *,
    metric: str,
    variant: str,
    barrier: str,
    summary_d: int,
    table_env: str,
    placement: str,
) -> str:
    series_labels = get_series_order(df_summary)
    ers = sorted(pd.to_numeric(df_summary["er"], errors="coerce").dropna().astype(int).unique().tolist())
    if not series_labels or not ers:
        return ""

    lines: List[str] = begin_table_lines(table_env, placement)
    lines.append(r"    \footnotesize")
    lines.append(r"    \setlength{\tabcolsep}{4pt}")
    caption = (
        f"Clean cue-free closure-family ablation at \\(d={summary_d}\\) under {latex_variant_label(variant)}. "
        f"Entries are {latex_metric_label(metric)} reported as mean \\(\\pm\\) std over datasets. "
        "No off-diagonal relation BCE or hard reverse-edge exclusion is used."
    )
    lines.append("    \\caption{" + caption + "}")
    lines.append(rf"    \label{{tab:linear_wg_closure_ablation_{latex_label_token(variant)}_{latex_label_token(metric)}_d{summary_d}}}")
    colspec = "l" + "c" * len(ers)
    lines.append(r"    \resizebox{\linewidth}{!}{%")
    lines.append(rf"    \begin{{tabular}}{{{colspec}}}")
    lines.append(r"        \toprule")
    lines.append("        Method" + "".join([rf" & ER={er}" for er in ers]) + r" \\")
    lines.append(r"        \midrule")
    for series in series_labels:
        cells = [latex_escape_text(series)]
        for er in ers:
            cells.append(
                lookup_summary_cell(
                    df_summary,
                    er=er,
                    d=summary_d,
                    variant=variant,
                    metric=metric,
                    series_label=series,
                    barrier=barrier,
                )
            )
        lines.append("        " + " & ".join(cells) + r" \\")
    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}}")
    lines.append(end_table_line(table_env))
    return "\n".join(lines)


def build_latex_by_er_table(
    df_summary: pd.DataFrame,
    *,
    metric: str,
    variant: str,
    barrier: str,
    er: int,
    table_env: str,
    placement: str,
) -> str:
    series_labels = get_series_order(df_summary)
    sub_er = df_summary[
        (pd.to_numeric(df_summary["er"], errors="coerce") == int(er))
        & (df_summary["variant"].astype(str) == str(variant))
        & (df_summary["barrier"].astype(str) == str(barrier))
    ].copy()
    d_values = sorted(pd.to_numeric(sub_er["d"], errors="coerce").dropna().astype(int).unique().tolist())
    if not series_labels or not d_values:
        return ""

    lines: List[str] = begin_table_lines(table_env, placement)
    lines.append(r"    \scriptsize")
    lines.append(r"    \setlength{\tabcolsep}{3pt}")
    caption = (
        f"Across-\\(d\\) clean cue-free ablation for ER={er} under {latex_variant_label(variant)}. "
        f"Entries are {latex_metric_label(metric)} reported as mean \\(\\pm\\) std over datasets."
    )
    lines.append("    \\caption{" + caption + "}")
    lines.append(rf"    \label{{tab:linear_wg_closure_ablation_er{er}_{latex_label_token(variant)}_{latex_label_token(metric)}}}")
    colspec = "c" + "c" * len(series_labels)
    lines.append(r"    \resizebox{\linewidth}{!}{%")
    lines.append(rf"    \begin{{tabular}}{{{colspec}}}")
    lines.append(r"        \toprule")
    lines.append(r"        \(d\)" + "".join([f" & {latex_escape_text(s)}" for s in series_labels]) + r" \\")
    lines.append(r"        \midrule")
    for d in d_values:
        cells = [str(d)]
        for series in series_labels:
            cells.append(
                lookup_summary_cell(
                    df_summary,
                    er=er,
                    d=d,
                    variant=variant,
                    metric=metric,
                    series_label=series,
                    barrier=barrier,
                )
            )
        lines.append("        " + " & ".join(cells) + r" \\")
    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}}")
    lines.append(end_table_line(table_env))
    return "\n".join(lines)


def write_latex_tables(
    df_summary: pd.DataFrame,
    *,
    metrics: Sequence[str],
    variants: Sequence[str],
    out_dir: Path,
    summary_d: int,
    barrier: str,
    table_env: str,
    placement: str,
    full_across_d: bool,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tables.tex"

    available_metrics = [m for m in metrics if f"{m}_mean" in df_summary.columns]
    available_variants = [v for v in variants if (df_summary["variant"].astype(str) == str(v)).any()]
    available_barriers = sorted(df_summary["barrier"].astype(str).dropna().unique().tolist())
    chosen_barrier = str(barrier).upper()
    if chosen_barrier not in available_barriers and available_barriers:
        chosen_barrier = available_barriers[0]

    parts: List[str] = []
    parts.append("% Auto-generated by plot_linear_ablation_family_clean.py")
    parts.append("% Requires: \\usepackage{booktabs}, \\usepackage{graphicx}")
    parts.append("")
    parts.append(r"\subsection{Clean cue-free ablation tables}")
    parts.append(r"\label{app:clean-family-ablation-tables}")
    parts.append("")
    parts.append(
        "The following tables report the clean cue-free closure-family ablation. "
        "All variants use no off-diagonal relation BCE and no hard reverse-edge exclusion."
    )
    parts.append("")
    parts.append(r"\paragraph{Summary at fixed dimension.}")
    for variant in available_variants:
        for metric in available_metrics:
            table = build_latex_summary_at_d(
                df_summary,
                metric=metric,
                variant=variant,
                barrier=chosen_barrier,
                summary_d=int(summary_d),
                table_env=table_env,
                placement=placement,
            )
            if table:
                parts.append(table)
                parts.append("")

    if full_across_d:
        parts.append(r"\paragraph{Across-\(d\) tables.}")
        ers = sorted(pd.to_numeric(df_summary["er"], errors="coerce").dropna().astype(int).unique().tolist())
        for variant in available_variants:
            for metric in available_metrics:
                for er in ers:
                    table = build_latex_by_er_table(
                        df_summary,
                        metric=metric,
                        variant=variant,
                        barrier=chosen_barrier,
                        er=int(er),
                        table_env=table_env,
                        placement=placement,
                    )
                    if table:
                        parts.append(table)
                        parts.append("")

    tex = "\n".join(parts).rstrip() + "\n"
    # Safety guard: the previous bug was a literal double right brace in a caption.
    if "used.}}" in tex:
        raise RuntimeError("LaTeX caption guard failed: generated TeX contains 'used.}}'.")
    out_path.write_text(tex, encoding="utf-8")
    return out_path


def collect_source_specs(extra_series: Optional[Sequence[str]]) -> List[SourceSpec]:
    specs = [SourceSpec(label=label, root=root, sort_key=float(sort_key)) for label, root, sort_key in DEFAULT_SERIES]
    for idx, spec in enumerate(extra_series or [], start=1):
        label, path = parse_labeled_path_spec(spec)
        specs.append(SourceSpec(label=label, root=path, sort_key=1000.0 + idx))

    dedup: List[SourceSpec] = []
    seen = set()
    for spec in specs:
        key = (str(spec.root), spec.label)
        if key in seen:
            continue
        dedup.append(spec)
        seen.add(key)
    return dedup


def print_data_summary(df_long: pd.DataFrame) -> None:
    eprint("\n[INFO] detected data:")
    series = df_long[["series_label", "series_sort_key"]].drop_duplicates().sort_values(["series_sort_key", "series_label"])
    eprint(f"  - series   : {series['series_label'].astype(str).tolist()}")
    eprint(f"  - variants : {sorted(df_long['variant'].astype(str).dropna().unique().tolist())}")
    eprint(f"  - barriers : {sorted(df_long['barrier'].astype(str).dropna().unique().tolist())}")
    eprint(f"  - rows     : {len(df_long)}")
    eprint("")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot and tabulate Gaussian-linear clean cue-free WG/closure-family ablations.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--barriers", type=str, default=DEFAULT_BARRIERS, help="Comma-separated barriers, e.g. A or A,G.")
    parser.add_argument("--metrics", type=str, default=DEFAULT_METRICS, help="Comma-separated metrics.")
    parser.add_argument("--variants", type=str, default=DEFAULT_VARIANTS, help="Comma-separated variants: topk,main.")
    parser.add_argument("--max-d", type=int, default=None, help="Keep only rows with d <= max_d.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--fig-formats", type=str, default=DEFAULT_FIG_FORMATS)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--no-annotate", action="store_true", help="Do not annotate best/worst labels at each d.")
    parser.add_argument("--extra-series", action="append", default=None, help='Optional extra series: "LABEL=/path/to/root".')

    # LaTeX table controls.
    parser.add_argument("--no-tex-tables", action="store_true", help="Do not write tables.tex.")
    parser.add_argument("--table-summary-d", type=int, default=100, help="Dimension used for compact summary tables.")
    parser.add_argument("--latex-table-env", choices=["table", "table*"], default="table", help="LaTeX floating environment for generated tables.")
    parser.add_argument("--latex-placement", type=str, default="htbp", help="LaTeX placement spec, e.g. htbp or t.")
    parser.add_argument("--no-full-across-d-tables", action="store_true", help="Only write fixed-d summary tables, not across-d tables.")

    args = parser.parse_args()

    barriers = [x.upper() for x in parse_csv(args.barriers)]
    bad = [x for x in barriers if x not in {"A", "G"}]
    if bad:
        raise ValueError(f"Unsupported barriers: {bad}. Use A or G.")

    requested_metrics = parse_csv(args.metrics)
    requested_variants = parse_csv(args.variants)
    fig_formats = parse_fig_formats(args.fig_formats)

    specs = collect_source_specs(args.extra_series)

    dfs: List[pd.DataFrame] = []
    for spec in specs:
        eprint(f"[INFO] loading {spec.label} | root={spec.root}")
        df_src = load_source_outputs(spec, barriers)
        if df_src.empty:
            eprint(f"[WARN] no readable outputs found for {spec.label}")
            continue
        dfs.append(df_src)

    if not dfs:
        raise RuntimeError("No readable outputs found in any source root.")

    df_long = pd.concat(dfs, ignore_index=True)
    df_long = apply_variant_policy(df_long)
    df_long = df_long.sort_values(["er", "d", "s0", "series_sort_key", "m", "barrier", "variant"]).reset_index(drop=True)

    if args.max_d is not None:
        max_d = int(args.max_d)
        before = len(df_long)
        df_long = df_long[pd.to_numeric(df_long["d"], errors="coerce") <= max_d].copy().reset_index(drop=True)
        eprint(f"[INFO] applied --max-d {max_d}: kept {len(df_long)}/{before} rows")
        if df_long.empty:
            raise RuntimeError(f"No rows remain after applying --max-d {max_d}.")

    available_metrics = infer_available_metrics(df_long, requested_metrics)
    available_variants = infer_available_variants(df_long, requested_variants)
    if not available_metrics:
        raise RuntimeError(f"No requested metrics found. Columns={list(df_long.columns)}")
    if not available_variants:
        raise RuntimeError(f"No requested variants found. Existing variants={df_long['variant'].dropna().unique().tolist()}")

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    out_figs = out_root / "by_er_across_d_mean_std"
    out_tables = out_root / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    df_long.to_csv(out_tables / "per_m_metrics_long.csv", index=False)
    df_summary = build_mean_std(df_long, available_metrics)
    df_summary.to_csv(out_tables / "series_mean_std.csv", index=False)

    tex_path = None
    if not bool(args.no_tex_tables):
        tex_path = write_latex_tables(
            df_summary,
            metrics=available_metrics,
            variants=available_variants,
            out_dir=out_tables,
            summary_d=int(args.table_summary_d),
            barrier=barriers[0] if barriers else "A",
            table_env=str(args.latex_table_env),
            placement=str(args.latex_placement),
            full_across_d=not bool(args.no_full_across_d_tables),
        )

    print_data_summary(df_long)

    n_figs = save_by_er_across_d_mean_std_plots(
        df_summary=df_summary,
        metrics=available_metrics,
        variants=available_variants,
        out_dir=out_figs,
        fig_formats=fig_formats,
        annotate=not bool(args.no_annotate),
        dpi=int(args.dpi),
    )

    print(f"[DONE] series used           : {df_summary[['series_label','series_sort_key']].drop_duplicates().sort_values(['series_sort_key','series_label'])['series_label'].tolist()}")
    print(f"[DONE] barriers used         : {sorted(df_long['barrier'].dropna().unique().tolist())}")
    print(f"[DONE] display variants used : {available_variants}")
    print(f"[DONE] plot metrics          : {available_metrics}")
    print(f"[DONE] saved by-er figures   : {n_figs}")
    print(f"[DONE] figures dir           : {out_figs}")
    print(f"[DONE] tables dir            : {out_tables}")
    print(f"[DONE] max d filter          : {args.max_d if args.max_d is not None else 'none'}")
    if tex_path is not None:
        print(f"[DONE] latex tables          : {tex_path}")


if __name__ == "__main__":
    main()
