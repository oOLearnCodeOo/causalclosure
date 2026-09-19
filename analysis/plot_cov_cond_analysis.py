#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cov-condition-number focused plots for gaussian_linear experiments.

What this script is for
-----------------------
This is a lighter companion to plot_gaussian_linear.py. It keeps the same
loading logic and default paths, but focuses on the question:

    When does muinit=1, mucycle=10 become better than muinit=10, mucycle=1?

In particular, it treats each (d, s0, er, m) as one dataset instance and uses
its cov_cond as the x-axis. It then writes:

1) cov_cond_points.csv
   One row per (method, gid, variant, m), including cov_cond and metrics.

2) pairwise_delta.csv
   One row per (gid, variant, m) for the chosen pair of methods, including
   delta metrics. By default:
       delta = metric(muinit=1,mucycle=10) - metric(muinit=10,mucycle=1)
   For SHD-like metrics, delta < 0 means muinit=1,mucycle=10 is better.
   For F1-like metrics, delta > 0 means muinit=1,mucycle=10 is better.

3) Plots under plots_gaussian_cov_cond/
   - case_plots/: per-group SHD vs cov_cond curves for selected methods
   - delta_scatter/: per-ER scatter of delta vs cov_cond, colored by d
   - delta_binned/: per-ER binned mean-delta vs cov_cond
   - winrate_heatmap/: heatmap of fraction of cases where method A wins

Recommended reading of the plots
--------------------------------
- case_plots: useful as case studies.
- delta_scatter: best for seeing transition regions.
- delta_binned: best for summarizing trend with less noise.
- winrate_heatmap: best for a concise "phase diagram" style summary.

Notes
-----
- In your experiments s0 is usually determined by ER and d, so s0 is not really
  an independent axis. This script therefore uses ER for faceting and d for
  point color.
- By default it only loads barrier_A and ignores barrier_G.
- DAGMA can be included as a reference in the case plots, but pairwise delta
  plots focus on the two chosen hyperparameter methods.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


OURS_ROOT = Path(
    "/scratch/sfeng51/slurm_files/gaussian_linear_classical_slurm/gaussian_linear_output"
)
DAGMA_ROOT = Path(
    "/scratch/sfeng51/uncertainty_proj/dagma/gaussian_linear_dagma_output/noorder"
)
DEFAULT_OUT_ROOT = Path("plots_gaussian_cov_cond")
VARIANTS = ["raw", "topk"]
GROUP_PATTERNS = [
    re.compile(r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$"),
    re.compile(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)_result$"),
]
M_DIR_PATTERN = re.compile(r"^m=(?P<m>\d+)$")
EXP_PATTERN = re.compile(r"^mu_init=(?P<mu_init>[^_]+)_mu_cycle=(?P<mu_cycle>.+)$")
DAGMA_PER_NPZ = re.compile(r"^result_m=(?P<m>\d+)_gaussian_linear_noorder\.npz$")
DAGMA_ALLM_NPZ = re.compile(r"^results_allm_(?P<num_m>\d+)m_gaussian_linear_noorder\.npz$")
MODE_ORDER = {"no_order": 0, "order": 1}

SHD_LIKE_METRICS = {"shd_structural", "shd_directed_edgewise"}
HIGHER_IS_BETTER_METRICS = {"f1", "f1_dir"}
DEFAULT_METRICS = ["shd_structural", "shd_directed_edgewise", "f1", "f1_dir"]

METRIC_LABEL = {
    "shd_structural": "SHD (structural)",
    "shd_directed_edgewise": "dSHD (directed edge-wise)",
    "f1": "F1",
    "f1_dir": "Directed F1",
}


@dataclass(frozen=True)
class ExperimentSpec:
    exp_dir: Path
    exp_name: str
    mu_init_text: str
    mu_cycle_text: str
    mode: str
    mode_root: Path


def parse_csv(s: str) -> List[str]:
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


def _maybe_float(x: str) -> Tuple[int, float | str]:
    try:
        return (0, float(x))
    except Exception:
        return (1, str(x))


def gid_sort_key(gid: str) -> Tuple[int, int, int]:
    m = re.match(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)$", gid)
    if not m:
        return (10**9, 10**9, 10**9)
    return int(m["d"]), int(m["s0"]), int(m["er"])


def canonical_gid(d: int, s0: int, er: int) -> str:
    return f"d{int(d)}_s{int(s0):03d}_er{int(er)}"


def parse_group_name(name: str) -> Optional[Tuple[int, int, int]]:
    for pat in GROUP_PATTERNS:
        m = pat.match(name)
        if m:
            return int(m["d"]), int(m["s0"]), int(m["er"])
    return None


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


def _normalize_metric_block(block: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in block.items():
        vv = _safe_scalar_float(v)
        if vv is not None:
            out[k] = vv
    return out


def discover_experiments(root: Path) -> List[ExperimentSpec]:
    if not root.exists():
        raise FileNotFoundError(f"Ours root not found: {root}")

    exps: List[ExperimentSpec] = []

    direct_modes = []
    for mode in ["no_order", "order"]:
        mode_root = root / mode
        if mode_root.is_dir():
            direct_modes.append(
                ExperimentSpec(
                    exp_dir=root,
                    exp_name=root.name,
                    mu_init_text="NA",
                    mu_cycle_text="NA",
                    mode=mode,
                    mode_root=mode_root,
                )
            )
    if direct_modes:
        exps.extend(direct_modes)
    else:
        for exp_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
            mm = EXP_PATTERN.match(exp_dir.name)
            if mm is None:
                continue
            mu_init_text = mm["mu_init"]
            mu_cycle_text = mm["mu_cycle"]
            for mode in ["no_order", "order"]:
                mode_root = exp_dir / mode
                if mode_root.is_dir():
                    exps.append(
                        ExperimentSpec(
                            exp_dir=exp_dir,
                            exp_name=exp_dir.name,
                            mu_init_text=mu_init_text,
                            mu_cycle_text=mu_cycle_text,
                            mode=mode,
                            mode_root=mode_root,
                        )
                    )

    exps.sort(
        key=lambda e: (
            _maybe_float(e.mu_init_text),
            _maybe_float(e.mu_cycle_text),
            MODE_ORDER.get(e.mode, 99),
            e.exp_name,
        )
    )
    return exps


def mode_short(mode: str) -> str:
    return "noorder" if mode == "no_order" else "order"


def build_method_label(exp: ExperimentSpec, barrier_name: str = "barrier_A", include_barrier_g: bool = False) -> str:
    base = f"ours-{mode_short(exp.mode)}-muinit{exp.mu_init_text}-mucycle{exp.mu_cycle_text}"
    if include_barrier_g:
        suffix = "A" if barrier_name == "barrier_A" else "G"
        return f"{base}-{suffix}"
    return base


def style_for_method(method: str) -> Tuple[str, str]:
    mm = re.match(
        r"^ours-(?P<mode>noorder|order)-muinit(?P<mu_init>.+)-mucycle(?P<mu_cycle>.+?)(?:-(?P<barrier>[AG]))?$",
        method,
    )
    if method == "DAGMA":
        return "^", "-"
    if mm:
        marker = "o" if mm["mode"] == "noorder" else "s"
        linestyle = "--" if mm.group("barrier") == "G" else "-"
        return marker, linestyle
    return "o", "-"


def load_ours_payload(metrics_path: Path, result_pt_path: Path) -> Optional[Dict[str, Any]]:
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    if result_pt_path.exists():
        import torch
        obj = torch.load(result_pt_path, map_location="cpu")
        raw = obj.get("metrics_raw") or obj.get("raw") or {}
        topk = obj.get("metrics_topk") or obj.get("topk") or {}
        return {
            "d": obj.get("d"),
            "s0": obj.get("s0"),
            "er": obj.get("er"),
            "m": obj.get("m"),
            "dataset_path": obj.get("dataset_path"),
            "cov_cond": obj.get("cov_cond"),
            "raw": raw,
            "topk": topk,
        }
    return None


def load_ours_all_experiments(root: Path, include_barrier_g: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    specs = discover_experiments(root)
    if not specs:
        return pd.DataFrame(), []

    barrier_names = ["barrier_A"] + (["barrier_G"] if include_barrier_g else [])
    rows: List[Dict[str, Any]] = []
    method_order: List[str] = []

    for exp in specs:
        for barrier_name in barrier_names:
            method_name = build_method_label(exp, barrier_name, include_barrier_g)
            if method_name not in method_order:
                method_order.append(method_name)

        for group_dir in sorted([p for p in exp.mode_root.iterdir() if p.is_dir()]):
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
                for barrier_name in barrier_names:
                    bdir = m_dir / barrier_name
                    if not bdir.exists():
                        continue
                    payload = load_ours_payload(bdir / "metrics.json", bdir / "result.pt")
                    if payload is None:
                        continue
                    d = int(payload.get("d", d_dir))
                    s0 = int(payload.get("s0", s0_dir))
                    er = int(payload.get("er", er_dir))
                    m = int(payload.get("m", m_from_dir))
                    cov_cond = _safe_scalar_float(payload.get("cov_cond"))
                    method_name = build_method_label(exp, barrier_name, include_barrier_g)
                    base = {
                        "method": method_name,
                        "exp_name": exp.exp_name,
                        "mode": exp.mode,
                        "mu_init_text": exp.mu_init_text,
                        "mu_cycle_text": exp.mu_cycle_text,
                        "group": group_dir.name,
                        "gid": canonical_gid(d, s0, er),
                        "d": d,
                        "s0": s0,
                        "er": er,
                        "m": m,
                        "cov_cond": cov_cond,
                        "dataset_path": payload.get("dataset_path"),
                        "group_dir": str(group_dir),
                        "m_dir": str(m_dir),
                        "barrier": barrier_name,
                    }
                    for variant in VARIANTS:
                        block = payload.get(variant, {})
                        if isinstance(block, dict):
                            row = dict(base)
                            row["variant"] = variant
                            row.update(_normalize_metric_block(block))
                            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(), []
    for col in ["d", "s0", "er", "m"]:
        df[col] = df[col].astype(int)
    df = df.sort_values(["er", "d", "s0", "m", "method", "variant"]).reset_index(drop=True)
    return df, method_order


def _load_dagma_from_allm_npz(group_dir: Path, allm_npz: Path, d_dir: int, s0_dir: int, er_dir: int) -> pd.DataFrame:
    z = np.load(allm_npz, allow_pickle=True)
    d = int(z["d"]) if "d" in z.files else d_dir
    s0 = int(z["s0"]) if "s0" in z.files else s0_dir
    er = int(z["er"]) if "er" in z.files else er_dir
    gid = canonical_gid(d, s0, er)

    arrays_by_variant_metric: Dict[Tuple[str, str], np.ndarray] = {}
    max_len = 0
    for variant in VARIANTS:
        prefix = f"{variant}_"
        for k in z.files:
            if k.startswith(prefix):
                metric = k[len(prefix):]
                arr = np.asarray(z[k], dtype=float).reshape(-1)
                arrays_by_variant_metric[(variant, metric)] = arr
                max_len = max(max_len, int(arr.shape[0]))
    if max_len == 0:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for m_idx in range(max_len):
        base = {
            "method": "DAGMA",
            "group": group_dir.name,
            "gid": gid,
            "d": d,
            "s0": s0,
            "er": er,
            "m": m_idx + 1,
            "group_dir": str(group_dir),
            "m_dir": None,
            "barrier": None,
            "cov_cond": np.nan,
            "dataset_path": None,
        }
        for variant in VARIANTS:
            row = dict(base)
            row["variant"] = variant
            found_any = False
            for (v, metric), arr in arrays_by_variant_metric.items():
                if v == variant and m_idx < len(arr):
                    val = _safe_scalar_float(arr[m_idx])
                    if val is not None:
                        row[metric] = val
                        found_any = True
            if found_any:
                rows.append(row)
    return pd.DataFrame(rows)


def _load_dagma_from_per_npz(group_dir: Path, d_dir: int, s0_dir: int, er_dir: int) -> pd.DataFrame:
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
        z = np.load(npz_path, allow_pickle=True)
        d = int(z["d"]) if "d" in z.files else d_dir
        s0 = int(z["s0"]) if "s0" in z.files else s0_dir
        er = int(z["er"]) if "er" in z.files else er_dir
        base = {
            "method": "DAGMA",
            "group": group_dir.name,
            "gid": canonical_gid(d, s0, er),
            "d": d,
            "s0": s0,
            "er": er,
            "m": int(z["m"]) if "m" in z.files else m_from_name,
            "group_dir": str(group_dir),
            "m_dir": None,
            "barrier": None,
            "cov_cond": np.nan,
            "dataset_path": None,
        }
        for variant in VARIANTS:
            row = dict(base)
            row["variant"] = variant
            block = {k[len(variant) + 1:]: z[k] for k in z.files if k.startswith(f"{variant}_")}
            row.update(_normalize_metric_block(block))
            rows.append(row)
    return pd.DataFrame(rows)


def load_dagma_linear_outputs(root: Path) -> pd.DataFrame:
    if not root.exists():
        return pd.DataFrame()
    dfs: List[pd.DataFrame] = []
    for group_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        parsed = parse_group_name(group_dir.name)
        if parsed is None:
            continue
        d_dir, s0_dir, er_dir = parsed
        allm_files = sorted(
            [p for p in group_dir.glob("results_allm_*m_gaussian_linear_noorder.npz") if p.is_file()],
            key=lambda p: int(DAGMA_ALLM_NPZ.match(p.name)["num_m"]) if DAGMA_ALLM_NPZ.match(p.name) else -1,
            reverse=True,
        )
        df_group = _load_dagma_from_allm_npz(group_dir, allm_files[0], d_dir, s0_dir, er_dir) if allm_files else pd.DataFrame()
        if df_group.empty:
            df_group = _load_dagma_from_per_npz(group_dir, d_dir, s0_dir, er_dir)
        if not df_group.empty:
            dfs.append(df_group)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    for col in ["d", "s0", "er", "m"]:
        df[col] = df[col].astype(int)
    return df.sort_values(["er", "d", "s0", "m", "method", "variant"]).reset_index(drop=True)


def _resolve_cov_cond_for_all_methods(df_long: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df_long.copy()
    if "cov_cond" not in df.columns:
        df["cov_cond"] = np.nan

    base_cov = df[["gid", "d", "s0", "er", "m", "dataset_path", "cov_cond"]].drop_duplicates().copy()
    cov_stats = (
        base_cov.groupby(["gid", "m"], as_index=False)
        .agg(
            cov_cond=("cov_cond", "median"),
            d=("d", "first"),
            s0=("s0", "first"),
            er=("er", "first"),
            dataset_path=("dataset_path", "first"),
        )
    )

    df = df.drop(columns=["cov_cond"], errors="ignore").merge(
        cov_stats[["gid", "m", "cov_cond"]], on=["gid", "m"], how="left"
    )
    df["log10_cov_cond"] = np.where(
        pd.to_numeric(df["cov_cond"], errors="coerce") > 0.0,
        np.log10(pd.to_numeric(df["cov_cond"], errors="coerce")),
        np.nan,
    )

    cov_stats["log10_cov_cond"] = np.where(
        pd.to_numeric(cov_stats["cov_cond"], errors="coerce") > 0.0,
        np.log10(pd.to_numeric(cov_stats["cov_cond"], errors="coerce")),
        np.nan,
    )
    cov_stats = cov_stats.sort_values(["er", "d", "s0", "m"]).reset_index(drop=True)
    return df, cov_stats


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


def autoscale_with_pad(ax, values: Sequence[float], pad_frac: float = 0.08) -> None:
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
    ax.set_ylim(ymin, ymax)


def build_case_method_list(methods_available: Sequence[str], compare_a: str, compare_b: str, include_dagma: bool) -> List[str]:
    out: List[str] = []
    for m in [compare_a, compare_b]:
        if m in methods_available and m not in out:
            out.append(m)
    if include_dagma and "DAGMA" in methods_available:
        out.append("DAGMA")
    return out


def available_metrics(df: pd.DataFrame, requested: Sequence[str]) -> List[str]:
    return [m for m in requested if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any()]


def build_pairwise_delta(
    df_long: pd.DataFrame,
    compare_a: str,
    compare_b: str,
    metrics: Sequence[str],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    df_use = df_long[df_long["method"].isin([compare_a, compare_b])].copy()
    if df_use.empty:
        return pd.DataFrame()

    keys = ["gid", "variant", "m"]
    meta_cols = ["d", "s0", "er", "cov_cond", "log10_cov_cond", "dataset_path"]
    pivot = (
        df_use[keys + ["method"] + meta_cols + list(metrics)]
        .sort_values(keys + ["method"])
        .drop_duplicates(subset=keys + ["method"], keep="first")
    )

    meta = (
        pivot[keys + meta_cols]
        .groupby(keys, as_index=False)
        .agg(
            d=("d", "first"),
            s0=("s0", "first"),
            er=("er", "first"),
            cov_cond=("cov_cond", "first"),
            log10_cov_cond=("log10_cov_cond", "first"),
            dataset_path=("dataset_path", "first"),
        )
    )

    wide = pivot.pivot(index=keys, columns="method", values=list(metrics))
    if wide.empty:
        return pd.DataFrame()

    wide.columns = [f"{metric}__{method}" for metric, method in wide.columns]
    wide = wide.reset_index()
    out = meta.merge(wide, on=keys, how="inner")

    need_cols = []
    for metric in metrics:
        ca = f"{metric}__{compare_a}"
        cb = f"{metric}__{compare_b}"
        need_cols.extend([ca, cb])
    keep = np.ones(len(out), dtype=bool)
    for c in need_cols:
        keep &= pd.to_numeric(out[c], errors="coerce").notna().to_numpy()
    out = out.loc[keep].copy()
    if out.empty:
        return pd.DataFrame()

    out["compare_a"] = compare_a
    out["compare_b"] = compare_b

    for metric in metrics:
        a_col = f"{metric}__{compare_a}"
        b_col = f"{metric}__{compare_b}"
        delta_col = f"delta_{metric}"
        out[delta_col] = pd.to_numeric(out[a_col], errors="coerce") - pd.to_numeric(out[b_col], errors="coerce")
        if metric in SHD_LIKE_METRICS:
            out[f"winner_{metric}"] = np.where(out[delta_col] < 0, compare_a, np.where(out[delta_col] > 0, compare_b, "tie"))
            out[f"a_better_{metric}"] = out[delta_col] < 0
        elif metric in HIGHER_IS_BETTER_METRICS:
            out[f"winner_{metric}"] = np.where(out[delta_col] > 0, compare_a, np.where(out[delta_col] < 0, compare_b, "tie"))
            out[f"a_better_{metric}"] = out[delta_col] > 0
        else:
            out[f"winner_{metric}"] = np.where(out[delta_col] < 0, compare_a, np.where(out[delta_col] > 0, compare_b, "tie"))
            out[f"a_better_{metric}"] = out[delta_col] < 0

    return out.sort_values(["er", "d", "s0", "variant", "m"]).reset_index(drop=True)


def save_case_plots(
    df_long: pd.DataFrame,
    metrics: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    methods_for_case: Sequence[str],
    dpi: int = 220,
    annotate_m: bool = True,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    gids = sorted(df_long["gid"].dropna().unique().tolist(), key=gid_sort_key)
    for gid in gids:
        sub_gid = df_long[(df_long["gid"] == gid) & (df_long["method"].isin(methods_for_case))].copy()
        sub_gid["cov_cond"] = pd.to_numeric(sub_gid["cov_cond"], errors="coerce")
        sub_gid["log10_cov_cond"] = pd.to_numeric(sub_gid["log10_cov_cond"], errors="coerce")
        sub_gid = sub_gid[np.isfinite(sub_gid["log10_cov_cond"])].copy()
        if sub_gid.empty:
            continue
        d = int(sub_gid["d"].iloc[0])
        s0 = int(sub_gid["s0"].iloc[0])
        er = int(sub_gid["er"].iloc[0])

        for variant in VARIANTS:
            sub_v = sub_gid[sub_gid["variant"] == variant].copy()
            if sub_v.empty:
                continue
            for metric in metrics:
                if metric not in sub_v.columns:
                    continue
                fig, ax = plt.subplots(figsize=(10.8, 5.8))
                panel_vals: List[float] = []
                plotted_any = False
                for method in methods_for_case:
                    sm = sub_v[sub_v["method"] == method].copy()
                    if sm.empty:
                        continue
                    sm[metric] = pd.to_numeric(sm[metric], errors="coerce")
                    sm = sm[np.isfinite(sm[metric])].sort_values("log10_cov_cond")
                    if sm.empty:
                        continue
                    marker, linestyle = style_for_method(str(method))
                    ax.plot(sm["log10_cov_cond"], sm[metric], marker=marker, linestyle=linestyle, label=str(method))
                    panel_vals.extend(sm[metric].tolist())
                    plotted_any = True
                    if annotate_m:
                        for _, rr in sm.iterrows():
                            ax.annotate(
                                f"m={int(rr['m'])}",
                                (float(rr["log10_cov_cond"]), float(rr[metric])),
                                textcoords="offset points",
                                xytext=(3, 4),
                                fontsize=7,
                            )
                if not plotted_any:
                    plt.close(fig)
                    continue
                ax.set_title(
                    f"{gid} | d={d}, s0={s0}, er={er}\n{variant.upper()} | {METRIC_LABEL.get(metric, metric)} vs log10(cov_cond)"
                )
                ax.set_xlabel("log10(cov condition number)")
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.grid(True, alpha=0.3)
                autoscale_with_pad(ax, panel_vals)
                ax.legend(frameon=False, fontsize=8)
                fig.tight_layout()
                out_base = out_dir / f"{gid}_{variant}_{metric}_case"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)
    return saved


def save_delta_scatter_by_er(
    df_delta: pd.DataFrame,
    metrics: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    compare_a: str,
    compare_b: str,
    dpi: int = 220,
    annotate_m: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    er_values = sorted(df_delta["er"].dropna().astype(int).unique().tolist())
    if not er_values:
        return 0

    d_values = sorted(df_delta["d"].dropna().astype(int).unique().tolist())
    norm = Normalize(vmin=min(d_values), vmax=max(d_values)) if d_values else Normalize(vmin=0, vmax=1)
    cmap = plt.cm.viridis

    for er in er_values:
        sub_er = df_delta[df_delta["er"] == er].copy()
        for variant in VARIANTS:
            sub_v = sub_er[sub_er["variant"] == variant].copy()
            if sub_v.empty:
                continue
            for metric in metrics:
                delta_col = f"delta_{metric}"
                if delta_col not in sub_v.columns:
                    continue
                plot_df = sub_v[np.isfinite(pd.to_numeric(sub_v[delta_col], errors="coerce")) & np.isfinite(pd.to_numeric(sub_v["log10_cov_cond"], errors="coerce"))].copy()
                if plot_df.empty:
                    continue
                fig, ax = plt.subplots(figsize=(10.8, 5.8))
                sc = ax.scatter(
                    plot_df["log10_cov_cond"],
                    plot_df[delta_col],
                    c=plot_df["d"],
                    cmap=cmap,
                    norm=norm,
                    s=46,
                    alpha=0.9,
                    edgecolors="none",
                )
                ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
                if metric in SHD_LIKE_METRICS:
                    subtitle = f"delta = {compare_a} - {compare_b}; below 0 means {compare_a} is better"
                elif metric in HIGHER_IS_BETTER_METRICS:
                    subtitle = f"delta = {compare_a} - {compare_b}; above 0 means {compare_a} is better"
                else:
                    subtitle = f"delta = {compare_a} - {compare_b}"
                ax.set_title(f"ER={er} | {variant.upper()} | {METRIC_LABEL.get(metric, metric)} delta vs log10(cov_cond)\n{subtitle}")
                ax.set_xlabel("log10(cov condition number)")
                ax.set_ylabel(f"delta {METRIC_LABEL.get(metric, metric)}")
                ax.grid(True, alpha=0.3)
                autoscale_with_pad(ax, plot_df[delta_col].tolist())
                cbar = fig.colorbar(sc, ax=ax)
                cbar.set_label("d")
                if annotate_m:
                    for _, rr in plot_df.iterrows():
                        ax.annotate(
                            f"d={int(rr['d'])},m={int(rr['m'])}",
                            (float(rr["log10_cov_cond"]), float(rr[delta_col])),
                            textcoords="offset points",
                            xytext=(3, 4),
                            fontsize=7,
                        )
                fig.tight_layout()
                out_base = out_dir / f"ER{er}_{variant}_{metric}_delta_scatter"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)
    return saved


def _bin_centers(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[:-1] + edges[1:])


def save_delta_binned_by_er(
    df_delta: pd.DataFrame,
    metrics: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    compare_a: str,
    compare_b: str,
    bins: int = 8,
    dpi: int = 220,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    er_values = sorted(df_delta["er"].dropna().astype(int).unique().tolist())
    for er in er_values:
        sub_er = df_delta[df_delta["er"] == er].copy()
        for variant in VARIANTS:
            sub_v = sub_er[sub_er["variant"] == variant].copy()
            if sub_v.empty:
                continue
            for metric in metrics:
                delta_col = f"delta_{metric}"
                if delta_col not in sub_v.columns:
                    continue
                plot_df = sub_v[np.isfinite(pd.to_numeric(sub_v[delta_col], errors="coerce")) & np.isfinite(pd.to_numeric(sub_v["log10_cov_cond"], errors="coerce"))].copy()
                if plot_df.shape[0] < 3:
                    continue
                xs = plot_df["log10_cov_cond"].to_numpy(dtype=float)
                ys = plot_df[delta_col].to_numpy(dtype=float)
                if np.nanmax(xs) <= np.nanmin(xs):
                    continue
                edges = np.linspace(np.nanmin(xs), np.nanmax(xs), bins + 1)
                bin_id = np.digitize(xs, edges[1:-1], right=False)
                grp = pd.DataFrame({"bin_id": bin_id, "x": xs, "y": ys}).groupby("bin_id", as_index=False)
                stats = grp.agg(x_mean=("x", "mean"), y_mean=("y", "mean"), y_std=("y", "std"), n=("y", "size"))
                stats = stats[stats["n"] >= 1].copy()
                if stats.empty:
                    continue
                stats["y_std"] = stats["y_std"].fillna(0.0)
                fig, ax = plt.subplots(figsize=(10.8, 5.8))
                ax.errorbar(stats["x_mean"], stats["y_mean"], yerr=stats["y_std"], marker="o", linestyle="-", capsize=3)
                ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
                if metric in SHD_LIKE_METRICS:
                    subtitle = f"mean delta = {compare_a} - {compare_b}; below 0 means {compare_a} is better"
                elif metric in HIGHER_IS_BETTER_METRICS:
                    subtitle = f"mean delta = {compare_a} - {compare_b}; above 0 means {compare_a} is better"
                else:
                    subtitle = f"mean delta = {compare_a} - {compare_b}"
                ax.set_title(f"ER={er} | {variant.upper()} | binned delta vs log10(cov_cond)\n{subtitle}")
                ax.set_xlabel("log10(cov condition number)")
                ax.set_ylabel(f"mean delta {METRIC_LABEL.get(metric, metric)}")
                ax.grid(True, alpha=0.3)
                autoscale_with_pad(ax, (stats["y_mean"] - stats["y_std"]).tolist() + (stats["y_mean"] + stats["y_std"]).tolist())
                fig.tight_layout()
                out_base = out_dir / f"ER{er}_{variant}_{metric}_delta_binned"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)
    return saved


def build_winrate_table(
    df_delta: pd.DataFrame,
    metric: str,
    bins: int,
    compare_a: str,
) -> pd.DataFrame:
    delta_col = f"delta_{metric}"
    a_better_col = f"a_better_{metric}"
    sub = df_delta[np.isfinite(pd.to_numeric(df_delta[delta_col], errors="coerce")) & np.isfinite(pd.to_numeric(df_delta["log10_cov_cond"], errors="coerce"))].copy()
    if sub.empty:
        return pd.DataFrame()

    logx = sub["log10_cov_cond"].to_numpy(dtype=float)
    if np.nanmax(logx) <= np.nanmin(logx):
        return pd.DataFrame()

    edges = np.linspace(np.nanmin(logx), np.nanmax(logx), bins + 1)
    centers = _bin_centers(edges)
    sub["cov_bin"] = np.digitize(sub["log10_cov_cond"], edges[1:-1], right=False)

    grp = (
        sub.groupby(["er", "cov_bin"], as_index=False)
        .agg(
            n=(a_better_col, "size"),
            winrate=(a_better_col, "mean"),
        )
    )
    grp["bin_center"] = grp["cov_bin"].map({i: centers[i] for i in range(len(centers))})
    grp["compare_a"] = compare_a
    grp["metric"] = metric
    return grp.sort_values(["er", "cov_bin"]).reset_index(drop=True)


def save_winrate_heatmap(
    df_delta: pd.DataFrame,
    metric: str,
    out_dir: Path,
    fig_formats: Sequence[str],
    compare_a: str,
    bins: int = 8,
    dpi: int = 220,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    tbl = build_winrate_table(df_delta, metric, bins, compare_a)
    if tbl.empty:
        return 0

    mat = tbl.pivot(index="er", columns="cov_bin", values="winrate").sort_index()
    if mat.empty:
        return 0

    x_centers = tbl[["cov_bin", "bin_center"]].drop_duplicates().sort_values("cov_bin")
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    im = ax.imshow(mat.to_numpy(dtype=float), aspect="auto", origin="lower", vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels([str(int(v)) for v in mat.index.tolist()])
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels([f"{v:.2f}" for v in x_centers["bin_center"].tolist()], rotation=30, ha="right")
    ax.set_xlabel("binned log10(cov condition number)")
    ax.set_ylabel("ER")
    if metric in SHD_LIKE_METRICS:
        title = f"Win-rate heatmap for {compare_a} on {METRIC_LABEL.get(metric, metric)}\n(cell = fraction with lower SHD)"
    elif metric in HIGHER_IS_BETTER_METRICS:
        title = f"Win-rate heatmap for {compare_a} on {METRIC_LABEL.get(metric, metric)}\n(cell = fraction with higher score)"
    else:
        title = f"Win-rate heatmap for {compare_a} on {METRIC_LABEL.get(metric, metric)}"
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"fraction where {compare_a} wins")
    fig.tight_layout()
    out_base = out_dir / f"{metric}_winrate_heatmap"
    saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
    plt.close(fig)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Cov-condition-number focused plots for gaussian_linear experiments.")
    parser.add_argument("--ours-root", type=Path, default=OURS_ROOT)
    parser.add_argument("--dagma-root", type=Path, default=DAGMA_ROOT)
    parser.add_argument("--skip-dagma", action="store_true", help="Skip loading DAGMA.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--metrics", type=str, default=",".join(DEFAULT_METRICS))
    parser.add_argument("--fig-formats", type=str, default="pdf")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--include-barrier-g", action="store_true")

    parser.add_argument(
        "--compare-a",
        type=str,
        default="ours-noorder-muinit1-mucycle10",
        help="Primary method in pairwise comparison."
    )
    parser.add_argument(
        "--compare-b",
        type=str,
        default="ours-noorder-muinit10-mucycle1",
        help="Reference method in pairwise comparison."
    )
    parser.add_argument(
        "--case-include-dagma",
        action="store_true",
        help="Include DAGMA in case-study plots if available."
    )
    parser.add_argument(
        "--annotate-case-m",
        action="store_true",
        help="Annotate m on case-study plots."
    )
    parser.add_argument(
        "--annotate-delta-m",
        action="store_true",
        help="Annotate (d,m) on delta-scatter plots."
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=8,
        help="Number of bins for binned delta plots and heatmaps."
    )

    args = parser.parse_args()

    metrics = parse_csv(args.metrics)
    fig_formats = parse_fig_formats(args.fig_formats)

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    out_case = out_root / "case_plots"
    out_delta_scatter = out_root / "delta_scatter"
    out_delta_binned = out_root / "delta_binned"
    out_heat = out_root / "winrate_heatmap"

    df_ours, ours_method_order = load_ours_all_experiments(args.ours_root.resolve(), include_barrier_g=bool(args.include_barrier_g))
    dfs = []
    method_order = list(ours_method_order)
    if not df_ours.empty:
        dfs.append(df_ours)

    if not bool(args.skip_dagma):
        df_dagma = load_dagma_linear_outputs(args.dagma_root.resolve())
        if not df_dagma.empty:
            dfs.append(df_dagma)
            method_order.append("DAGMA")

    if not dfs:
        raise RuntimeError("No readable outputs found in any input root.")

    df_long = pd.concat(dfs, ignore_index=True)
    df_long, df_cov_lookup = _resolve_cov_cond_for_all_methods(df_long)
    method_order = [m for m in method_order if m in set(df_long["method"].astype(str).tolist())]
    df_long = df_long.sort_values(["er", "d", "s0", "m", "method", "variant"]).reset_index(drop=True)

    metrics = available_metrics(df_long, metrics)
    if not metrics:
        raise RuntimeError("None of the requested metrics are available.")

    compare_a = args.compare_a
    compare_b = args.compare_b
    if compare_a not in set(df_long["method"].astype(str).tolist()):
        raise RuntimeError(f"compare-a method not found: {compare_a}")
    if compare_b not in set(df_long["method"].astype(str).tolist()):
        raise RuntimeError(f"compare-b method not found: {compare_b}")

    df_long.to_csv(out_root / "cov_cond_points.csv", index=False)
    df_cov_lookup.to_csv(out_root / "cov_cond_dataset_lookup.csv", index=False)

    df_delta = build_pairwise_delta(df_long, compare_a=compare_a, compare_b=compare_b, metrics=metrics)
    if df_delta.empty:
        raise RuntimeError("Pairwise delta table is empty. Check compare-a / compare-b and metric availability.")
    df_delta.to_csv(out_root / "pairwise_delta.csv", index=False)

    case_methods = build_case_method_list(
        methods_available=method_order,
        compare_a=compare_a,
        compare_b=compare_b,
        include_dagma=bool(args.case_include_dagma),
    )

    n_case = save_case_plots(
        df_long=df_long,
        metrics=metrics,
        out_dir=out_case,
        fig_formats=fig_formats,
        methods_for_case=case_methods,
        dpi=int(args.dpi),
        annotate_m=bool(args.annotate_case_m),
    )
    n_delta_scatter = save_delta_scatter_by_er(
        df_delta=df_delta,
        metrics=metrics,
        out_dir=out_delta_scatter,
        fig_formats=fig_formats,
        compare_a=compare_a,
        compare_b=compare_b,
        dpi=int(args.dpi),
        annotate_m=bool(args.annotate_delta_m),
    )
    n_delta_binned = save_delta_binned_by_er(
        df_delta=df_delta,
        metrics=metrics,
        out_dir=out_delta_binned,
        fig_formats=fig_formats,
        compare_a=compare_a,
        compare_b=compare_b,
        bins=int(args.bins),
        dpi=int(args.dpi),
    )
    n_heat = 0
    for metric in metrics:
        n_heat += save_winrate_heatmap(
            df_delta=df_delta,
            metric=metric,
            out_dir=out_heat,
            fig_formats=fig_formats,
            compare_a=compare_a,
            bins=int(args.bins),
            dpi=int(args.dpi),
        )

    print("[DONE] cov_cond_points.csv       ", out_root / "cov_cond_points.csv")
    print("[DONE] cov_cond_lookup.csv       ", out_root / "cov_cond_dataset_lookup.csv")
    print("[DONE] pairwise_delta.csv        ", out_root / "pairwise_delta.csv")
    print("[DONE] case plot files           ", n_case)
    print("[DONE] delta scatter files       ", n_delta_scatter)
    print("[DONE] delta binned files        ", n_delta_binned)
    print("[DONE] winrate heatmap files     ", n_heat)
    print("[DONE] output root               ", out_root)


if __name__ == "__main__":
    main()
