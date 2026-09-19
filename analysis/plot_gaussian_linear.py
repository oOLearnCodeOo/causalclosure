#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot gaussian_linear results across all discovered hyperparameter experiments.

Main idea
---------
Scan a root like
    /.../gaussian_linear_output/
and automatically discover experiment folders such as
    mu_init=0.01_mu_cycle=10/
    mu_init=1_mu_cycle=10/
    mu_init=10_mu_cycle=0/
    mu_init=10_mu_cycle=1/

Each experiment may contain either or both of
    no_order/
    order/

For every existing mode, the script loads per-m metrics from
    <exp>/<mode>/d*_s0*_er*_result/m=*/barrier_A/metrics.json
or falls back to result.pt.

By default, barrier_G is ignored. If --include-barrier-g is set, barrier_G will
also be loaded and plotted.

Method labels are created automatically, e.g.
    ours-noorder-muinit10-mucycle1
    ours-order-muinit10-mucycle1
and, if barrier_G is enabled,
    ours-noorder-A-muinit10-mucycle1
    ours-noorder-G-muinit10-mucycle1

Legend is placed outside the figure.

The script also performs preflight checks before plotting and writes:
    - per_m_metrics_long.csv
    - group_mean_std.csv
    - table.tex
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


OURS_ROOT = Path(
    "/scratch/sfeng51/slurm_files/gaussian_linear_classical_slurm/gaussian_linear_output"
)
DAGMA_ROOT = Path(
    "/scratch/sfeng51/uncertainty_proj/dagma/gaussian_linear_dagma_output/noorder"
)
DEFAULT_OUT_ROOT = Path("plots_gaussian_linear")
DEFAULT_METRICS = "shd_structural,shd_directed_edgewise"
DEFAULT_LATEX_METRICS = "shd_structural,shd_directed_edgewise,f1,f1_dir"
DEFAULT_FIG_FORMATS = "pdf"
VARIANTS = ["raw", "topk"]
MODE_ORDER = {"no_order": 0, "order": 1}
BARRIER_ORDER = {"barrier_A": 0, "barrier_G": 1}
GROUP_PATTERNS = [
    re.compile(r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$"),
    re.compile(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)_result$"),
]
M_DIR_PATTERN = re.compile(r"^m=(?P<m>\d+)$")
EXP_PATTERN = re.compile(r"^mu_init=(?P<mu_init>[^_]+)_mu_cycle=(?P<mu_cycle>.+)$")
DAGMA_PER_NPZ = re.compile(r"^result_m=(?P<m>\d+)_gaussian_linear_noorder\.npz$")
DAGMA_ALLM_NPZ = re.compile(r"^results_allm_(?P<num_m>\d+)m_gaussian_linear_noorder\.npz$")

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


@dataclass(frozen=True)
class ExperimentSpec:
    exp_dir: Path
    exp_name: str
    mu_init_text: str
    mu_cycle_text: str
    mode: str
    mode_root: Path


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


def _normalize_metric_block(block: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in block.items():
        vv = _safe_scalar_float(v)
        if vv is not None:
            out[k] = vv
    return out


def _maybe_float(x: str) -> Tuple[int, float | str]:
    try:
        return (0, float(x))
    except Exception:
        return (1, str(x))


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


def build_method_label(exp: ExperimentSpec, barrier_name: str, include_barrier_g: bool) -> str:
    base = f"ours-{mode_short(exp.mode)}-muinit{exp.mu_init_text}-mucycle{exp.mu_cycle_text}"
    if include_barrier_g:
        suffix = "A" if barrier_name == "barrier_A" else "G"
        return f"{base}-{suffix}"
    return base


def method_style_key(method: str) -> Tuple[str, str, Optional[str]]:
    mm = re.match(
        r"^ours-(?P<mode>noorder|order)-muinit(?P<mu_init>.+)-mucycle(?P<mu_cycle>.+?)(?:-(?P<barrier>[AG]))?$",
        method,
    )
    if mm:
        return mm["mode"], f"mu_init={mm['mu_init']}_mu_cycle={mm['mu_cycle']}", mm.group("barrier")
    if method == "DAGMA":
        return ("dagma", "dagma", None)
    return ("other", method, None)


def style_for_method(method: str) -> Tuple[str, str]:
    mode, _, barrier = method_style_key(method)
    if method == "DAGMA":
        return "^", "-"
    if barrier == "G":
        linestyle = "--"
    else:
        linestyle = "-"
    marker = "o" if mode == "noorder" else "s"
    return marker, linestyle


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
                        "group_dir": str(group_dir),
                        "m_dir": str(m_dir),
                        "barrier": barrier_name,
                        "metrics_path": str(bdir / "metrics.json") if (bdir / "metrics.json").exists() else None,
                        "result_pt_path": str(bdir / "result.pt") if (bdir / "result.pt").exists() else None,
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
    df = df.sort_values(["d", "s0", "er", "m", "method", "variant"]).reset_index(drop=True)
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
            "metrics_path": str(allm_npz),
            "result_pt_path": None,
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
            "metrics_path": str(npz_path),
            "result_pt_path": str(group_dir / f"model_m={m_from_name}_gaussian_linear_noorder.pt"),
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
    return df.sort_values(["d", "s0", "er", "m", "method", "variant"]).reset_index(drop=True)


def infer_available_metrics(df: pd.DataFrame, requested_metrics: Sequence[str]) -> List[str]:
    return [m for m in requested_metrics if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any()]


def build_group_mean_std(df_long: pd.DataFrame, metrics: Sequence[str], method_order: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for key, sub in df_long.groupby(["method", "group", "gid", "d", "s0", "er", "variant"], sort=True, observed=False):
        row = dict(zip(["method", "group", "gid", "d", "s0", "er", "variant"], key))
        row["num_m"] = int(sub["m"].nunique())
        for metric in metrics:
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            row[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["method"] = pd.Categorical(out["method"], categories=list(method_order), ordered=True)
    out["variant"] = pd.Categorical(out["variant"], categories=VARIANTS, ordered=True)
    return out.sort_values(["er", "d", "s0", "method", "variant"]).reset_index(drop=True)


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
    if ymin >= 0:
        ymin = max(0.0, ymin)
    ax.set_ylim(ymin, ymax)


def annotate_points_smart(ax: plt.Axes, x_to_vals: Dict[float, List[Tuple[float, str]]], fmt: str = "{:.2f}", fontsize: int = 7) -> None:
    ymin, ymax = ax.get_ylim()
    yspan = max(ymax - ymin, 1e-8)
    base_step = 0.025 * yspan
    for x, items in x_to_vals.items():
        for rank, (y, _lab) in enumerate(sorted(items, key=lambda t: t[0])):
            if np.isfinite(y):
                ax.text(
                    x,
                    y + (rank + 1) * base_step,
                    fmt.format(y),
                    fontsize=fontsize,
                    ha="center",
                    va="bottom",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.65, edgecolor="none"),
                )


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


def _legend_ncol(n_items: int) -> int:
    if n_items <= 10:
        return 1
    if n_items <= 24:
        return 2
    return 3


def add_legend_outside(fig: plt.Figure, ax: plt.Axes) -> Tuple[float, float, float, float]:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return (0.0, 0.0, 1.0, 1.0)
    ncol = _legend_ncol(len(labels))
    ax.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        borderaxespad=0.0,
        ncol=ncol,
        fontsize=8,
    )
    right = 0.72 if ncol == 1 else (0.82 if ncol == 2 else 0.88)
    return (0.0, 0.0, right, 1.0)


def preflight_checks(df_long: pd.DataFrame, method_order: Sequence[str], requested_metrics: Sequence[str]) -> None:
    if df_long.empty:
        raise RuntimeError("No readable outputs found.")

    dup = df_long.duplicated(subset=["method", "gid", "variant", "m"], keep=False)
    if bool(dup.any()):
        bad = df_long.loc[dup, ["method", "gid", "variant", "m", "metrics_path", "result_pt_path"]]
        raise RuntimeError("Duplicate entries detected for (method, gid, variant, m).\n" + bad.to_string(index=False))

    for col in ["d", "s0", "er", "m"]:
        if df_long[col].isna().any():
            raise RuntimeError(f"Column {col} contains NaN.")

    grp_meta = df_long.groupby("gid")[["d", "s0", "er"]].nunique(dropna=False)
    bad_meta = grp_meta[(grp_meta["d"] > 1) | (grp_meta["s0"] > 1) | (grp_meta["er"] > 1)]
    if not bad_meta.empty:
        raise RuntimeError("Inconsistent gid metadata detected:\n" + bad_meta.to_string())

    available_methods = [m for m in method_order if m in set(df_long["method"].astype(str).tolist())]
    if not available_methods:
        raise RuntimeError("No valid methods remain after loading.")

    metrics_avail = infer_available_metrics(df_long, requested_metrics)
    if not metrics_avail:
        raise RuntimeError(f"No requested metrics found. Requested={list(requested_metrics)}")

    summary = (
        df_long.groupby(["method", "gid", "variant"], observed=False)["m"]
        .nunique()
        .reset_index(name="num_m")
        .sort_values(["gid", "method", "variant"])
    )
    print("[CHECK] methods loaded:", len(available_methods))
    for m in available_methods:
        print(f"  - {m}")
    print("[CHECK] groups loaded:", df_long["gid"].nunique())
    print("[CHECK] variants loaded:", sorted(df_long["variant"].astype(str).unique().tolist()))
    print("[CHECK] available metrics:", metrics_avail)
    print("[CHECK] num_m by method/group/variant:")
    print(summary.to_string(index=False))


def save_per_m_plots(
    df_long: pd.DataFrame,
    metrics: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    method_order: Sequence[str],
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
        m_ticks = sorted(sub["m"].unique().tolist())
        for variant in VARIANTS:
            for metric in metrics:
                fig, ax = plt.subplots(figsize=(10.8, 5.8))
                panel_vals: List[float] = []
                plotted_any = False
                for method in method_order:
                    sm = sub[(sub["method"] == method) & (sub["variant"] == variant)].copy()
                    if sm.empty or metric not in sm.columns:
                        continue
                    sm = sm.sort_values("m")
                    x = sm["m"].to_numpy(dtype=int)
                    y = pd.to_numeric(sm[metric], errors="coerce").to_numpy(dtype=float)
                    mask = np.isfinite(y)
                    x = x[mask]
                    y = y[mask]
                    if len(y) == 0:
                        continue
                    marker, linestyle = style_for_method(str(method))
                    ax.plot(x, y, marker=marker, linestyle=linestyle, label=str(method))
                    panel_vals.extend(y.tolist())
                    plotted_any = True
                if not plotted_any:
                    plt.close(fig)
                    continue
                ax.set_title(f"{gid} | d={d}, s0={s0}, er={er}\n{variant.upper()} | {METRIC_LABEL.get(metric, metric)} | per-m")
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.set_xlabel("m")
                ax.grid(True, alpha=0.3)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.set_xticks(m_ticks)
                autoscale_with_pad(ax, panel_vals)
                tight_rect = add_legend_outside(fig, ax)
                fig.tight_layout(rect=tight_rect)
                out_base = out_dir / f"{gid}_{variant}_{metric}_per_m"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)
    return saved


def save_mean_std_plots(
    df_summary: pd.DataFrame,
    metrics: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    method_order: Sequence[str],
    require_all_methods: bool = False,
    annotate: bool = False,
    dpi: int = 220,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    required_n = len(method_order)
    for er in sorted(df_summary["er"].dropna().astype(int).unique().tolist()):
        sub_er = df_summary[df_summary["er"] == er].copy()
        if require_all_methods:
            keep_ds = [
                int(d)
                for d in sorted(sub_er["d"].unique().tolist())
                if int(sub_er[sub_er["d"] == d]["method"].nunique()) >= required_n
            ]
            sub_er = sub_er[sub_er["d"].isin(keep_ds)].copy()
        if sub_er.empty:
            continue
        for variant in VARIANTS:
            for metric in metrics:
                fig, ax = plt.subplots(figsize=(10.8, 5.8))
                panel_vals: List[float] = []
                x_to_vals: Dict[float, List[Tuple[float, str]]] = {}
                plotted_any = False
                mean_col = f"{metric}_mean"
                std_col = f"{metric}_std"
                for method in method_order:
                    sm = sub_er[(sub_er["method"] == method) & (sub_er["variant"] == variant)].copy()
                    if sm.empty or mean_col not in sm.columns or std_col not in sm.columns:
                        continue
                    sm = sm.sort_values("d")
                    x = sm["d"].to_numpy(dtype=float)
                    y = pd.to_numeric(sm[mean_col], errors="coerce").to_numpy(dtype=float)
                    e = pd.to_numeric(sm[std_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    mask = np.isfinite(x) & np.isfinite(y)
                    x = x[mask]
                    y = y[mask]
                    e = e[mask]
                    if len(y) == 0:
                        continue
                    marker, linestyle = style_for_method(str(method))
                    ax.errorbar(x, y, yerr=e, marker=marker, linestyle=linestyle, capsize=3, label=str(method))
                    panel_vals.extend((y - e).tolist())
                    panel_vals.extend((y + e).tolist())
                    plotted_any = True
                    for xi, yi in zip(x.tolist(), y.tolist()):
                        x_to_vals.setdefault(float(xi), []).append((float(yi), str(method)))
                if not plotted_any:
                    plt.close(fig)
                    continue
                ax.set_title(f"ER={er} | {variant.upper()} | {METRIC_LABEL.get(metric, metric)}\nmean ± std over m")
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.set_xlabel("d")
                ax.grid(True, alpha=0.3)
                ax.set_xticks(sorted({int(d) for d in sub_er["d"].tolist()}))
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                autoscale_with_pad(ax, panel_vals)
                if annotate and x_to_vals:
                    annotate_points_smart(ax, x_to_vals, fmt="{:.2f}", fontsize=7)
                tight_rect = add_legend_outside(fig, ax)
                fig.tight_layout(rect=tight_rect)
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
    lines.extend([
        f"    \\begin{{tabular}}{{{column_format}}}",
        r"        \toprule",
        "        " + " & ".join(header_cols) + r" \\",
        r"        \midrule",
    ])
    lines.extend(body_lines if body_lines else [r"        -- \\"])
    lines.extend([r"        \bottomrule", r"    \end{tabular}"])
    if use_resizebox:
        lines.append(r"    }")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def write_latex_tables(
    df_summary: pd.DataFrame,
    latex_metrics: Sequence[str],
    out_tables_dir: Path,
    method_order: Sequence[str],
    tex_filename: str = "table.tex",
) -> Path:
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    df_src = build_latex_source_table(df_summary, latex_metrics)
    df_src.to_csv(out_tables_dir / "latex_source_table.csv", index=False)
    parts = [
        "% Auto-generated by plot_gaussian_linear.py",
        "% Require in LaTeX preamble: \\usepackage{booktabs}, \\usepackage{graphicx}",
        "",
    ]
    for er in sorted(df_src["er"].dropna().astype(int).unique().tolist()):
        parts.extend([f"% ==================== ER = {er} ====================", f"\\subsection*{{ER = {er}}}", ""])
        sub_er = df_src[df_src["er"] == er].copy()
        for variant in VARIANTS:
            sub = sub_er[sub_er["variant"] == variant].copy()
            if sub.empty:
                continue
            disp_rows = []
            for (d, s0), sg in sub.groupby(["d", "s0"], sort=True):
                row_out: Dict[str, Any] = {"d": int(d), "s0": int(s0)}
                for method in method_order:
                    sm = sg[sg["method"] == method]
                    if sm.empty:
                        for metric in latex_metrics:
                            row_out[f"{method}-{METRIC_LATEX_LABEL.get(metric, metric)}"] = "--"
                    else:
                        rr = sm.iloc[0]
                        for metric in latex_metrics:
                            row_out[f"{method}-{METRIC_LATEX_LABEL.get(metric, metric)}"] = rr.get(metric, "--")
                disp_rows.append(row_out)
            df_disp = pd.DataFrame(disp_rows).sort_values(["d", "s0"]).reset_index(drop=True)
            caption = f"Gaussian linear comparison for ER={er}, variant={variant.upper()}. Each entry is mean $\\pm$ std over $m$."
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot gaussian_linear figures across all hyperparameter experiments.")
    parser.add_argument("--ours-root", type=Path, default=OURS_ROOT, help="root that contains multiple mu_init=*_mu_cycle=* experiment dirs")
    parser.add_argument("--dagma-root", type=Path, default=DAGMA_ROOT, help="DAGMA baseline root")
    parser.add_argument("--skip-dagma", action="store_true", help="if set, do not include DAGMA")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--metrics", type=str, default=DEFAULT_METRICS)
    parser.add_argument("--latex-metrics", type=str, default=DEFAULT_LATEX_METRICS)
    parser.add_argument("--fig-formats", type=str, default=DEFAULT_FIG_FORMATS)
    parser.add_argument("--include-barrier-g", action="store_true", help="if set, include barrier_G as extra methods")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--require-all-methods", action="store_true")
    parser.add_argument("--annotate", action="store_true", help="if set, annotate mean values on mean-std plots")
    parser.add_argument("--tex-filename", type=str, default="table.tex")
    args = parser.parse_args()

    requested_metrics = parse_metrics_csv(args.metrics)
    requested_latex_metrics = parse_metrics_csv(args.latex_metrics)
    fig_formats = parse_fig_formats(args.fig_formats)
    require_all_methods = bool(args.require_all_methods)
    annotate = bool(args.annotate)

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    out_per_m = out_root / "per_m"
    out_mean = out_root / "mean_std"
    out_tables = out_root / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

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
    method_order = [m for m in method_order if m in set(df_long["method"].astype(str).tolist())]
    df_long["method"] = pd.Categorical(df_long["method"], categories=list(method_order), ordered=True)
    df_long["variant"] = pd.Categorical(df_long["variant"], categories=VARIANTS, ordered=True)
    df_long = df_long[df_long["method"].notna()].copy()
    df_long = df_long.sort_values(["er", "d", "s0", "m", "method", "variant"]).reset_index(drop=True)

    preflight_checks(df_long, method_order, requested_metrics)

    available_metrics = infer_available_metrics(df_long, requested_metrics)
    available_latex_metrics = infer_available_metrics(df_long, requested_latex_metrics)
    if not available_metrics:
        raise RuntimeError(f"No requested plot metrics found. Columns={list(df_long.columns)}")
    if not available_latex_metrics:
        raise RuntimeError(f"No requested LaTeX metrics found. Columns={list(df_long.columns)}")

    df_long.to_csv(out_tables / "per_m_metrics_long.csv", index=False)
    summary_metric_union = sorted(set(available_metrics).union(set(available_latex_metrics)))
    df_summary = build_group_mean_std(df_long, summary_metric_union, method_order=method_order)
    df_summary.to_csv(out_tables / "group_mean_std.csv", index=False)

    print(f"[CHECK] per-m csv       : {out_tables / 'per_m_metrics_long.csv'}")
    print(f"[CHECK] summary csv     : {out_tables / 'group_mean_std.csv'}")
    print(f"[CHECK] methods order   : {method_order}")

    n_per_m = save_per_m_plots(
        df_long,
        available_metrics,
        out_per_m,
        fig_formats,
        method_order,
        require_all_methods=require_all_methods,
        dpi=int(args.dpi),
    )
    n_mean = save_mean_std_plots(
        df_summary,
        available_metrics,
        out_mean,
        fig_formats,
        method_order,
        require_all_methods=require_all_methods,
        annotate=annotate,
        dpi=int(args.dpi),
    )
    tex_path = write_latex_tables(
        df_summary,
        available_latex_metrics,
        out_tables,
        method_order,
        tex_filename=str(args.tex_filename),
    )

    print(f"[DONE] saved figure files      : {n_per_m + n_mean}")
    print(f"[DONE] saved per-m figure files: {n_per_m}")
    print(f"[DONE] saved mean±std files    : {n_mean}")
    print(f"[DONE] tables dir             : {out_tables}")
    print(f"[DONE] tex file               : {tex_path}")


if __name__ == "__main__":
    main()
