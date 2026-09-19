#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot comparisons for gaussian_nonlinear experiments from JSON/PT outputs.

What this script reads
----------------------
1) Ours (no_order):
   /scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_output_dagma_compat/no_order
2) Ours (order):
   /scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_output_dagma_compat/order
3) DAGMA baseline (noorder):
   /scratch/sfeng51/uncertainty_proj/dagma/gaussian_nonlinear_dagma_output/noorder

Expected layout under each root
-------------------------------
<root>/d10_s020_er2_result/
    summary.json               # optional for this script
    m=1/metrics.json           # preferred
    m=1/result.pt              # fallback if metrics.json is missing
    m=2/...
    ...

What this script writes
-----------------------
<out_root>/per_m/
    d10_s020_er2_raw_shd_structural_per_m.pdf
    d10_s020_er2_raw_shd_directed_edgewise_per_m.pdf
    d10_s020_er2_topk_shd_structural_per_m.pdf
    d10_s020_er2_topk_shd_directed_edgewise_per_m.pdf
    ...

<out_root>/mean_std/
    ER2_raw_shd_structural_mean_std.pdf
    ER2_raw_shd_directed_edgewise_mean_std.pdf
    ER2_topk_shd_structural_mean_std.pdf
    ER2_topk_shd_directed_edgewise_mean_std.pdf
    ...

<out_root>/tables/
    per_m_metrics_long.csv
    group_mean_std.csv
    latex_source_table.csv
    table.tex

Figure design
-------------
- Per-(d,s0,er) figure:
    one figure for each (variant, metric)
    lines  = Ours-noorder / Ours-order / DAGMA
    x-axis = m (1..5 usually)

- Mean±std figure:
    one figure for each (ER, variant, metric)
    lines  = Ours-noorder / Ours-order / DAGMA
    x-axis = d

LaTeX table design
------------------
- One table block per ER.
- Inside each ER block, RAW and TOPK are split into separate LaTeX tables.
- Rows are (d, s0).
- Columns are method x metric, with entries shown as mean ± std over m.

Notes
-----
- Mean/std are recomputed from per-m metrics with the same rule for every method.
- Std uses ddof=1 when num_m > 1, otherwise 0.
- Group names accept both styles:
    d10_s020_er2_result
    d10_s0<something>_er2_result
    d10_s20_er2_result
- For paper-quality plots, PDF is recommended and is the default output format.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


# ============================================================================
# Defaults
# ============================================================================
OURS_NOORDER_ROOT = Path(
    "/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_output_dagma_compat/no_order"
)
OURS_ORDER_ROOT = Path(
    "/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_output_dagma_compat/order"
)
DAGMA_ROOT = Path(
    "/scratch/sfeng51/uncertainty_proj/dagma/gaussian_nonlinear_dagma_output/noorder"
)
DEFAULT_OUT_ROOT = Path("plots_gaussian_nonlinear_compare")
DEFAULT_METRICS = "shd_structural,shd_directed_edgewise"
DEFAULT_LATEX_METRICS = "shd_structural,shd_directed_edgewise,f1,f1_dir"
DEFAULT_FIG_FORMATS = "pdf"

VARIANTS = ["raw", "topk"]
METHOD_ORDER = ["Ours-noorder", "Ours-order", "DAGMA"]
METHOD_LATEX_LABEL = {
    "Ours-noorder": "Ours-noorder",
    "Ours-order": "Ours-order",
    "DAGMA": "DAGMA",
}
MARKER_MAP = {
    "Ours-noorder": "o",
    "Ours-order": "s",
    "DAGMA": "^",
}
LINESTYLE_MAP = {
    "Ours-noorder": "-",
    "Ours-order": "-",
    "DAGMA": "-",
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
GROUP_PATTERNS = [
    re.compile(r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$"),
    re.compile(r"^d(?P<d>\d+)_s(?P<s0>\d+)_er(?P<er>\d+)_result$"),
]
M_DIR_PATTERN = re.compile(r"^m=(?P<m>\d+)$")


# ============================================================================
# Parsing helpers
# ============================================================================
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


# ============================================================================
# IO helpers
# ============================================================================
def _safe_scalar_float(v: Any) -> Optional[float]:
    if isinstance(v, (bool, np.bool_)):
        return float(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        vv = float(v)
        if math.isfinite(vv):
            return vv
        return None
    return None


def load_payload_from_metrics_or_result(metrics_path: Path, result_pt_path: Path) -> Optional[Dict[str, Any]]:
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if result_pt_path.exists():
        try:
            import torch
        except Exception as e:
            raise RuntimeError(
                f"Need torch to read fallback result.pt: {result_pt_path}"
            ) from e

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


def load_method_outputs(method: str, root: Path) -> pd.DataFrame:
    """
    Return a long-format dataframe:
        method, group, gid, d, s0, er, m, variant, <metric columns...>
    One row = one method / one (d,s0,er,m) / one variant.
    """
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    rows: List[Dict[str, Any]] = []

    for group_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        parsed = parse_group_name(group_dir.name)
        if parsed is None:
            continue
        d_dir, s0_dir, er_dir = parsed

        m_dirs = sorted(
            [p for p in group_dir.iterdir() if p.is_dir() and M_DIR_PATTERN.match(p.name)],
            key=lambda p: int(M_DIR_PATTERN.match(p.name)["m"]),
        )
        if not m_dirs:
            continue

        for m_dir in m_dirs:
            m_match = M_DIR_PATTERN.match(m_dir.name)
            if m_match is None:
                continue
            m_from_dir = int(m_match["m"])

            metrics_path = m_dir / "metrics.json"
            result_pt_path = m_dir / "result.pt"
            payload = load_payload_from_metrics_or_result(metrics_path, result_pt_path)
            if payload is None:
                print(f"[WARN] Missing both metrics.json and result.pt under: {m_dir}")
                continue

            d = int(payload.get("d", d_dir))
            s0 = int(payload.get("s0", s0_dir))
            er = int(payload.get("er", er_dir))
            m = int(payload.get("m", m_from_dir))

            base = {
                "method": method,
                "group": group_dir.name,
                "gid": canonical_gid(d, s0, er),
                "d": d,
                "s0": s0,
                "er": er,
                "m": m,
                "group_dir": str(group_dir),
                "m_dir": str(m_dir),
                "metrics_path": str(metrics_path) if metrics_path.exists() else None,
                "result_pt_path": str(result_pt_path) if result_pt_path.exists() else None,
            }

            for variant in VARIANTS:
                block = payload.get(variant, {})
                if not isinstance(block, dict):
                    continue
                row = dict(base)
                row["variant"] = variant
                for k, v in block.items():
                    vv = _safe_scalar_float(v)
                    if vv is not None:
                        row[k] = vv
                rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No method outputs found under: {root}")

    for col in ["d", "s0", "er", "m"]:
        df[col] = df[col].astype(int)

    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)
    df["variant"] = pd.Categorical(df["variant"], categories=VARIANTS, ordered=True)

    df = df.sort_values(["d", "s0", "er", "m", "method", "variant"]).reset_index(drop=True)
    return df


# ============================================================================
# Plot helpers
# ============================================================================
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


def annotate_points_smart(
    ax: plt.Axes,
    x_to_vals: Dict[float, List[Tuple[float, str]]],
    fmt: str = "{:.2f}",
    fontsize: int = 7,
) -> None:
    ymin, ymax = ax.get_ylim()
    yspan = max(ymax - ymin, 1e-8)
    base_step = 0.03 * yspan

    for x, items in x_to_vals.items():
        items = sorted(items, key=lambda t: t[0])
        for rank, (y, _lab) in enumerate(items):
            if not np.isfinite(y):
                continue
            dy = (rank + 1) * base_step
            ax.text(
                x,
                y + dy,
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
        save_kwargs = {"bbox_inches": "tight"}
        if fmt == "png":
            save_kwargs["dpi"] = dpi
        fig.savefig(out_path, **save_kwargs)
        count += 1
    return count


# ============================================================================
# Summary builders
# ============================================================================
def infer_available_metrics(df: pd.DataFrame, requested_metrics: Sequence[str]) -> List[str]:
    available = []
    for m in requested_metrics:
        if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any():
            available.append(m)
    return available


def build_group_mean_std(df_long: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    group_cols = ["method", "group", "gid", "d", "s0", "er", "variant"]

    for key, sub in df_long.groupby(group_cols, sort=True, observed=False):
        row = dict(zip(group_cols, key))
        row["num_m"] = int(sub["m"].nunique())
        for metric in metrics:
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if vals.size == 0:
                row[f"{metric}_mean"] = np.nan
                row[f"{metric}_std"] = np.nan
            else:
                row[f"{metric}_mean"] = float(np.mean(vals))
                row[f"{metric}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("Could not build group mean/std table.")

    out["method"] = pd.Categorical(out["method"], categories=METHOD_ORDER, ordered=True)
    out["variant"] = pd.Categorical(out["variant"], categories=VARIANTS, ordered=True)
    out = out.sort_values(["er", "d", "s0", "method", "variant"]).reset_index(drop=True)
    return out


# ============================================================================
# Plotters
# ============================================================================
def save_per_m_plots(
    df_long: pd.DataFrame,
    metrics: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    require_all_three_methods: bool = True,
    dpi: int = 220,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    gids = sorted(df_long["gid"].dropna().unique().tolist(), key=gid_sort_key)

    for gid in gids:
        sub = df_long[df_long["gid"] == gid].copy()
        if sub.empty:
            continue

        if require_all_three_methods and sub["method"].nunique() < len(METHOD_ORDER):
            print(f"[SKIP per_m] {gid}: not all three methods are present")
            continue

        d = int(sub["d"].iloc[0])
        s0 = int(sub["s0"].iloc[0])
        er = int(sub["er"].iloc[0])
        m_ticks = sorted(sub["m"].unique().tolist())

        for variant in VARIANTS:
            for metric in metrics:
                fig, ax = plt.subplots(figsize=(7.2, 5.0))
                panel_vals: List[float] = []
                plotted_any = False

                for method in METHOD_ORDER:
                    sm = sub[(sub["method"] == method) & (sub["variant"] == variant)].copy()
                    if sm.empty or metric not in sm.columns:
                        continue
                    sm = sm.sort_values("m")
                    x = sm["m"].to_numpy(dtype=int)
                    y = pd.to_numeric(sm[metric], errors="coerce").to_numpy(dtype=float)
                    mask = np.isfinite(y)
                    if mask.sum() == 0:
                        continue
                    x = x[mask]
                    y = y[mask]
                    if y.size == 0:
                        continue

                        ax.plot(
                        x,
                        y,
                        marker=MARKER_MAP.get(method, "o"),
                        linestyle=LINESTYLE_MAP.get(method, "-"),
                        label=str(method),
                    )
                    panel_vals.extend(y.tolist())
                    plotted_any = True

                if not plotted_any:
                    plt.close(fig)
                    continue

                ax.set_title(
                    f"{gid} | d={d}, s0={s0}, er={er}\n"
                    f"{variant.upper()} | {METRIC_LABEL.get(metric, metric)} | per-m comparison"
                )
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.set_xlabel("m")
                ax.grid(True, alpha=0.3)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.set_xticks(m_ticks)
                autoscale_with_pad(ax, panel_vals)
                ax.legend(frameon=False)

                fig.tight_layout()
                out_base = out_dir / f"{gid}_{variant}_{metric}_per_m"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)

    return saved


def save_mean_std_plots(
    df_summary: pd.DataFrame,
    metrics: Sequence[str],
    out_dir: Path,
    fig_formats: Sequence[str],
    require_all_three_methods: bool = True,
    annotate: bool = True,
    dpi: int = 220,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    er_values = sorted(df_summary["er"].dropna().astype(int).unique().tolist())

    for er in er_values:
        sub_er = df_summary[df_summary["er"] == er].copy()
        if sub_er.empty:
            continue

        if require_all_three_methods:
            keep_ds: List[int] = []
            for d in sorted(sub_er["d"].unique().tolist()):
                n_methods = int(sub_er[sub_er["d"] == d]["method"].nunique())
                if n_methods >= len(METHOD_ORDER):
                    keep_ds.append(int(d))
            sub_er = sub_er[sub_er["d"].isin(keep_ds)].copy()
            if sub_er.empty:
                print(f"[SKIP mean_std] ER={er}: no d has all three methods")
                continue

        for variant in VARIANTS:
            for metric in metrics:
                mean_col = f"{metric}_mean"
                std_col = f"{metric}_std"

                fig, ax = plt.subplots(figsize=(7.4, 5.2))
                panel_vals: List[float] = []
                x_to_vals: Dict[float, List[Tuple[float, str]]] = {}
                plotted_any = False

                for method in METHOD_ORDER:
                    sm = sub_er[(sub_er["method"] == method) & (sub_er["variant"] == variant)].copy()
                    if sm.empty or mean_col not in sm.columns or std_col not in sm.columns:
                        continue
                    sm = sm.sort_values("d")

                    x = sm["d"].to_numpy(dtype=float)
                    y = pd.to_numeric(sm[mean_col], errors="coerce").to_numpy(dtype=float)
                    e = pd.to_numeric(sm[std_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    mask = np.isfinite(x) & np.isfinite(y)
                    if mask.sum() == 0:
                        continue
                    x = x[mask]
                    y = y[mask]
                    e = e[mask]
                    if y.size == 0:
                        continue

                    ax.errorbar(
                        x,
                        y,
                        yerr=e,
                        marker=MARKER_MAP.get(method, "o"),
                        linestyle=LINESTYLE_MAP.get(method, "-"),
                        capsize=3,
                        label=str(method),
                    )
                    panel_vals.extend((y - e).tolist())
                    panel_vals.extend((y + e).tolist())
                    for xi, yi in zip(x.tolist(), y.tolist()):
                        x_to_vals.setdefault(float(xi), []).append((float(yi), str(method)))
                    plotted_any = True

                if not plotted_any:
                    plt.close(fig)
                    continue

                ax.set_title(
                    f"ER={er} | {variant.upper()} | {METRIC_LABEL.get(metric, metric)}\n"
                    f"mean ± std over m"
                )
                ax.set_ylabel(METRIC_LABEL.get(metric, metric))
                ax.set_xlabel("d")
                ax.grid(True, alpha=0.3)
                xticks = sorted({int(d) for d in sub_er["d"].tolist()})
                ax.set_xticks(xticks)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                autoscale_with_pad(ax, panel_vals)
                if annotate and x_to_vals:
                    annotate_points_smart(ax, x_to_vals, fmt="{:.2f}", fontsize=7)
                ax.legend(frameon=False)

                fig.tight_layout()
                out_base = out_dir / f"ER{er}_{variant}_{metric}_mean_std"
                saved += save_figure_in_formats(fig, out_base, fig_formats, dpi)
                plt.close(fig)

    return saved


# ============================================================================
# LaTeX table writers
# ============================================================================
def format_mean_std(mean_val: Any, std_val: Any, precision: int = 2, nan_placeholder: str = "--") -> str:
    mean_num = pd.to_numeric(pd.Series([mean_val]), errors="coerce").iloc[0]
    std_num = pd.to_numeric(pd.Series([std_val]), errors="coerce").iloc[0]
    if pd.isna(mean_num):
        return nan_placeholder
    if pd.isna(std_num):
        return f"{float(mean_num):.{precision}f}"
    return f"{float(mean_num):.{precision}f} $\\pm$ {float(std_num):.{precision}f}"


def build_latex_source_table(
    df_summary: pd.DataFrame,
    latex_metrics: Sequence[str],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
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
            mean_col = f"{metric}_mean"
            std_col = f"{metric}_std"
            if mean_col in row.index:
                base[mean_col] = row[mean_col]
            if std_col in row.index:
                base[std_col] = row[std_col]
            base[metric] = format_mean_std(row.get(mean_col, np.nan), row.get(std_col, np.nan))
        rows.append(base)

    out = pd.DataFrame(rows)
    out = out.sort_values(["er", "variant", "d", "s0", "method"]).reset_index(drop=True)
    return out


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
    body_lines: List[str] = []
    for _, row in df_disp.iterrows():
        cells = [latex_escape(v) if not isinstance(v, str) or "$\\pm$" not in v else v for v in row.tolist()]
        body_lines.append("        " + " & ".join(cells) + r" \\")

    tabular = []
    tabular.append(r"\begin{table}[htbp]")
    tabular.append(r"    \centering")
    tabular.append(f"    \\caption{{{latex_escape(caption)}}}")
    tabular.append(f"    \\label{{{latex_escape(label)}}}")
    if use_resizebox:
        tabular.append(r"    \resizebox{\textwidth}{!}{%")
    tabular.append(f"    \\begin{{tabular}}{{{column_format}}}")
    tabular.append(r"        \toprule")
    tabular.append("        " + " & ".join(header_cols) + r" \\")
    tabular.append(r"        \midrule")
    tabular.extend(body_lines if body_lines else ["        -- \\\\"])
    tabular.append(r"        \bottomrule")
    tabular.append(r"    \end{tabular}")
    if use_resizebox:
        tabular.append(r"    }")
    tabular.append(r"\end{table}")
    return "\n".join(tabular)


def write_latex_tables(
    df_summary: pd.DataFrame,
    latex_metrics: Sequence[str],
    out_tables_dir: Path,
    tex_filename: str = "table.tex",
) -> Path:
    out_tables_dir.mkdir(parents=True, exist_ok=True)

    df_src = build_latex_source_table(df_summary, latex_metrics)
    df_src.to_csv(out_tables_dir / "latex_source_table.csv", index=False)

    er_values = sorted(df_src["er"].dropna().astype(int).unique().tolist())
    parts: List[str] = []
    parts.append("% Auto-generated by plot_gaussian_nonlinear_compare.py")
    parts.append("% Require in LaTeX preamble: \\usepackage{booktabs}, \\usepackage{graphicx}")
    parts.append("")

    for er in er_values:
        parts.append(f"% ==================== ER = {er} ====================")
        parts.append(f"\\subsection*{{ER = {er}}}")
        parts.append("")
        sub_er = df_src[df_src["er"] == er].copy()

        for variant in VARIANTS:
            sub = sub_er[sub_er["variant"] == variant].copy()
            if sub.empty:
                continue

            disp_rows: List[Dict[str, Any]] = []
            for (d, s0), sg in sub.groupby(["d", "s0"], sort=True):
                row_out: Dict[str, Any] = {"d": int(d), "s0": int(s0)}
                for method in METHOD_ORDER:
                    sm = sg[sg["method"] == method]
                    if sm.empty:
                        for metric in latex_metrics:
                            col_name = f"{METHOD_LATEX_LABEL.get(method, method)}-{METRIC_LATEX_LABEL.get(metric, metric)}"
                            row_out[col_name] = "--"
                        continue
                    rr = sm.iloc[0]
                    for metric in latex_metrics:
                        col_name = f"{METHOD_LATEX_LABEL.get(method, method)}-{METRIC_LATEX_LABEL.get(metric, metric)}"
                        row_out[col_name] = rr.get(metric, "--")
                disp_rows.append(row_out)

            df_disp = pd.DataFrame(disp_rows)
            df_disp = df_disp.sort_values(["d", "s0"]).reset_index(drop=True)

            caption = (
                f"Gaussian nonlinear comparison for ER={er}, variant={variant.upper()}. "
                f"Each entry is mean $\\pm$ std over m."
            )
            label = f"tab:gaussian_nonlinear_er{er}_{variant}"
            parts.append(
                dataframe_to_latex_tabular(
                    df_disp=df_disp,
                    caption=caption,
                    label=label,
                    column_format="ll" + "c" * (len(df_disp.columns) - 2),
                    use_resizebox=True,
                )
            )
            parts.append("")

    tex_path = out_tables_dir / tex_filename
    tex_path.write_text("\n".join(parts), encoding="utf-8")
    return tex_path


# ============================================================================
# Main
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot gaussian_nonlinear comparison figures from Ours/DAGMA JSON outputs. "
            "Per-m plots, mean±std plots, and ER-wise LaTeX tables are generated."
        )
    )
    parser.add_argument("--ours-noorder-root", type=Path, default=OURS_NOORDER_ROOT)
    parser.add_argument("--ours-order-root", type=Path, default=OURS_ORDER_ROOT)
    parser.add_argument("--dagma-root", type=Path, default=DAGMA_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--metrics",
        type=str,
        default=DEFAULT_METRICS,
        help='comma-separated metric names for plots, e.g. "shd_structural,shd_directed_edgewise"',
    )
    parser.add_argument(
        "--latex-metrics",
        type=str,
        default=DEFAULT_LATEX_METRICS,
        help='comma-separated metric names for LaTeX tables, e.g. "shd_structural,shd_directed_edgewise,f1,f1_dir"',
    )
    parser.add_argument(
        "--fig-formats",
        type=str,
        default=DEFAULT_FIG_FORMATS,
        help='comma-separated figure formats, e.g. "pdf" or "pdf,png"',
    )
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--allow-missing-methods",
        action="store_true",
        help="if set, still draw figures when one or more methods are missing",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="disable value annotations on mean±std plots",
    )
    parser.add_argument(
        "--tex-filename",
        type=str,
        default="table.tex",
        help="output LaTeX filename under <out-root>/tables/",
    )

    args = parser.parse_args()

    ours_noorder_root = args.ours_noorder_root.resolve()
    ours_order_root = args.ours_order_root.resolve()
    dagma_root = args.dagma_root.resolve()
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    out_per_m = out_root / "per_m"
    out_mean = out_root / "mean_std"
    out_tables = out_root / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    for p in [ours_noorder_root, ours_order_root, dagma_root]:
        if not p.exists():
            raise FileNotFoundError(f"Input root not found: {p}")

    requested_metrics = parse_metrics_csv(args.metrics)
    requested_latex_metrics = parse_metrics_csv(args.latex_metrics)
    fig_formats = parse_fig_formats(args.fig_formats)
    require_all_three = not bool(args.allow_missing_methods)
    annotate = not bool(args.no_annotate)

    print(f"[INFO] ours_noorder_root = {ours_noorder_root}")
    print(f"[INFO] ours_order_root   = {ours_order_root}")
    print(f"[INFO] dagma_root        = {dagma_root}")
    print(f"[INFO] out_root          = {out_root}")
    print(f"[INFO] requested_metrics = {requested_metrics}")
    print(f"[INFO] latex_metrics     = {requested_latex_metrics}")
    print(f"[INFO] fig_formats       = {fig_formats}")
    print(f"[INFO] require_all_three = {require_all_three}")
    print(f"[INFO] annotate_mean     = {annotate}")

    df_long = pd.concat(
        [
            load_method_outputs("Ours-noorder", ours_noorder_root),
            load_method_outputs("Ours-order", ours_order_root),
            load_method_outputs("DAGMA", dagma_root),
        ],
        ignore_index=True,
    )

    available_metrics = infer_available_metrics(df_long, requested_metrics)
    missing_metrics = [m for m in requested_metrics if m not in available_metrics]
    if missing_metrics:
        print(f"[WARN] These requested plot metrics were not found and will be skipped: {missing_metrics}")
    if not available_metrics:
        raise RuntimeError(
            f"None of the requested plot metrics are available. Requested={requested_metrics}. "
            f"Columns={list(df_long.columns)}"
        )

    available_latex_metrics = infer_available_metrics(df_long, requested_latex_metrics)
    missing_latex_metrics = [m for m in requested_latex_metrics if m not in available_latex_metrics]
    if missing_latex_metrics:
        print(f"[WARN] These requested LaTeX metrics were not found and will be skipped: {missing_latex_metrics}")
    if not available_latex_metrics:
        raise RuntimeError(
            f"None of the requested LaTeX metrics are available. Requested={requested_latex_metrics}. "
            f"Columns={list(df_long.columns)}"
        )

    df_long = df_long.sort_values(["er", "d", "s0", "m", "method", "variant"]).reset_index(drop=True)
    df_long.to_csv(out_tables / "per_m_metrics_long.csv", index=False)

    summary_metric_union = sorted(set(available_metrics).union(set(available_latex_metrics)))
    df_summary = build_group_mean_std(df_long, summary_metric_union)
    df_summary.to_csv(out_tables / "group_mean_std.csv", index=False)

    print(
        f"[INFO] loaded rows={len(df_long)} | groups={df_long['gid'].nunique()} | "
        f"methods={df_long['method'].nunique()} | variants={df_long['variant'].nunique()}"
    )
    print(f"[INFO] plot metrics used  = {available_metrics}")
    print(f"[INFO] latex metrics used = {available_latex_metrics}")

    n_per_m = save_per_m_plots(
        df_long=df_long,
        metrics=available_metrics,
        out_dir=out_per_m,
        fig_formats=fig_formats,
        require_all_three_methods=require_all_three,
        dpi=int(args.dpi),
    )

    n_mean = save_mean_std_plots(
        df_summary=df_summary,
        metrics=available_metrics,
        out_dir=out_mean,
        fig_formats=fig_formats,
        require_all_three_methods=require_all_three,
        annotate=annotate,
        dpi=int(args.dpi),
    )

    tex_path = write_latex_tables(
        df_summary=df_summary,
        latex_metrics=available_latex_metrics,
        out_tables_dir=out_tables,
        tex_filename=str(args.tex_filename),
    )

    print(f"[DONE] saved figure files     : {n_per_m + n_mean}")
    print(f"[DONE] saved per-m figure sets: {n_per_m}")
    print(f"[DONE] saved mean±std sets    : {n_mean}")
    print(f"[DONE] per-m dir   -> {out_per_m}")
    print(f"[DONE] mean dir    -> {out_mean}")
    print(f"[DONE] tables dir  -> {out_tables}")
    print(f"[DONE] tex file    -> {tex_path}")


if __name__ == "__main__":
    main()