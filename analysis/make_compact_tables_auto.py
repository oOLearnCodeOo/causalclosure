#!/usr/bin/env python3
"""
Convert auto-generated benchmark LaTeX tables into compact appendix tables.

Default behavior:
  - infer dataset name from the input filename/content when possible
  - keep only TOPK tables
  - split each original table into two compact tables: dSHD and F1-dir
  - keep d, s0, and one value per method
  - shorten method names

Usage:
  python make_compact_tables_auto.py linear_table.tex
  python make_compact_tables_auto.py nonlinear_table.tex
  python make_compact_tables_auto.py linear_table.tex linear_table_compact_topk.tex

Optional:
  --variants topk main
  --metrics dSHD F1-dir
  --title "Gaussian linear SEMs"
"""
import argparse
import re
from pathlib import Path

METHOD_RENAMES = {
    "Ours-Unnormalized closure head": "Legacy unnorm.",
    "Ours-Unnormalized Closure": "Legacy unnorm.",
    "Ours-Unnormalized closure": "Legacy unnorm.",
    "Ours-SMNC": "SMNC",
    "DAGMA": "DAGMA",
    "GOLEM": "GOLEM",
    "COSMO": "COSMO",
    "SDCD": "SDCD",
}

DIRECTION = {
    "dSHD": "Lower is better.",
    "F1-dir": "Higher is better.",
}


def infer_title(input_path: Path, text: str, explicit_title: str | None = None) -> str:
    """Infer a readable table prefix; no dataset argument is required."""
    if explicit_title:
        return explicit_title

    name = input_path.name.lower()
    # Check nonlinear first because it contains the substring "linear".
    if "nonlinear" in name:
        return "Gaussian nonlinear SEMs"
    if "linear" in name:
        return "Gaussian linear SEMs"

    head = text[:2000].lower()
    if "nonlinear" in head:
        return "Gaussian nonlinear SEMs"
    if "linear" in head:
        return "Gaussian linear SEMs"
    return "Synthetic SEMs"


def default_output_path(input_path: Path, variants: list[str]) -> Path:
    suffix = "_".join(variants)
    return input_path.with_name(f"{input_path.stem}_compact_{suffix}{input_path.suffix}")


def split_cols(line: str) -> list[str]:
    line = line.strip()
    if line.endswith(r"\\"):
        line = line[:-2].strip()
    return [c.strip() for c in line.split(" & ")]


def method_for_col(col: str, metric: str) -> str | None:
    suffix = f"-{metric}"
    if not col.endswith(suffix):
        return None
    base = col[:-len(suffix)].strip()
    return METHOD_RENAMES.get(base, base)


def parse_table_block(block: str) -> dict | None:
    cap = re.search(r"\\caption\{(.*?)\}", block, re.S)
    lab = re.search(r"\\label\{([^{}]+)\}", block)
    header = re.search(r"\\toprule\s*(.*?)\\\\\s*\\midrule", block, re.S)
    body = re.search(r"\\midrule\s*(.*?)\\bottomrule", block, re.S)
    if not (cap and lab and header and body):
        return None
    return {
        "caption": " ".join(cap.group(1).split()),
        "label": lab.group(1),
        "header_cols": split_cols(header.group(1)),
        "body": body.group(1),
    }


def rows_from_body(body: str) -> list[list[str]]:
    rows = []
    for raw in body.splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("%"):
            continue
        if raw.endswith(r"\\"):
            rows.append(split_cols(raw))
    return rows


def make_compact_table(*, er: str, label_base: str, cols: list[str], rows: list[list[str]], metric: str, title: str, variant: str) -> str:
    keep_indices = [0, 1]
    method_names = []
    for idx, col in enumerate(cols):
        method = method_for_col(col, metric)
        if method is not None:
            keep_indices.append(idx)
            method_names.append(method)

    if len(keep_indices) <= 2:
        return ""

    compact_cols = [r"$d$", r"$s_0$"] + method_names
    tabular_spec = "ll" + "c" * len(method_names)
    metric_label = metric.lower().replace("-", "")
    new_label = f"{label_base}_{metric_label}"
    variant_name = "TOPK" if variant.lower() == "topk" else "RAW/main"
    caption = (
        f"{title}, ER={er}, {variant_name} {metric}. "
        f"Mean $\\pm$ std over $N_{{\\mathrm{{rep}}}}=5$ datasets. {DIRECTION.get(metric, '')}"
    )

    out = []
    out.append(r"\begin{table}[htbp]")
    out.append(r"    \centering")
    out.append(f"    \\caption{{{caption}}}")
    out.append(f"    \\label{{{new_label}}}")
    out.append(r"    \resizebox{\textwidth}{!}{%")
    out.append(f"    \\begin{{tabular}}{{{tabular_spec}}}")
    out.append(r"        \toprule")
    out.append("        " + " & ".join(compact_cols) + r" \\")
    out.append(r"        \midrule")
    for row in rows:
        if len(row) < len(cols):
            continue
        compact_row = [row[i] for i in keep_indices]
        out.append("        " + " & ".join(compact_row) + r" \\")
    out.append(r"        \bottomrule")
    out.append(r"    \end{tabular}")
    out.append(r"    }")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def convert(text: str, title: str, metrics: list[str], variants: set[str]) -> str:
    out = [
        "% Compact tables generated from the auto-generated full tables.",
        "% The PDF version keeps only the primary directed metrics for readability.",
        "% Full RAW/TOPK four-metric numerical tables can be kept as supplementary files.",
        "",
        r"\paragraph{Table convention.}",
        r"We report compact tables for the two primary directed metrics, dSHD and F1-dir. "
        r"In these tables, \emph{Legacy unnorm.} denotes legacy WG + unnormalized closure, "
        r"and \emph{SMNC} denotes bounded WG + SMNC.",
        "",
    ]

    current_er = None
    pos = 0
    table_pat = re.compile(r"\\begin\{table\}\[htbp\].*?\\end\{table\}", re.S)
    for m in table_pat.finditer(text):
        between = text[pos:m.start()]
        er_matches = re.findall(r"%\s*=+\s*ER\s*=\s*([0-9]+)\s*=+", between)
        if er_matches:
            current_er = er_matches[-1]
            out.append(f"% ==================== ER = {current_er} ====================")
            out.append(f"\\subsection*{{ER = {current_er}}}")
            out.append("")
        pos = m.end()

        parsed = parse_table_block(m.group(0))
        if not parsed:
            continue

        label = parsed["label"]
        variant_match = re.search(r"_(main|topk)$", label)
        if not variant_match:
            continue
        variant = variant_match.group(1)
        if variant not in variants:
            continue

        er = current_er
        if er is None:
            er_label = re.search(r"_er([0-9]+)_", label)
            er = er_label.group(1) if er_label else "?"

        rows = rows_from_body(parsed["body"])
        for metric in metrics:
            compact = make_compact_table(
                er=er,
                label_base=label,
                cols=parsed["header_cols"],
                rows=rows,
                metric=metric,
                title=title,
                variant=variant,
            )
            if compact:
                out.append(compact)
                out.append("")

    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Auto-generated full LaTeX table file.")
    ap.add_argument("output", nargs="?", help="Output compact LaTeX table file. Defaults to <input>_compact_<variants>.tex.")
    ap.add_argument("--title", default=None, help="Caption prefix, e.g. 'Gaussian linear SEMs'. Inferred from filename if omitted.")
    ap.add_argument("--variants", nargs="+", default=["topk"], choices=["main", "topk"])
    ap.add_argument("--metrics", nargs="+", default=["dSHD", "F1-dir"], choices=["dSHD", "F1-dir"])
    args = ap.parse_args()

    input_path = Path(args.input)
    text = input_path.read_text(encoding="utf-8")
    title = infer_title(input_path, text, args.title)
    output_path = Path(args.output) if args.output else default_output_path(input_path, args.variants)

    compact = convert(text, title=title, metrics=args.metrics, variants=set(args.variants))
    output_path.write_text(compact, encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
