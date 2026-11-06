"""Build the appendix overview figure and the compact d=100 tables.

Inputs (read, never modified): the compact result tables generated from the archived reruns
  images/plots_benchmark_linear/tables/linear_table_compact_main_topk_bold.tex
  images/plots_benchmark_nonlinear/tables/nonlinear_table_compact_main_topk_bold.tex
Outputs:
  images/overview_raw_dshd.pdf      RAW dSHD vs d, ER in {2,4,8}, linear/nonlinear, mean +- sd over 5 datasets
  images/tables_compact_d100.tex    RAW dSHD, RAW F1-dir and TOPK dSHD at d=100 for every ER

Run from the nips2026_final directory:  python3 figure_src/appendix_overview/make_overview_and_tables.py
Every number printed in the outputs is copied from a table row of the input files (no recomputation), except the NOTEARS
column, which is read from notears_linear.csv / notears_nonlinear.csv (written by aggregate_from_metrics.py from the archived
DAGrad runs; that aggregation was first checked against all 488 DAGMA cells of the same tables by check_dagma_against_tables.py).
"""
import csv
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = {
    "Linear": "images/plots_benchmark_linear/tables/linear_table_compact_main_topk_bold.tex",
    "Nonlinear": "images/plots_benchmark_nonlinear/tables/nonlinear_table_compact_main_topk_bold.tex",
}
METHODS = ["SMNC", "DAGMA", "NOTEARS", "GOLEM", "COSMO", "SDCD"]
HEADER_TO_METHOD = {"bounded WG + SMNC": "SMNC", "induced + SMNC": "SMNC", "DAGMA": "DAGMA", "GOLEM": "GOLEM",
                    "COSMO": "COSMO", "SDCD": "SDCD"}
ERS = [2, 4, 5, 6, 7, 8]

# categorical palette validated with the dataviz validator (light surface): slots keep one hue per method
STYLE = {
    "SMNC": dict(color="#eb6834", marker="o", lw=1.9, z=5),
    "DAGMA": dict(color="#2a78d6", marker="s", lw=1.3, z=4),
    "GOLEM": dict(color="#008300", marker="^", lw=1.3, z=3),
    "SDCD": dict(color="#6250d6", marker="v", lw=1.3, z=3),
    "COSMO": dict(color="#e87ba4", marker="D", lw=1.3, z=3),
    "NOTEARS": dict(color="#eda100", marker="P", lw=1.3, z=4),
}

CAPTION_RE = re.compile(r"Gaussian (linear|nonlinear) SEMs, ER=(\d+), (RAW|TOPK) (dSHD|F1-dir)")
ROW_RE = re.compile(r"^\s*(\d+) & (\d+) & (.+?)\s*\\\\\s*$")
CELL_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*\$\\pm\$\s*([0-9]+(?:\.[0-9]+)?)")


def parse(path):
    """Return {(er, scoring, metric): (methods, {d: (s0, [cell strings])})}."""
    text = open(path).read()
    out = {}
    for block in re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, flags=re.S):
        m = CAPTION_RE.search(block)
        if not m:
            continue
        _, er, scoring, metric = m.groups()
        header = next(l for l in block.split("\n") if "$d$ & $s_0$" in l)
        names = [c.strip() for c in header.replace("\\\\", "").split("&")[2:]]
        methods = [HEADER_TO_METHOD[n] for n in names]
        rows = {}
        for line in block.split("\n"):
            r = ROW_RE.match(line)
            if r:
                d, s0, rest = r.groups()
                cells = [c.strip() for c in rest.split(" & ")]
                assert len(cells) == len(methods), (path, er, scoring, metric, line)
                rows[int(d)] = (int(s0), cells)
        out[(int(er), scoring, metric)] = (methods, rows)
    return out


def stats(cell):
    m = CELL_RE.search(cell)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


data = {sem: parse(p) for sem, p in SRC.items()}
for sem, d in data.items():
    n = len(d)
    print(f"{sem}: parsed {n} tables")
    assert n == 24, n

# ----------------------------------------------------------------------------- NOTEARS column (archived DAGrad runs)
BETTER = {"dSHD": min, "F1-dir": max}
for sem in ("Linear", "Nonlinear"):
    nt = {}
    for r in csv.DictReader(open(f"figure_src/appendix_overview/notears_{sem.lower()}.csv")):
        nt[(int(r["er"]), r["scoring"], r["metric"], int(r["d"]))] = (int(r["s0"]), float(r["mean"]), float(r["sd"]))
    for (er, scoring, metric), (methods, rows) in data[sem].items():
        assert "NOTEARS" not in methods
        for d, (s0, cells) in rows.items():
            s0_nt, mean, sd = nt[(er, scoring, metric, d)]
            assert s0_nt == s0, (sem, er, d, s0_nt, s0)
            others = [stats(c)[0] for c in cells if stats(c)[0] is not None]
            # the existing bold marks the best method of the row; NOTEARS must not displace it
            assert BETTER[metric](others + [round(mean, 2)]) in others, (sem, er, scoring, metric, d)
            cells.append(f"{mean:.2f} $\\pm$ {sd:.2f}")
        methods.append("NOTEARS")
    print(f"{sem}: NOTEARS column added to {len(data[sem])} tables")

# ----------------------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "pdf.fonttype": 42,
                     "axes.edgecolor": "#8a8a85", "axes.linewidth": 0.6, "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "text.color": "#0b0b0b", "axes.labelcolor": "#52514e"})
fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.9), sharex=True)
for r, sem in enumerate(["Linear", "Nonlinear"]):
    for c, er in enumerate([2, 4, 8]):
        ax = axes[r][c]
        methods, rows = data[sem][(er, "RAW", "dSHD")]
        ds = sorted(rows)
        for name in [m for m in METHODS if m in methods]:
            i = methods.index(name)
            mean = [stats(rows[d][1][i])[0] for d in ds]
            sd = [stats(rows[d][1][i])[1] for d in ds]
            if any(v is None for v in mean):
                continue
            st = STYLE[name]
            lo = [max(m - s, 0.0) for m, s in zip(mean, sd)]
            hi = [m + s for m, s in zip(mean, sd)]
            ax.fill_between(ds, lo, hi, color=st["color"], alpha=0.12, linewidth=0, zorder=st["z"] - 1)
            ax.plot(ds, mean, color=st["color"], marker=st["marker"], ms=2.8, lw=st["lw"], mec="white", mew=0.4,
                    zorder=st["z"], label=name)
        ax.set_yscale("symlog", linthresh=10, linscale=0.6)
        ax.set_title(f"{sem}, ER={er}", loc="left", pad=3)
        ax.grid(True, color="#e4e3df", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xticks([20, 40, 60, 80, 100])
        if c == 0:
            ax.set_ylabel("RAW dSHD")
        if r == 1:
            ax.set_xlabel("graph size $d$")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, handlelength=1.6, columnspacing=1.1,
           bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("images/overview_raw_dshd.pdf")
print("wrote images/overview_raw_dshd.pdf")

# ----------------------------------------------------------------------------- compact tables
SPECS = [
    ("RAW", "dSHD", "tab:compact_raw_dshd",
     r"RAW dSHD at \(d=100\) (mean \(\pm\) standard deviation over 5 datasets; lower is better)."),
    ("RAW", "F1-dir", "tab:compact_raw_f1",
     r"RAW F1-dir at \(d=100\) (mean \(\pm\) standard deviation over 5 datasets; higher is better)."),
    ("TOPK", "dSHD", "tab:compact_topk_dshd",
     r"TOPK dSHD at \(d=100\) (mean \(\pm\) standard deviation over 5 datasets; lower is better). TOPK keeps up to \(s_0\) edges and is an oracle-sparsity diagnostic."),
]
COMMON = (r" SMNC is bounded WG + SMNC (linear) and induced + SMNC (nonlinear); bold marks the best method in a row. "
          r"NOTEARS is the DAGrad Adam implementation with the exponential penalty, untuned (Appendix~\ref{app:baseline-protocol}). "
          r"GOLEM was not run on the nonlinear SEMs (--). GOLEM's RAW entries report its own post-hoc pruned output "
          r"(Appendix~\ref{app:baseline-protocol}).")
lines = ["% Generated by figure_src/appendix_overview/make_overview_and_tables.py from the archived-rerun compact tables.", ""]
for scoring, metric, label, cap in SPECS:
    first = label == SPECS[0][2]
    lines += [r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
              r"\caption{" + cap + (COMMON if first else r" Conventions as in Table~\ref{tab:compact_raw_dshd}.") + "}", r"\label{" + label + "}", r"\resizebox{\linewidth}{!}{%",
              r"\begin{tabular}{llccccccc}", r"\toprule",
              r"SEM & ER & \(s_0\) & SMNC & DAGMA & NOTEARS & GOLEM & COSMO & SDCD \\", r"\midrule"]
    for si, sem in enumerate(["Linear", "Nonlinear"]):
        if si:
            lines.append(r"\midrule")
        for er in ERS:
            methods, rows = data[sem][(er, scoring, metric)]
            s0, cells = rows[100]
            by = dict(zip(methods, cells))
            row = [by.get(m, "--") for m in METHODS]
            lines.append(f"{sem if er == ERS[0] else ''} & {er} & {s0} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
open("images/tables_compact_d100.tex", "w").write("\n".join(lines))
print("wrote images/tables_compact_d100.tex")
