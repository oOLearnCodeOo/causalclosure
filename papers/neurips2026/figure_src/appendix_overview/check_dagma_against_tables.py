"""Check aggregate_from_metrics.py against the paper's compact tables on the DAGMA column.

If every DAGMA cell (linear and nonlinear; RAW and TOPK; dSHD and F1-dir; all d and ER) is reproduced to the printed two
decimals, the aggregation convention is the one the paper's tables use and can be applied to another method's metrics.json files.
Run from nips2026_final/:  python3 figure_src/appendix_overview/check_dagma_against_tables.py dagma_linear.csv dagma_nonlinear.csv
"""
import csv
import re
import sys

SRC = {"linear": "images/plots_benchmark_linear/tables/linear_table_compact_main_topk_bold.tex",
       "nonlinear": "images/plots_benchmark_nonlinear/tables/nonlinear_table_compact_main_topk_bold.tex"}
CAPTION_RE = re.compile(r"Gaussian (linear|nonlinear) SEMs, ER=(\d+), (RAW|TOPK) (dSHD|F1-dir)")
ROW_RE = re.compile(r"^\s*(\d+) & (\d+) & (.+?)\s*\\\\\s*$")
CELL_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*\$\\pm\$\s*([0-9]+(?:\.[0-9]+)?)")
HEADER_DAGMA = "DAGMA"

paper = {}  # (sem, er, scoring, metric, d) -> (mean, sd) as printed
for sem, path in SRC.items():
    for blk in re.findall(r"\\begin\{table\}.*?\\end\{table\}", open(path).read(), flags=re.S):
        m = CAPTION_RE.search(blk)
        if not m:
            continue
        _, er, scoring, metric = m.groups()
        header = next(l for l in blk.split("\n") if "$d$ & $s_0$" in l)
        names = [c.strip() for c in header.replace("\\\\", "").split("&")[2:]]
        col = names.index(HEADER_DAGMA)
        for line in blk.split("\n"):
            r = ROW_RE.match(line)
            if r:
                d, _, rest = r.groups()
                cell = [c.strip() for c in rest.split(" & ")][col]
                c = CELL_RE.search(cell)
                paper[(sem, int(er), scoring, metric, int(d))] = (float(c.group(1)), float(c.group(2)))

mine = {}
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        mine[(r["sem"], int(r["er"]), r["scoring"], r["metric"], int(r["d"]))] = (round(float(r["mean"]), 2), round(float(r["sd"]), 2))

missing = [k for k in paper if k not in mine]
extra = [k for k in mine if k not in paper]
bad = [(k, paper[k], mine[k]) for k in paper if k in mine and (abs(paper[k][0] - mine[k][0]) > 0.0051 or abs(paper[k][1] - mine[k][1]) > 0.0051)]
print(f"paper DAGMA cells: {len(paper)}; reproduced: {len(paper) - len(missing) - len(bad)}; mismatching: {len(bad)}; "
      f"in paper but not computed: {len(missing)}; computed but not in paper tables: {len(extra)}")
for b in bad[:12]:
    print("  MISMATCH", b)
for k in missing[:6]:
    print("  MISSING", k)
sys.exit(0 if not bad and not missing else 1)
