"""Aggregate per-dataset metrics.json files into mean +- sd rows in the paper's compact-table convention.

Convention (calibrated on DAGMA d=100, ER=4, RAW dSHD = 48.00 +- 41.36, see check_dagma_against_tables.py):
  dSHD   = fp_dir + fn_dir                       (an orientation reversal counts as two edits)
  F1-dir = 2 tp_dir / (2 tp_dir + fp_dir + fn_dir)
  mean and sample standard deviation (ddof=1) over the 5 datasets m=1..5 of each (d, s0, ER) setting.
RAW reads the "raw" block and TOPK the "topk" block of every metrics.json.

Usage:  python3 aggregate_from_metrics.py <results_root> <sem> <method_label> <out.csv>
  <results_root>  directory searched recursively for metrics.json (one method, one SEM family)
"""
import csv
import glob
import json
import statistics
import sys
from collections import defaultdict


def dshd(b):
    return float(b["fp_dir"] + b["fn_dir"])


def f1_dir(b):
    tp, fp, fn = b["tp_dir"], b["fp_dir"], b["fn_dir"]
    return 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def main(root, sem, method, out):
    files = sorted(glob.glob(root.rstrip("/") + "/**/metrics.json", recursive=True))
    by_cell = defaultdict(dict)  # (d, s0, er) -> {m: record}
    for f in files:
        r = json.load(open(f))
        key = (int(r["d"]), int(r["s0"]), int(r["er"]))
        m = int(r["m"])
        assert m not in by_cell[key], ("duplicate dataset", f, key, m)
        by_cell[key][m] = r
    rows = []
    for (d, s0, er), recs in sorted(by_cell.items()):
        for scoring, block in (("RAW", "raw"), ("TOPK", "topk")):
            for metric, fn in (("dSHD", dshd), ("F1-dir", f1_dir)):
                vals = [fn(recs[m][block]) for m in sorted(recs)]
                sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
                rows.append({"sem": sem, "method": method, "d": d, "s0": s0, "er": er, "scoring": scoring,
                             "metric": metric, "mean": statistics.fmean(vals), "sd": sd, "n": len(vals)})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sizes = sorted({len(v) for v in by_cell.values()})
    print(f"{method} {sem}: {len(files)} metrics.json files, {len(by_cell)} settings, datasets per setting {sizes}, wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
