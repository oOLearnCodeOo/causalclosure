#!/usr/bin/env python3
"""Save four-method tables at shared output thresholds, soft mu=0.01.

Reads the immutable, matrix-verified threshold scan; does not train models.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.order_weight.tables import workbook, write_csv

METHODS = {
    "baseline": "baseline", "hard": "hard",
    "soft_both_0p01": "soft", "hard_soft_0p01": "hard_soft",
}
LABELS = {"baseline": "Baseline", "hard": "Hard-only",
          "soft": "Soft-only", "hard_soft": "Hard+Soft"}
PAIRS = (("soft", "baseline"), ("hard_soft", "hard"), ("soft", "hard"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_cell(row, method):
    return (f"{row[method + '_f1']:.4f} ± {row[method + '_f1_sd']:.4f} / "
            f"{row[method + '_shd']:.1f} ± {row[method + '_shd_sd']:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--runs", type=Path,
                        help="Rebuild from a published per-replicate CSV.")
    parser.add_argument("--thresholds", type=float, nargs="+", choices=(.3, .5, .6),
                        default=[.5, .6], help="Shared output thresholds (default: 0.5 0.6).")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results/order_weight_full/fixed_0p5_0p6")
    args = parser.parse_args()
    thresholds = sorted(set(args.thresholds))
    threshold_text = "、".join(str(t) for t in thresholds)
    source = args.source
    if args.runs is not None:
        source = args.runs.resolve().parent
    elif source is None:
        pointer = ROOT / "results/order_weight_full/threshold_all/latest_complete.json"
        source = Path(json.loads(pointer.read_text())["snapshot"])
    source = source.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite existing results: {out}")
    source_file = args.runs.resolve() if args.runs is not None else source / "runs.csv"
    source_hash = digest(source_file)
    if args.runs is None:
        metadata = json.loads((source / "summary.json").read_text())
        assert source_hash == metadata["runs_sha256"]
        assert metadata["expected_fits"] == metadata["completed_fits"] == 3660
        assert not metadata["issues"] and not metadata["pending"]
    runs = []
    with source_file.open(encoding="utf-8-sig") as handle:
        for original in csv.DictReader(handle):
            if original["condition"] not in METHODS or float(original["threshold"]) not in thresholds:
                continue
            row = dict(original)
            for key in ("d", "er", "m", "tp", "fp", "fn", "predicted_edges"):
                row[key] = int(row[key])
            for key in ("threshold", "f1", "shd", "precision", "recall"):
                row[key] = float(row[key])
            for key in ("pilot_selected", "is_dag"):
                assert row[key] in ("True", "False")
                row[key] = row[key] == "True"
            tp, fp, fn = (row[k] for k in ("tp", "fp", "fn"))
            assert abs(row["f1"] - 2 * tp / (2 * tp + fp + fn)) < 1e-12
            assert row["shd"] == fp + fn and row["predicted_edges"] == tp + fp
            assert row["is_dag"]
            row["method"] = METHODS[row["condition"]]
            row["mu_order"] = .01 if row["method"] in ("soft", "hard_soft") else 0.
            runs.append(row)
    runs.sort(key=lambda r: (r["preprocess"], r["threshold"], r["er"], r["d"], r["m"], r["method"]))
    assert len(runs) == 2440 * len(thresholds)
    assert len({(r["preprocess"], r["dataset_id"], r["condition"], r["threshold"]) for r in runs}) == len(runs)
    groups = defaultdict(lambda: defaultdict(list))
    for row in runs:
        groups[row["preprocess"], row["threshold"], row["er"], row["d"]][row["method"]].append(row)
    setting_rows = []
    for (pre, threshold, er, d), arms in sorted(groups.items()):
        assert set(arms) == set(METHODS.values())
        for arm in arms.values():
            assert len(arm) == 5 and {r["m"] for r in arm} == {1, 2, 3, 4, 5}
        row = dict(preprocess=pre, threshold=threshold, soft_mu_order=.01, er=er, d=d, n=5)
        for method, arm in arms.items():
            for score in ("f1", "shd"):
                row[f"{method}_{score}"] = mean(r[score] for r in arm)
                row[f"{method}_{score}_sd"] = stdev(r[score] for r in arm)
            for score in ("tp", "fp", "fn", "predicted_edges"):
                row[f"{method}_{score}"] = mean(r[score] for r in arm)
        for a, b in PAIRS:
            prefix = f"{a}_vs_{b}"
            row[prefix + "_f1_gain_pp"] = 100 * (row[a + "_f1"] - row[b + "_f1"])
            row[prefix + "_shd_reduction"] = row[b + "_shd"] - row[a + "_shd"]
            row[prefix + "_both_better"] = (row[prefix + "_f1_gain_pp"] > 1e-9
                                            and row[prefix + "_shd_reduction"] > 1e-9)
        setting_rows.append(row)
    assert len(setting_rows) == 122 * len(thresholds)
    summaries, er_summaries = [], []
    sheets = {}
    out.mkdir(parents=True, exist_ok=True)
    for pre in ("raw", "standardize"):
        for threshold in thresholds:
            selected = [r for r in setting_rows if r["preprocess"] == pre and r["threshold"] == threshold]
            assert len(selected) == 61
            tag = f"t{threshold:.1f}".replace(".", "p")
            folder = out / pre / tag
            folder.mkdir(parents=True)
            write_csv(folder / "results.csv", selected)
            sheets[f"{pre}_{tag}"] = selected
            lines = [f"# {pre}：共同输出阈值 {threshold}，soft μ_order=0.01", "",
                     "四种方法均使用本页的输出阈值。每格为F1均值 ± 样本标准差 / SHD均值 ± 样本标准差；每个d/ER含5次重复。",
                     "ΔF1为百分点，SHD减少=Hard-only SHD−Hard+Soft SHD；两列正值均表示改善。所有设置均保留，包括变差的设置。", "",
                     "[CSV完整指标](results.csv) · [总表](../../comparison.xlsx)", "",
                     "| ER | d | n | Baseline | Hard-only | Soft-only | Hard+Soft | H+S ΔF1 | H+S SHD减少 |",
                     "|---:|---:|---:|---|---|---|---|---:|---:|"]
            for r in selected:
                cells = " | ".join(table_cell(r, m) for m in LABELS)
                lines.append(f"| {r['er']} | {r['d']} | 5 | {cells} | "
                             f"{r['hard_soft_vs_hard_f1_gain_pp']:+.2f} | {r['hard_soft_vs_hard_shd_reduction']:+.1f} |")
            (folder / "report.md").write_text("\n".join(lines) + "\n")
            for a, b in PAIRS:
                prefix = f"{a}_vs_{b}"
                base = dict(preprocess=pre, threshold=threshold, comparison=f"{LABELS[a]} vs {LABELS[b]}")
                summaries.append(dict(**base, settings=61,
                    f1_better=sum(r[prefix + "_f1_gain_pp"] > 1e-9 for r in selected),
                    shd_better=sum(r[prefix + "_shd_reduction"] > 1e-9 for r in selected),
                    both_better=sum(r[prefix + "_both_better"] for r in selected),
                    median_f1_gain_pp=median(r[prefix + "_f1_gain_pp"] for r in selected),
                    median_shd_reduction=median(r[prefix + "_shd_reduction"] for r in selected)))
                for er in (2, 4, 5, 6, 7, 8):
                    subset = [r for r in selected if r["er"] == er]
                    er_summaries.append(dict(**base, er=er, settings=len(subset),
                        both_better=sum(r[prefix + "_both_better"] for r in subset)))
    protocol = [
        {"item": "mu_order", "value": "Baseline/Hard-only=0; Soft-only/Hard+Soft=0.01; mu_init=0.3."},
        {"item": "threshold", "value": f"All four final matrices use W_mag_est >= t together, for t in {thresholds}."},
        {"item": "data", "value": "Raw and standardize separately; 61 d/ER settings x 5 matched replicates; no retraining."},
        {"item": "metrics", "value": "F1=2TP/(2TP+FP+FN); SHD=FP+FN; a reversed edge counts twice."},
        {"item": "uncertainty", "value": "Per-setting mean and sample SD across 5 replicates. Wins require both means strictly better."},
        {"item": "interpretation", "value": "Exploratory ground-truth scan, not independent validation or a significance test. Includes the early d60/ER5 m1 pilot."},
        {"item": "source", "value": str(source_file)},
        {"item": "source_sha256", "value": source_hash},
    ]
    write_csv(out / "runs.csv", runs)
    write_csv(out / "summary.csv", setting_rows)
    write_csv(out / "comparisons.csv", summaries)
    write_csv(out / "by_er.csv", er_summaries)
    workbook(out / "comparison.xlsx", {"Protocol": protocol, **sheets,
             "Comparisons": summaries, "By_ER": er_summaries, "Replicates": runs})
    lines = [f"# μ_order=0.01：共同阈值{threshold_text}的保留结果", "",
             f"Baseline、Hard-only、Soft-only、Hard+Soft的最终矩阵分别共同使用{threshold_text}阈值。Raw和标准化分开；61个d/ER设置，每个5次重复。",
             "Baseline和Hard-only不使用soft惩罚；Soft-only与Hard+Soft的μ_order=0.01。所有方法μ_init=0.3。", "",
             f"[合并Excel](comparison.xlsx) · [{len(setting_rows)}行逐设置总表](summary.csv) · [{len(runs)}条逐重复结果](runs.csv)", "",
             "| 数据 | 输出阈值 | 明细表 | CSV |", "|---|---:|---|---|"]
    for pre in ("raw", "standardize"):
        for threshold in thresholds:
            tag = f"t{threshold:.1f}".replace(".", "p")
            lines.append(f"| {pre} | {threshold} | [全部d/ER]({pre}/{tag}/report.md) | [完整指标]({pre}/{tag}/results.csv) |")
    lines += ["", "## F1提高且SHD降低的设置数", "",
              "| 数据 | 阈值 | Soft vs Baseline | Hard+Soft vs Hard | Soft vs Hard |",
              "|---|---:|---:|---:|---:|"]
    for pre in ("raw", "standardize"):
        for threshold in thresholds:
            values = [r["both_better"] for r in summaries if r["preprocess"] == pre and r["threshold"] == threshold]
            lines.append(f"| {pre} | {threshold} | " + " | ".join(f"{v}/61" for v in values) + " |")
    lines += ["", "表格保留全部变好、持平和变差的设置。阈值之间的相对优势变化不等于绝对恢复效果改善。",
              "这是使用真实图的探索性阈值比较，胜出数量不代表统计显著性或独立验证。", "",
              "SHD采用FP+FN（反向边计两次）；F1和SHD在每次重复中计算，再按d/ER汇总。", "",
              "本地保留的0.3参考：`results/order_weight_full/threshold_all/20261105_054757/fixed_0p3/`。",
              "本地源矩阵核验：`results/order_weight_full/threshold_compare/20261105_105717/validation.json`。", ""]
    (out / "report.md").write_text("\n".join(lines))
    validation = dict(created=datetime.now(ZoneInfo("America/Phoenix")).isoformat(),
        source=str(source), source_runs_sha256=source_hash, script_sha256=digest(Path(__file__)),
        thresholds=thresholds, soft_mu_order=.01, per_setting_rows=len(setting_rows), per_replicate_rows=len(runs),
        settings_per_table=61, replicates_per_setting=5, all_output_graphs_are_dags=True,
        per_replicate_counts_and_metrics_checked=True, duplicate_keys=False)
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps({"output": str(out), **validation}, indent=2))


if __name__ == "__main__":
    main()
