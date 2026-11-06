#!/usr/bin/env python3
"""Describe completed Sachs paired runs; report fixed cutoffs without choosing one."""
from __future__ import annotations

import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runners/sachs"))
from run_sachs_nonlinear_new import (  # noqa: E402
    eval_metrics, hard_adj_topk_global, load_order_csv_tensors,
)


def closure(graph):
    reach = graph.copy()
    for k in range(len(reach)):
        reach |= reach[:, k, None] & reach[None, k, :]
    return reach


def shortest_path(graph, source, target, names):
    """One shortest directed path, breaking ties by saved variable order."""
    queue = deque([(source, [source])])
    visited = {source}
    while queue:
        node, path = queue.popleft()
        if node == target:
            return [names[i] for i in path]
        for nxt in np.flatnonzero(graph[node]).tolist():
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: " -> ".join(value) if isinstance(value, list) else value
                             for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Default: OUT_ROOT/graph_analysis; must not exist.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline-variant", default="no_order")
    parser.add_argument("--positive-variant", default="positive_only",
                        help="Override only to inspect an archived comparison.")
    args = parser.parse_args()
    root = args.out_root.resolve()
    out = args.output_dir.resolve() if args.output_dir else root / "graph_analysis"
    if out.exists():
        parser.error(f"Output exists; choose a fresh --output-dir: {out}")
    variants = [args.baseline_variant, args.positive_variant]
    if variants[0] == variants[1]:
        parser.error("Baseline and positive variants must differ")
    paths = {v: root / v / f"dataset=all_seed={args.seed}" / "result.pt" for v in variants}
    records = {v: torch.load(p, map_location="cpu", weights_only=False) for v, p in paths.items()}
    names = list(records[variants[0]]["var_names"])
    truth = records[variants[0]]["W_true"].numpy() != 0
    if len(names) != 11 or truth.shape != (11, 11) or int(truth.sum()) != 17:
        raise ValueError("Expected the 11-variable, 17-edge Sachs reference")
    for v, record in records.items():
        if list(record["var_names"]) != names or not np.array_equal(record["W_true"].numpy() != 0, truth):
            raise ValueError(f"Variable order or ground truth differs in {v}")
        for key in ("A_est", "W_mag_est"):
            value = record[key].numpy()
            if value.shape != truth.shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} in {v}")

    cue_dir = ROOT / "data/sachs/Data Files/order_cue_sanity_check_17edge"
    cue_o, cue_m = cue_dir / "balanced_12_O.csv", cue_dir / "balanced_12_M.csv"
    O, M, _ = load_order_csv_tensors(cue_o, cue_m, names, device=torch.device("cpu"))
    cue_mask = ((O > 0) & (M > 0)).numpy()
    if int(cue_mask.sum()) != 12:
        raise ValueError("Expected exactly 12 positive intervention cues")
    cue_pairs = list(zip(*np.where(cue_mask)))
    true_reach = closure(truth)
    offdiag = ~np.eye(len(names), dtype=bool)
    graphs = {}
    for v, record in records.items():
        weights = record["W_mag_est"].abs()
        graphs[v] = {"raw_saved": record["A_est"].numpy() != 0}
        for threshold in (0.1, 0.2, 0.3, 0.4, 0.5):
            graphs[v][f"threshold_{threshold:.1f}"] = weights.numpy() >= threshold
        graphs[v]["topk17"] = hard_adj_topk_global(weights, 17).numpy() != 0
        for graph in graphs[v].values():
            np.fill_diagonal(graph, False)

    metric_rows, cue_rows, shortcut_rows, change_rows = [], [], [], []
    for v in variants:
        for evaluation, graph in graphs[v].items():
            reach = closure(graph)
            metrics = eval_metrics(truth, graph)
            precision, recall = metrics["precision"], metrics["recall"]
            metric_rows.append({"variant": v, "evaluation": evaluation, **metrics,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "positive_cues_reached": int(reach[cue_mask].sum()),
                "reverse_cue_paths": int(reach.T[cue_mask].sum()),
                "direct_cue_false_positive_shortcuts": int((graph & cue_mask & ~truth & true_reach).sum()),
                "closure_hamming_offdiag": int(((reach != true_reach) & offdiag).sum()),
                "is_dag": not bool(np.diag(reach).any())})
            for i, j in cue_pairs:
                row = {"variant": v, "evaluation": evaluation, "source": names[i], "target": names[j],
                    "reachable": bool(reach[i, j]), "shortest_path": shortest_path(graph, i, j, names),
                    "reverse_reachable": bool(reach[j, i]),
                    "reverse_shortest_path": shortest_path(graph, j, i, names),
                    "has_direct_edge": bool(graph[i, j]), "is_true_direct_edge": bool(truth[i, j]),
                    "true_shortest_path": shortest_path(truth, i, j, names),
                    "direct_false_positive_shortcut": bool(graph[i, j] and not truth[i, j] and true_reach[i, j])}
                cue_rows.append(row)
                if row["direct_false_positive_shortcut"]:
                    shortcut_rows.append(row.copy())

    before, after = variants
    change_fields = ["evaluation", "change", "source", "target", "is_true_direct_edge",
                     "is_positive_cue", "true_forward_reachable", "true_reverse_reachable",
                     "is_ancestral_shortcut", "true_shortest_path", "baseline_weight", "positive_weight"]
    for evaluation in graphs[before]:
        old, new = graphs[before][evaluation], graphs[after][evaluation]
        for action, changed in (("added", new & ~old), ("removed", old & ~new)):
            for i, j in zip(*np.where(changed)):
                change_rows.append({"evaluation": evaluation, "change": action, "source": names[i], "target": names[j],
                    "is_true_direct_edge": bool(truth[i, j]), "is_positive_cue": bool(cue_mask[i, j]),
                    "true_forward_reachable": bool(true_reach[i, j]), "true_reverse_reachable": bool(true_reach[j, i]),
                    "is_ancestral_shortcut": bool(not truth[i, j] and true_reach[i, j]),
                    "true_shortest_path": shortest_path(truth, i, j, names),
                    "baseline_weight": float(records[before]["W_mag_est"][i, j]),
                    "positive_weight": float(records[after]["W_mag_est"][i, j])})

    input_paths = list(paths.values()) + [cue_o, cue_m, Path(__file__)]
    report = {"baseline_variant": before, "positive_variant": after, "seed": args.seed,
        "var_names": names, "positive_cue_count": len(cue_pairs),
        "definitions": {
            "raw_saved": "Saved A_est, with its original configured threshold.",
            "fixed_thresholds": "abs(W_mag_est) >= cutoff; diagonal excluded. All five cutoffs reported; none selected.",
            "topk17": "Canonical runner top-k function applied to W_mag_est on CPU; 17 edges use known reference count.",
            "direct_false_positive_shortcut": "A predicted direct cue edge absent from reference adjacency but present in reference reachability.",
            "shortest_path": "One shortest directed path in saved variable order; null means unreachable.",
            "scope": "Descriptive single-seed analysis of curated intervention cues; no retraining or threshold selection."},
        "configs": {v: records[v]["cfg"] for v in variants},
        "input_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths},
        "graph_metrics": metric_rows, "cue_paths": cue_rows,
        "direct_cue_false_positive_shortcuts": shortcut_rows, "edge_changes": change_rows}
    out.mkdir(parents=True)
    (out / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv(out / "graph_metrics.csv", metric_rows, list(metric_rows[0]))
    write_csv(out / "cue_paths.csv", cue_rows, list(cue_rows[0]))
    write_csv(out / "direct_cue_false_positive_shortcuts.csv", shortcut_rows, list(cue_rows[0]))
    write_csv(out / "edge_changes.csv", change_rows, change_fields)
    print(json.dumps({"saved_to": str(out), "raw_metrics": [r for r in metric_rows if r["evaluation"] == "raw_saved"]}, indent=2))


if __name__ == "__main__":
    main()
