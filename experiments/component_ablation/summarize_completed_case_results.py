"""Snapshot finished linear and nonlinear ablations, one sample per row.

The generated tables contain no averages. Missing results remain blank, while a
separate CSV contains only groups with all five samples and all three methods.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
LINEAR_ROOT = PROJECT / "results/component_ablation/linear_missing_mps"
NONLINEAR_ROOT = PROJECT / "results/component_ablation/nonlinear_reference_matched_mps"
LINEAR_REFERENCE_ROOT = PROJECT / "results/smnc_rep_0807_per_m_lambda"


def case_key(row: dict) -> tuple[int, int, int, int]:
    return tuple(int(row[name]) for name in ("d", "s0", "er", "m"))


def collect(paths, variant: str):
    results = {}
    for path in paths:
        item = json.loads(path.read_text())
        key = case_key(item)
        if key in results:
            raise ValueError(f"duplicate {variant} case: {key}")
        if variant != "normalized":
            if item.get("status") != "success" or not path.with_name("result.pt").is_file():
                continue
            if item.get("variant") != variant:
                raise ValueError(f"variant mismatch: {path}")
        elif not path.with_name("result.pt").is_file():
            continue
        results[key] = (item, path)
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt_shd(value) -> str:
    return "—" if value == "" else str(int(value))


def fmt_f1(value) -> str:
    return "—" if value == "" else f"{float(value):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    policies = list(LINEAR_REFERENCE_ROOT.glob("policy_cov*"))
    if len(policies) != 1:
        raise ValueError(f"expected one linear normalized policy, got {len(policies)}")
    linear_reference = policies[0]
    linear_base = collect(
        (LINEAR_ROOT / "bounded_wg").glob("d*_er*/m=*/bounded_wg/metrics.json"),
        "bounded_wg",
    )
    linear_raw = collect(
        (LINEAR_ROOT / "closure_raw").glob("d*_er*/m=*/closure_raw/metrics.json"),
        "closure_raw",
    )
    linear_norm = collect(linear_reference.glob("d*_result/m=*/metrics.json"), "normalized")

    manifest = json.loads((NONLINEAR_ROOT / "manifest.json").read_text())
    nonlinear_reference = {case_key(item): item for item in manifest["datasets"]}
    nonlinear_base = collect(
        (NONLINEAR_ROOT / "no_cycle").glob("d*_result/m=*/metrics.json"), "no_cycle"
    )
    nonlinear_raw = collect(
        (NONLINEAR_ROOT / "closure_raw").glob("d*_result/m=*/metrics.json"),
        "closure_raw",
    )
    expected_keys = set(nonlinear_reference)
    if not (
        len(expected_keys) == 305
        and set(linear_base) == expected_keys
        and set(linear_norm) == expected_keys
        and set(nonlinear_base) == expected_keys
    ):
        raise ValueError("expected all 305 baseline and normalized cases")

    for key in linear_base.keys() & linear_raw.keys():
        base = linear_base[key][0]
        raw = linear_raw[key][0]
        if base["dataset_sha256"] != raw["dataset_sha256"] or base["seed"] != raw["seed"]:
            raise ValueError(f"linear dataset or seed mismatch: {key}")
    for variant, results in (("no_cycle", nonlinear_base), ("closure_raw", nonlinear_raw)):
        for key, (item, _) in results.items():
            reference = nonlinear_reference[key]
            if (
                item["dataset_path"] != reference["path"]
                or item["dataset_sha256"] != reference["sha256"]
                or item["reference_path"] != reference["reference_path"]
                or item["seed"] != reference["seed"]
            ):
                raise ValueError(f"nonlinear {variant} reference mismatch: {key}")

    families = {
        "linear": (linear_base, linear_raw, linear_norm, "bounded_wg"),
        "nonlinear": (nonlinear_base, nonlinear_raw, nonlinear_reference, "no_cycle"),
    }
    rows = []
    progress = []
    for family, (base_results, raw_results, normalized_results, baseline) in families.items():
        groups = sorted({key[:3] for key in normalized_results})
        if len(groups) != 61:
            raise ValueError(f"expected 61 {family} groups, got {len(groups)}")
        for d, s0, er in groups:
            keys = [(d, s0, er, m) for m in range(1, 6)]
            group_complete = all(
                key in base_results and key in raw_results and key in normalized_results
                for key in keys
            )
            progress.append(
                {
                    "family": family,
                    "d": d,
                    "s0": s0,
                    "er": er,
                    "base_variant": baseline,
                    "base_completed_m": " ".join(str(key[3]) for key in keys if key in base_results),
                    "closure_raw_completed_m": " ".join(str(key[3]) for key in keys if key in raw_results),
                    "normalized_available_m": " ".join(str(key[3]) for key in keys if key in normalized_results),
                    "five_sample_group_complete": group_complete,
                }
            )
            for key in keys:
                _, _, _, m = key
                base, base_path = base_results.get(key, (None, None))
                raw, raw_path = raw_results.get(key, (None, None))
                if family == "linear":
                    norm, norm_path = normalized_results.get(key, (None, None))
                    dataset_path = norm["dataset_path"] if norm else ""
                else:
                    ref = normalized_results.get(key)
                    norm = {"raw": ref["reference_raw"]} if ref else None
                    norm_path = Path(ref["reference_path"]) if ref else None
                    dataset_path = ref["path"] if ref else ""
                if norm_path is not None and not norm_path.is_file():
                    raise FileNotFoundError(norm_path)
                metrics = {"base": base, "closure_raw": raw, "normalized": norm}
                shd = {
                    name: float(item["raw"]["shd_directed_edgewise"])
                    for name, item in metrics.items()
                    if item is not None
                }
                f1 = {
                    name: float(item["raw"]["f1_dir"])
                    for name, item in metrics.items()
                    if item is not None
                }
                all_three = len(shd) == 3
                labels = {"base": baseline, "closure_raw": "closure_raw", "normalized": "normalized"}
                best_shd = (
                    "+".join(labels[name] for name, value in shd.items() if value == min(shd.values()))
                    if all_three
                    else ""
                )
                best_f1 = (
                    "+".join(labels[name] for name, value in f1.items() if abs(value - max(f1.values())) <= 1e-9)
                    if all_three
                    else ""
                )
                rows.append(
                    {
                        "family": family,
                        "d": d,
                        "s0": s0,
                        "er": er,
                        "m": m,
                        "base_variant": baseline,
                        "base_shd": shd.get("base", ""),
                        "base_f1": f1.get("base", ""),
                        "closure_raw_shd": shd.get("closure_raw", ""),
                        "closure_raw_f1": f1.get("closure_raw", ""),
                        "normalized_shd": shd.get("normalized", ""),
                        "normalized_f1": f1.get("normalized", ""),
                        "all_three_present": all_three,
                        "five_sample_group_complete": group_complete,
                        "best_shd": best_shd,
                        "best_f1": best_f1,
                        "dataset_path": dataset_path,
                        "base_metrics_path": str(base_path) if base_path else "",
                        "closure_raw_metrics_path": str(raw_path) if raw_path else "",
                        "normalized_metrics_path": str(norm_path) if norm_path else "",
                    }
                )

    if len(rows) != 610:
        raise ValueError(f"expected 610 family/sample rows, got {len(rows)}")
    rows.sort(key=lambda row: (row["d"], row["er"], row["family"], row["m"]))
    progress.sort(key=lambda row: (row["d"], row["er"], row["family"]))
    completed = [row for row in rows if row["five_sample_group_complete"]]

    timestamp = dt.datetime.now().astimezone()
    out_dir = args.out_dir or PROJECT / "results/component_ablation" / (
        "combined_case_by_case_" + timestamp.strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(out_dir / "all_cases.csv", rows)
    write_csv(out_dir / "complete_groups.csv", completed)
    write_csv(out_dir / "group_progress.csv", progress)

    lines = [
        "# Combined linear and nonlinear case-by-case results",
        "",
        "Snapshot: " + timestamp.isoformat(timespec="seconds"),
        "",
        "No averages are calculated. Each d/ER section has five m rows per family; — means not yet available.",
        "Linear and nonlinear are different datasets: compare methods only within the same family and sample.",
        "Linear baseline = bounded_wg (W/G decomposition); nonlinear baseline = no_cycle (not independent W/G decomposition).",
        "closure_raw = unnormalized; normalized uses each family's historical reference run.",
        "The linear normalized 0807 run differs in other solver settings, so its comparison is descriptive, not an isolated normalization effect.",
        "Nonlinear normalized is the exact replay reference. Raw directed SHD is lower-is-better; F1 is higher-is-better.",
        "Best-method columns are filled only when all three methods exist for that sample.",
        "",
    ]
    for (d, s0, er), group_rows in itertools.groupby(
        rows, key=lambda row: (row["d"], row["s0"], row["er"])
    ):
        lines.extend(
            [
                f"## d={d}, ER={er}, s0={s0}",
                "",
                "| family | m | base SHD | base F1 | closure_raw SHD | closure_raw F1 | normalized SHD | normalized F1 | best SHD | best F1 |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|:---|:---|",
            ]
        )
        for row in group_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["family"],
                        str(row["m"]),
                        fmt_shd(row["base_shd"]),
                        fmt_f1(row["base_f1"]),
                        fmt_shd(row["closure_raw_shd"]),
                        fmt_f1(row["closure_raw_f1"]),
                        fmt_shd(row["normalized_shd"]),
                        fmt_f1(row["normalized_f1"]),
                        row["best_shd"] or "—",
                        row["best_f1"] or "—",
                    ]
                )
                + " |"
            )
        lines.append("")
    (out_dir / "combined_case_by_case.md").write_text("\n".join(lines))

    summary = {
        "generated_at": timestamp.isoformat(timespec="seconds"),
        "linear": {
            "base_variant": "bounded_wg",
            "base_success": len(linear_base),
            "closure_raw_success": len(linear_raw),
            "normalized_available": len(linear_norm),
            "complete_groups": sum(
                row["family"] == "linear" and row["five_sample_group_complete"] for row in progress
            ),
            "all_three_case_rows": sum(
                row["family"] == "linear" and row["all_three_present"] for row in rows
            ),
        },
        "nonlinear": {
            "base_variant": "no_cycle",
            "base_success": len(nonlinear_base),
            "closure_raw_success": len(nonlinear_raw),
            "normalized_available": len(nonlinear_reference),
            "complete_groups": sum(
                row["family"] == "nonlinear" and row["five_sample_group_complete"]
                for row in progress
            ),
            "all_three_case_rows": sum(
                row["family"] == "nonlinear" and row["all_three_present"] for row in rows
            ),
        },
        "rows_all_cases": len(rows),
        "rows_complete_groups": len(completed),
        "files": [
            "combined_case_by_case.md",
            "all_cases.csv",
            "complete_groups.csv",
            "group_progress.csv",
            "snapshot.json",
        ],
    }
    (out_dir / "snapshot.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
