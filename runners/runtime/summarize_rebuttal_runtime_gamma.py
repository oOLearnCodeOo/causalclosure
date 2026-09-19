#!/usr/bin/env python3
"""Summarize manuscript DAGMA accuracy, matched runtimes, and SMNC gamma runs.

The normalized SMNC F1 field is ``raw_f1_dir``.  Gamma sensitivity is
reported for both directed SHD and directed F1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SETTING_RE = re.compile(r"d(?P<d>\d+)_s0?(?P<s0>\d+)_er(?P<er>\d+)", re.I)
GAMMA_RE = re.compile(r"^gamma(?P<gamma>\d+(?:p\d+)?)$", re.I)
RAW_SECTION_RE = re.compile(
    r"\[RAW\]\s+mean/std over m(?P<body>.*?)(?=\n\s*\[TOPK\]|\Z)", re.I | re.S
)
STAT_RE_TEMPLATE = r"^\s*{metric}\s+mean=(?P<mean>[-+0-9.eE]+)\s+std=(?P<std>[-+0-9.eE]+)\s*$"

LONG_FIELDS = (
    "method", "d", "s0", "er", "m", "gamma", "runtime_fit_sec",
    "raw_dshd", "raw_f1_dir", "device", "config_hash", "status", "source_file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create rebuttal tables for DAGMA/SMNC runtime and SMNC gamma sensitivity."
    )
    parser.add_argument(
        "--dagma-accuracy-dir", type=Path, action="append", default=[],
        help="DAGMA manuscript-result directory containing run.log; repeat per setting.",
    )
    parser.add_argument(
        "--dagma-runtime-dir", type=Path, action="append", default=[],
        help="Device-matched DAGMA runtime directory; repeat per setting.",
    )
    parser.add_argument(
        "--smnc-dir", type=Path, action="append", default=[],
        help="SMNC directory containing gamma*/ subdirectories; repeat per setting.",
    )
    parser.add_argument(
        "--current-runs-csv", type=Path,
        help="Optional normalized input for a dry/rebuild run; replaces runtime/SMNC discovery.",
    )
    parser.add_argument(
        "--dagma-accuracy-summary-csv", type=Path,
        help="Optional existing structural summary; replaces DAGMA run.log parsing.",
    )
    parser.add_argument("--standard-gamma", type=float, default=1.0)
    parser.add_argument(
        "--expected-gammas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5]
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def finite_float(value: Any, field: str, source: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field}={value!r} in {source}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {field}={value!r} in {source}")
    return result


def integer(value: Any, field: str, source: Any) -> int:
    result = finite_float(value, field, source)
    rounded = round(result)
    if abs(result - rounded) > 1e-9:
        raise ValueError(f"Expected integer {field}, got {value!r} in {source}")
    return int(rounded)


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("Cannot summarize an empty sequence")
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def setting_from_path(path: Path) -> tuple[int, int, int]:
    match = SETTING_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot parse d/s0/er from directory name: {path}")
    return tuple(int(match.group(name)) for name in ("d", "s0", "er"))  # type: ignore[return-value]


def gamma_from_name(name: str) -> float | None:
    match = GAMMA_RE.fullmatch(name)
    return None if match is None else float(match.group("gamma").replace("p", "."))


def read_dict_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return [dict(row) for row in reader]


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_payload_rows(directory: Path) -> list[dict[str, Any]]:
    metrics = sorted(directory.glob("runs/**/metrics.json"))
    if metrics:
        rows: list[dict[str, Any]] = []
        for path in metrics:
            payload = json.loads(path.read_text(encoding="utf-8"))
            row = payload.get("csv_row")
            if not isinstance(row, Mapping):
                raise ValueError(f"Missing object payload['csv_row'] in {path}")
            normalized = dict(row)
            normalized["source_file"] = str(path)
            rows.append(normalized)
        return rows

    per_run = directory / "per_run.csv"
    if not per_run.is_file():
        raise FileNotFoundError(f"No runs/**/metrics.json or per_run.csv under {directory}")
    rows = read_dict_csv(per_run)
    for line, row in enumerate(rows, start=2):
        row["source_file"] = f"{per_run}:row{line}"
    return rows


def first_present(raw: Mapping[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if raw.get(name) not in (None, ""):
            return raw[name]
    return None


def normalize_run(raw: Mapping[str, Any], method: str, gamma: float | None) -> dict[str, Any]:
    source = raw.get("source_file", "input row")
    dshd = first_present(raw, ("raw_dshd", "raw_shd_directed_edgewise"))
    f1_dir = raw.get("raw_f1_dir")
    required = {
        "d": raw.get("d"), "s0": raw.get("s0"), "er": raw.get("er"),
        "m": raw.get("m"), "runtime_fit_sec": raw.get("runtime_fit_sec"),
        "raw dSHD": dshd, "raw_f1_dir": f1_dir,
    }
    missing = [name for name, value in required.items() if value in (None, "")]
    if missing:
        raise ValueError(f"Missing required field(s) {missing} in {source}")
    return {
        "method": method,
        "d": integer(raw["d"], "d", source),
        "s0": integer(raw["s0"], "s0", source),
        "er": integer(raw["er"], "er", source),
        "m": integer(raw["m"], "m", source),
        "gamma": gamma,
        "runtime_fit_sec": finite_float(raw["runtime_fit_sec"], "runtime_fit_sec", source),
        "raw_dshd": finite_float(dshd, "raw dSHD", source),
        "raw_f1_dir": finite_float(f1_dir, "raw_f1_dir", source),
        "device": str(raw.get("device", "")),
        "config_hash": str(raw.get("config_hash", "")),
        "status": str(raw.get("status", "ok")).strip().lower(),
        "source_file": str(source),
    }


def collect_discovered_runs(
    dagma_dirs: Sequence[Path], smnc_dirs: Sequence[Path]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for directory in dagma_dirs:
        for raw in load_payload_rows(directory.expanduser().resolve()):
            rows.append(normalize_run(raw, "dagma_runtime", None))
    for directory in smnc_dirs:
        directory = directory.expanduser().resolve()
        gamma_dirs = sorted(
            ((gamma_from_name(p.name), p) for p in directory.iterdir() if p.is_dir()),
            key=lambda item: (-1.0 if item[0] is None else item[0]),
        )
        gamma_dirs = [(gamma, path) for gamma, path in gamma_dirs if gamma is not None]
        if not gamma_dirs:
            raise ValueError(f"No gamma* directories under {directory}")
        for gamma, gamma_dir in gamma_dirs:
            for raw in load_payload_rows(gamma_dir):
                rows.append(normalize_run(raw, "smnc", float(gamma)))
    return rows


def load_normalized_runs(path: Path) -> list[dict[str, Any]]:
    raw_rows = read_dict_csv(path)
    if not raw_rows:
        raise ValueError(f"No rows in {path}")
    field_names = set(raw_rows[0])
    if "raw_f1_dir" not in field_names:
        raise ValueError(
            f"Expected field 'raw_f1_dir' in {path}; available fields: {sorted(field_names)}"
        )
    rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        method_token = str(raw.get("method", "")).strip().lower()
        if method_token not in {"dagma_runtime", "smnc"}:
            raise ValueError(f"Unexpected method={method_token!r} in {path}")
        gamma = None
        if method_token == "smnc":
            gamma = finite_float(raw.get("gamma"), "gamma", path)
        rows.append(normalize_run(raw, method_token, gamma))
    return rows


def check_duplicate_runs(rows: Sequence[Mapping[str, Any]]) -> None:
    seen: dict[tuple[Any, ...], str] = {}
    for row in rows:
        key = tuple(row[name] for name in ("method", "d", "s0", "er", "m", "gamma"))
        if key in seen:
            raise ValueError(f"Duplicate run {key}: {seen[key]} and {row['source_file']}")
        seen[key] = str(row["source_file"])


def parse_raw_stat(body: str, metric: str, source: Path) -> tuple[float, float]:
    pattern = re.compile(STAT_RE_TEMPLATE.format(metric=re.escape(metric)), re.M)
    match = pattern.search(body)
    if not match:
        raise ValueError(f"Missing RAW {metric} mean/std in {source}")
    return float(match.group("mean")), float(match.group("std"))


def parse_dagma_accuracy_dirs(directories: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for directory in directories:
        directory = directory.expanduser().resolve()
        log = directory / "run.log"
        if not log.is_file():
            raise FileNotFoundError(log)
        section = RAW_SECTION_RE.search(log.read_text(encoding="utf-8", errors="replace"))
        if not section:
            raise ValueError(f"Missing '[RAW] mean/std over m' section in {log}")
        d, s0, er = setting_from_path(directory)
        dshd_mean, dshd_std = parse_raw_stat(section.group("body"), "shd_directed_edgewise", log)
        f1_mean, f1_std = parse_raw_stat(section.group("body"), "f1_dir", log)
        rows.append({
            "d": d, "s0": s0, "er": er,
            "dagma_dshd_mean": dshd_mean, "dagma_dshd_std": dshd_std,
            "dagma_f1_dir_mean": f1_mean, "dagma_f1_dir_std": f1_std,
            "dagma_accuracy_source": str(log),
        })
    return rows


def load_accuracy_summary(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in read_dict_csv(path):
        source = raw.get("dagma_accuracy_source", path)
        rows.append({
            "d": integer(raw.get("d"), "d", path),
            "s0": integer(raw.get("s0"), "s0", path),
            "er": integer(raw.get("er"), "er", path),
            "dagma_dshd_mean": finite_float(raw.get("dagma_dshd_mean"), "dagma_dshd_mean", path),
            "dagma_dshd_std": finite_float(raw.get("dagma_dshd_std"), "dagma_dshd_std", path),
            "dagma_f1_dir_mean": finite_float(raw.get("dagma_f1_dir_mean"), "dagma_f1_dir_mean", path),
            "dagma_f1_dir_std": finite_float(raw.get("dagma_f1_dir_std"), "dagma_f1_dir_std", path),
            "dagma_accuracy_source": str(source),
        })
    return rows


def structural_summary(
    accuracy: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]], standard_gamma: float
) -> list[dict[str, Any]]:
    smnc: dict[tuple[int, int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in runs:
        if (row["method"] == "smnc" and row["status"] == "ok" and
                math.isclose(float(row["gamma"]), standard_gamma, abs_tol=1e-12)):
            smnc[(row["d"], row["s0"], row["er"])].append(row)
    result: list[dict[str, Any]] = []
    for dagma in sorted(accuracy, key=lambda r: (r["d"], r["s0"], r["er"])):
        key = (dagma["d"], dagma["s0"], dagma["er"])
        group = smnc.get(key, [])
        if not group:
            raise ValueError(f"No SMNC gamma={standard_gamma:g} runs for setting {key}")
        d_mean, d_std = mean_std([float(row["raw_dshd"]) for row in group])
        f_mean, f_std = mean_std([float(row["raw_f1_dir"]) for row in group])
        result.append({
            **dict(dagma), "standard_gamma": standard_gamma, "n_smnc_runs": len(group),
            "smnc_dshd_mean": d_mean, "smnc_dshd_std": d_std,
            "smnc_f1_dir_mean": f_mean, "smnc_f1_dir_std": f_std,
        })
    return result


def runtime_tables(
    runs: Sequence[Mapping[str, Any]], standard_gamma: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    dagma = {(r["d"], r["s0"], r["er"], r["m"]): r for r in runs
             if r["method"] == "dagma_runtime" and r["status"] == "ok"}
    smnc = {(r["d"], r["s0"], r["er"], r["m"]): r for r in runs
            if r["method"] == "smnc" and r["status"] == "ok" and
            math.isclose(float(r["gamma"]), standard_gamma, abs_tol=1e-12)}
    warnings = [f"No SMNC runtime match for DAGMA key {key}" for key in sorted(set(dagma) - set(smnc))]
    warnings += [f"No DAGMA runtime match for SMNC key {key}" for key in sorted(set(smnc) - set(dagma))]
    per_run: list[dict[str, Any]] = []
    for d, s0, er, m in sorted(set(dagma) & set(smnc)):
        dr, sr = dagma[(d, s0, er, m)], smnc[(d, s0, er, m)]
        per_run.append({
            "d": d, "s0": s0, "er": er, "m": m,
            "dagma_runtime_fit_sec": dr["runtime_fit_sec"],
            "smnc_runtime_fit_sec": sr["runtime_fit_sec"],
            "dagma_device": dr["device"], "smnc_device": sr["device"],
        })
    grouped: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in per_run:
        grouped[(row["d"], row["s0"], row["er"])].append(row)
    summary: list[dict[str, Any]] = []
    for (d, s0, er), group in sorted(grouped.items()):
        dm, ds = mean_std([float(r["dagma_runtime_fit_sec"]) for r in group])
        sm, ss = mean_std([float(r["smnc_runtime_fit_sec"]) for r in group])
        summary.append({
            "d": d, "s0": s0, "er": er, "n_paired": len(group),
            "dagma_runtime_mean_sec": dm, "dagma_runtime_std_sec": ds,
            "smnc_runtime_mean_sec": sm, "smnc_runtime_std_sec": ss,
            "dagma_device": ";".join(sorted({str(r["dagma_device"]) for r in group})),
            "smnc_device": ";".join(sorted({str(r["smnc_device"]) for r in group})),
        })
    return per_run, summary, warnings


def gamma_tables(
    runs: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_run = [{
        "d": r["d"], "s0": r["s0"], "er": r["er"], "m": r["m"],
        "gamma": r["gamma"], "dshd": r["raw_dshd"], "f1_dir": r["raw_f1_dir"],
    } for r in runs if r["method"] == "smnc" and r["status"] == "ok"]
    per_run.sort(key=lambda r: (r["d"], r["s0"], r["er"], r["gamma"], r["m"]))
    grouped: dict[tuple[int, int, int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in per_run:
        grouped[(row["d"], row["s0"], row["er"], float(row["gamma"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (d, s0, er, gamma), group in sorted(grouped.items()):
        d_values = [float(r["dshd"]) for r in group]
        f_values = [float(r["f1_dir"]) for r in group]
        dm, ds = mean_std(d_values)
        fm, fs = mean_std(f_values)
        summary.append({
            "d": d, "s0": s0, "er": er, "gamma": gamma, "n_runs": len(group),
            "dshd_mean": dm, "dshd_std": ds, "dshd_min": min(d_values), "dshd_max": max(d_values),
            "f1_dir_mean": fm, "f1_dir_std": fs,
            "f1_dir_min": min(f_values), "f1_dir_max": max(f_values),
        })
    return per_run, summary


def pm(mean: Any, std: Any, decimals: int) -> str:
    return f"${float(mean):.{decimals}f}\\pm{float(std):.{decimals}f}$"


def gamma_markdown_table(
    summary: Sequence[Mapping[str, Any]], expected_gammas: Sequence[float],
    mean_field: str, std_field: str, decimals: int,
) -> list[str]:
    lookup = {(r["d"], r["s0"], r["er"], round(float(r["gamma"]), 12)): r for r in summary}
    settings = sorted({(r["d"], r["s0"], r["er"]) for r in summary})
    gammas = [round(float(gamma), 12) for gamma in expected_gammas]
    lines = [
        "| Setting | " + " | ".join(f"$\\gamma={gamma:g}$" for gamma in gammas) + " |",
        "|---|" + "---:|" * len(gammas),
    ]
    for d, s0, er in settings:
        cells = []
        for gamma in gammas:
            row = lookup.get((d, s0, er, gamma))
            cells.append("--" if row is None else pm(row[mean_field], row[std_field], decimals))
        lines.append(f"| $d={d},\\ s_0={s0}$ | " + " | ".join(cells) + " |")
    return lines


def markdown_tables(
    structural: Sequence[Mapping[str, Any]], runtime: Sequence[Mapping[str, Any]],
    gamma: Sequence[Mapping[str, Any]], expected_gammas: Sequence[float],
) -> str:
    lines = [
        "### Structural accuracy", "",
        "| Setting | DAGMA dSHD | SMNC dSHD | DAGMA F1-dir | SMNC F1-dir |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in structural:
        lines.append(
            f"| $d={r['d']},\\ s_0={r['s0']}$ | "
            f"{pm(r['dagma_dshd_mean'], r['dagma_dshd_std'], 1)} | "
            f"{pm(r['smnc_dshd_mean'], r['smnc_dshd_std'], 1)} | "
            f"{pm(r['dagma_f1_dir_mean'], r['dagma_f1_dir_std'], 4)} | "
            f"{pm(r['smnc_f1_dir_mean'], r['smnc_f1_dir_std'], 4)} |"
        )
    lines += [
        "", "### Device-matched runtime", "",
        "| Setting | DAGMA runtime (s) | SMNC runtime (s) |",
        "|---|---:|---:|",
    ]
    for r in runtime:
        lines.append(
            f"| $d={r['d']},\\ s_0={r['s0']}$ | "
            f"{pm(r['dagma_runtime_mean_sec'], r['dagma_runtime_std_sec'], 1)} | "
            f"{pm(r['smnc_runtime_mean_sec'], r['smnc_runtime_std_sec'], 1)} |"
        )
    lines += ["", "### Sensitivity to $\\gamma$", "", "#### dSHD", ""]
    lines += gamma_markdown_table(gamma, expected_gammas, "dshd_mean", "dshd_std", 1)
    lines += ["", "#### F1-dir", ""]
    lines += gamma_markdown_table(gamma, expected_gammas, "f1_dir_mean", "f1_dir_std", 4)
    return "\n".join(lines) + "\n"


def validation_report(
    accuracy: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]],
    structural: Sequence[Mapping[str, Any]], runtime_per_run: Sequence[Mapping[str, Any]],
    gamma_summary: Sequence[Mapping[str, Any]], runtime_warnings: Sequence[str],
    expected_gammas: Sequence[float],
) -> str:
    lines = [
        "Rebuttal runtime/gamma summary validation", "=" * 41,
        f"Manuscript DAGMA settings: {len(accuracy)}",
        f"DAGMA runtime runs: {sum(r['method'] == 'dagma_runtime' for r in runs)}",
        f"SMNC runs: {sum(r['method'] == 'smnc' for r in runs)}",
        f"Structural rows with dSHD and F1-dir: {len(structural)}",
        f"Paired runtime runs: {len(runtime_per_run)}",
        f"Gamma-sensitivity groups: {len(gamma_summary)}", "",
        "Metric policy:", "  dSHD field: raw_shd_directed_edgewise -> raw_dshd",
        "  F1-dir field: raw_f1_dir",
        "  gamma summary includes mean/std/min/max for both metrics", "",
    ]
    observed: dict[tuple[int, int, int], set[float]] = defaultdict(set)
    for r in gamma_summary:
        observed[(r["d"], r["s0"], r["er"])].add(round(float(r["gamma"]), 12))
    expected = {round(float(g), 12) for g in expected_gammas}
    warnings = list(runtime_warnings)
    for setting, gammas in sorted(observed.items()):
        missing = sorted(expected - gammas)
        if missing:
            warnings.append(f"Missing gamma values {missing} for setting {setting}")
    lines.append("Warnings: none" if not warnings else "Warnings:")
    lines.extend(f"  WARNING {warning}" for warning in warnings)
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    try:
        if args.current_runs_csv:
            if args.dagma_runtime_dir or args.smnc_dir:
                raise ValueError("Do not combine --current-runs-csv with runtime/SMNC directories")
            runs = load_normalized_runs(args.current_runs_csv.expanduser().resolve())
        else:
            if not args.dagma_runtime_dir or not args.smnc_dir:
                raise ValueError("Provide both --dagma-runtime-dir and --smnc-dir")
            runs = collect_discovered_runs(args.dagma_runtime_dir, args.smnc_dir)
        check_duplicate_runs(runs)

        if args.dagma_accuracy_summary_csv:
            if args.dagma_accuracy_dir:
                raise ValueError("Do not combine --dagma-accuracy-summary-csv and --dagma-accuracy-dir")
            accuracy = load_accuracy_summary(args.dagma_accuracy_summary_csv.expanduser().resolve())
        else:
            if not args.dagma_accuracy_dir:
                raise ValueError("Provide --dagma-accuracy-dir or --dagma-accuracy-summary-csv")
            accuracy = parse_dagma_accuracy_dirs(args.dagma_accuracy_dir)

        structural = structural_summary(accuracy, runs, args.standard_gamma)
        runtime_per_run, runtime_summary, runtime_warnings = runtime_tables(runs, args.standard_gamma)
        gamma_per_run, gamma_summary = gamma_tables(runs)

        out = args.out_dir.expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        runs = sorted(runs, key=lambda r: (r["method"], r["d"], r["s0"], r["er"],
                                           -1.0 if r["gamma"] is None else r["gamma"], r["m"]))
        write_csv(out / "current_runs_long.csv", runs, LONG_FIELDS)
        write_csv(out / "structural_accuracy_summary.csv", structural, (
            "d", "s0", "er", "standard_gamma", "n_smnc_runs",
            "dagma_dshd_mean", "dagma_dshd_std", "smnc_dshd_mean", "smnc_dshd_std",
            "dagma_f1_dir_mean", "dagma_f1_dir_std", "smnc_f1_dir_mean", "smnc_f1_dir_std",
            "dagma_accuracy_source",
        ))
        write_csv(out / "runtime_comparison_per_run.csv", runtime_per_run, (
            "d", "s0", "er", "m", "dagma_runtime_fit_sec", "smnc_runtime_fit_sec",
            "dagma_device", "smnc_device",
        ))
        write_csv(out / "runtime_comparison_summary.csv", runtime_summary, (
            "d", "s0", "er", "n_paired", "dagma_runtime_mean_sec", "dagma_runtime_std_sec",
            "smnc_runtime_mean_sec", "smnc_runtime_std_sec", "dagma_device", "smnc_device",
        ))
        write_csv(out / "gamma_sensitivity_per_run.csv", gamma_per_run, (
            "d", "s0", "er", "m", "gamma", "dshd", "f1_dir",
        ))
        write_csv(out / "gamma_sensitivity_summary.csv", gamma_summary, (
            "d", "s0", "er", "gamma", "n_runs", "dshd_mean", "dshd_std", "dshd_min", "dshd_max",
            "f1_dir_mean", "f1_dir_std", "f1_dir_min", "f1_dir_max",
        ))
        (out / "rebuttal_tables.md").write_text(
            markdown_tables(structural, runtime_summary, gamma_summary, args.expected_gammas),
            encoding="utf-8",
        )
        (out / "validation_report.txt").write_text(
            validation_report(accuracy, runs, structural, runtime_per_run, gamma_summary,
                              runtime_warnings, args.expected_gammas),
            encoding="utf-8",
        )
        print(f"Saved rebuttal summaries to: {out}")
        for name in (
            "structural_accuracy_summary.csv", "runtime_comparison_summary.csv",
            "gamma_sensitivity_summary.csv", "gamma_sensitivity_per_run.csv",
            "rebuttal_tables.md", "validation_report.txt",
        ):
            print(f"  {out / name}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())