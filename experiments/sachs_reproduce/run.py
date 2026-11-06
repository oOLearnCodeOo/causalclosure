#!/usr/bin/env python3
"""Reproduce the four archived Sachs runs on CPU using the unchanged runner."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "runners/sachs/run_sachs_nonlinear_new.py"
DATA = ROOT / "data/sachs/Data Files"
ARCHIVE = ROOT / "results/sachs_out_rep"
REFERENCES = {
    "baseline": ARCHIVE / "no_order/dataset=all_seed=0",
    "hard_only": ARCHIVE / "hard_only/dataset=all_seed=0",
    "soft_positive_only": ARCHIVE / "soft_positive_only/dataset=all_seed=0",
    "hard_soft": ARCHIVE / "data_order_bal12/dataset=all_seed=0",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_commands(out):
    sys.path.insert(0, str(ROOT / "src"))
    from differentiable_nonlinear_newv2 import DagmaNonlinearNewV2Config

    defaults = asdict(DagmaNonlinearNewV2Config())
    flags = {
        arg.value
        for node in ast.walk(ast.parse(RUNNER.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        for arg in node.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    }
    commands = {}
    for name, reference in REFERENCES.items():
        metrics = json.loads((reference / "metrics.json").read_text())
        assert metrics["seed"] == 0 and metrics["data_info"]["n_used"] == 11672
        command = [sys.executable, "-u", str(RUNNER),
                   "--sachs-root", str(ROOT / "data/sachs"),
                   "--data-files-dir", str(DATA),
                   "--gt-path", str(DATA / "Ground_Truth_17edge.csv"),
                   "--algo-dir", str(ROOT / "src"),
                   "--dataset", "all", "--seed", "0", "--device", "cpu",
                   "--policy", metrics["policy"], "--out-dir", str(out / name)]
        for key, value in metrics["cfg"].items():
            flag = "--" + key.replace("_", "-")
            if flag not in flags:
                assert defaults[key] == value, (name, key, defaults[key], value)
                continue
            encoded = str(int(value)) if isinstance(value, bool) else (
                ",".join(map(str, value)) if isinstance(value, list) else str(value))
            command += [flag, encoded]
        for key, value in metrics["cli_compat"].items():
            command += ["--" + key.replace("_", "-"), str(value)]
        if name == "baseline":
            command += ["--order-cue-source", "none"]
        else:
            cue = DATA / "order_cue_sanity_check_17edge/balanced_12_O.csv"
            mask = cue if name == "soft_positive_only" else cue.with_name("balanced_12_M.csv")
            command += ["--order-cue-source", "csv", "--order-o-csv", str(cue),
                        "--order-m-csv", str(mask)]
        commands[name] = command
    return commands


def compare(name, out):
    import numpy as np
    import torch

    old_path = REFERENCES[name]
    new_path = out / name / "dataset=all_seed=0"
    old = json.loads((old_path / "metrics.json").read_text())
    new = json.loads((new_path / "metrics.json").read_text())
    assert old["cfg"] == new["cfg"], f"Configuration mismatch: {name}"
    for key in ["data_info", "var_names", "seed", "policy", "cli_compat"]:
        assert old[key] == new[key], f"Input/setting mismatch: {name}/{key}"
    for key in ["enabled", "positive_entries", "supervised_entries", "negative_entries"]:
        assert old["order_supervision"].get(key) == new["order_supervision"].get(key)
    old_pt = torch.load(old_path / "result.pt", map_location="cpu", weights_only=False)
    new_pt = torch.load(new_path / "result.pt", map_location="cpu", weights_only=False)
    truth = old_pt["W_true"].numpy() != 0
    assert np.array_equal(truth, new_pt["W_true"].numpy() != 0)
    graphs = [(pt["A_est"].numpy() != 0) for pt in [old_pt, new_pt]]
    row = {"method": name, "reference_device": old["device"], "new_device": new["device"],
           "mu_init": new["cfg"]["mu_init"], "mu_order": new["cfg"]["mu_order"],
           "threshold": new["cfg"]["w_threshold"], "configuration_equal": True}
    for label, metrics, graph in zip(["reference", "cpu"], [old, new], graphs):
        np.fill_diagonal(graph, False)
        tp = int((graph & truth).sum())
        fp = int((graph & ~truth).sum())
        fn = int((~graph & truth).sum())
        assert [tp, fp, fn] == [metrics["raw"][k] for k in ["tp", "fp", "fn"]]
        row.update({label + "_f1": 2 * tp / (2 * tp + fp + fn),
                    label + "_shd": fp + fn,
                    label + "_structural_shd": metrics["raw"]["shd_structural"],
                    label + "_tp": tp, label + "_fp": fp, label + "_fn": fn})
    row["changed_directed_edges"] = int((graphs[0] != graphs[1]).sum())
    row["same_graph"] = row["changed_directed_edges"] == 0
    row["weight_max_abs_difference"] = float(
        (old_pt["W_mag_est"] - new_pt["W_mag_est"]).abs().max())
    row["changed_edges"] = [
        {"from": old["var_names"][i], "to": old["var_names"][j],
         "reference_present": bool(graphs[0][i, j]), "cpu_present": bool(graphs[1][i, j])}
        for i, j in zip(*np.where(graphs[0] != graphs[1]))]
    return row


def report(out, rows, statuses):
    ordered = [rows[name] for name in REFERENCES if name in rows]
    save(out / "comparison.json", ordered)
    if ordered:
        keys = [key for key in ordered[0] if key != "changed_edges"]
        with (out / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(ordered)
    lines = ["# Sachs CPU reproduction", "",
             f"Updated: {now()}. Compared {len(ordered)}/4 runs.", "",
             "All runs use archived configurations and seed 0, pooled standardized data, "
             "and output threshold 0.3. SHD below is directed FP + FN, matching the prior table. "
             "The reference baseline, hard-only and hard+soft runs used CUDA; positive-only used CPU.", "",
             "| Method | Reference F1 | CPU F1 | Reference SHD | CPU SHD | Changed edges | Max weight difference |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in ordered:
        lines.append(f"| {r['method']} | {r['reference_f1']:.6f} | {r['cpu_f1']:.6f} | "
                     f"{r['reference_shd']} | {r['cpu_shd']} | {r['changed_directed_edges']} | "
                     f"{r['weight_max_abs_difference']:.6g} |")
    lines += ["", "Status: " + "; ".join(f"{name}: {statuses.get(name, {}).get('state', 'running')}"
                                          for name in REFERENCES), "",
              "This checks single-seed reproduction. It does not test robustness across seeds. "
              "Matching thresholded graphs does not imply numerically identical fitted weights.", ""]
    temporary = out / "comparison.md.tmp"
    temporary.write_text("\n".join(lines))
    temporary.replace(out / "comparison.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--check", action="store_true", help="Validate inputs and configuration without training.")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"Refusing to overwrite existing output: {out}")
    commands = build_commands(out)
    audit = json.loads((ROOT / "results/order_modes/sachs_archive.json").read_text())
    for check in audit["current_input_file_checks"] + audit["current_source_copy_checks"]:
        assert sha(Path(check["SMNC_path"])) == check["SMNC_sha256"], check["SMNC_path"]
    sources = [Path(__file__), RUNNER, ROOT / "src/differentiable_nonlinear_newv2.py",
               DATA / "Ground_Truth_17edge.csv",
               DATA / "order_cue_sanity_check_17edge/balanced_12_O.csv",
               DATA / "order_cue_sanity_check_17edge/balanced_12_M.csv"]
    baseline = json.loads((REFERENCES["baseline"] / "metrics.json").read_text())
    sources += [DATA / name for name in baseline["data_info"]["files"]]
    sources += [directory / name for directory in REFERENCES.values()
                for name in ["metrics.json", "result.pt"]]
    source_hashes = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    if args.check:
        print(json.dumps({"validated": True, "runs": list(commands), "input_count": len(source_hashes)}))
        return
    import numpy as np
    import torch

    out.mkdir(parents=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    save(out / "manifest.json", {
        "created_utc": now(), "host": socket.gethostname(), "launcher_pid": os.getpid(),
        "allocation_job_id": os.environ.get("SLURM_JOB_ID"), "workers": args.workers,
        "threads_per_fit": 1, "python": sys.version, "torch": torch.__version__,
        "numpy": np.__version__, "commands": commands, "source_sha256": source_hashes,
        "references": {name: str(path) for name, path in REFERENCES.items()},
        "model_dtype": "float64", "order_and_head_dtype": "float32",
    })
    statuses, rows = {}, {}
    report(out, rows, statuses)

    def run_one(name, command):
        started = time.monotonic()
        status = {"state": "running", "started_utc": now()}
        try:
            with (out / f"{name}.log").open("w") as log:
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                status["pid"] = proc.pid
                save(out / f"{name}_status.json", status)
                print(f"Started {name}, PID={proc.pid}", flush=True)
                code = proc.wait()
            status["returncode"] = code
            if code:
                raise RuntimeError(f"Runner exited with code {code}")
            row = compare(name, out)
            status["state"] = "complete"
        except Exception:
            status["state"] = "failed"
            status["error"] = traceback.format_exc()
            row = None
        status.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started)
        save(out / f"{name}_status.json", status)
        return name, status, row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, name, command) for name, command in commands.items()]
        for future in as_completed(futures):
            name, status, row = future.result()
            statuses[name] = status
            if row is not None:
                rows[name] = row
            report(out, rows, statuses)
            print(f"Finished {name}: {status['state']}; comparison={row}", flush=True)
    changed_sources = [path for path, digest in source_hashes.items() if sha(ROOT / path) != digest]
    save(out / "status.json", {"state": "complete" if len(rows) == 4 and not changed_sources else "failed",
                               "finished_utc": now(), "completed": len(rows), "total": 4,
                               "changed_sources_during_run": changed_sources, "runs": statuses})
    if len(rows) != 4 or changed_sources:
        raise RuntimeError(f"Reproduction incomplete or sources changed; inspect {out}")


if __name__ == "__main__":
    main()
