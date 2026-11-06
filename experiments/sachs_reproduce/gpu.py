#!/usr/bin/env python3
"""Launch the unchanged Sachs runner on CUDA and compare archived results."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from run import ROOT, RUNNER, DATA, REFERENCES, build_commands, compare, now, save, sha


def write_report(out, rows, statuses):
    ordered = [rows[name] for name in REFERENCES if name in rows]
    save(out / "comparison.json", ordered)
    if ordered:
        keys = [key for key in ordered[0] if key != "changed_edges"]
        with (out / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(ordered)
    lines = ["# Sachs GPU reproduction", "", f"Updated: {now()}. Compared {len(rows)}/4 runs.", "",
             "Original training code and archived configurations; seed 0, standardized data, "
             "threshold 0.3. SHD is directed FP + FN. Original positive-only used CPU; "
             "the other three reference runs used CUDA.", "",
             "| Method | Reference F1 | GPU F1 | Reference SHD | GPU SHD | Changed edges | Max weight difference |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in ordered:
        lines.append(f"| {r['method']} | {r['reference_f1']:.6f} | {r['gpu_f1']:.6f} | "
                     f"{r['reference_shd']} | {r['gpu_shd']} | {r['changed_directed_edges']} | "
                     f"{r['weight_max_abs_difference']:.6g} |")
    lines += ["", "Status: " + "; ".join(f"{name}: {statuses.get(name, {}).get('state', 'running')}"
                                          for name in REFERENCES), "",
              "This checks single-seed reproduction, not robustness across seeds. "
              "Matching graphs does not imply identical continuous weights.", ""]
    temporary = out / "comparison.md.tmp"
    temporary.write_text("\n".join(lines))
    temporary.replace(out / "comparison.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"Refusing to overwrite: {out}")
    commands = build_commands(out)
    for command in commands.values():
        command[command.index("--device") + 1] = "cuda"
    audit = json.loads((ROOT / "results/order_modes/sachs_archive.json").read_text())
    paths = [Path(__file__), Path(__file__).with_name("run.py"), Path(__file__).with_name("gpu.sh")]
    for record in audit["current_input_file_checks"] + audit["current_source_copy_checks"]:
        path = Path(record["SMNC_path"])
        assert sha(path) == record["SMNC_sha256"], str(path)
        paths.append(path)
    paths += [DATA / "Ground_Truth_17edge.csv",
              DATA / "order_cue_sanity_check_17edge/balanced_12_O.csv",
              DATA / "order_cue_sanity_check_17edge/balanced_12_M.csv"]
    paths += [directory / name for directory in REFERENCES.values()
              for name in ["metrics.json", "result.pt"]]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    if args.check:
        print(json.dumps({"validated": True, "device": "cuda", "runs": list(commands),
                          "training_entrypoint": str(RUNNER), "hashed_files": len(hashes)}))
        return
    import torch
    import numpy as np
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to fall back to CPU.")
    out.mkdir(parents=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    save(out / "manifest.json", {
        "created_utc": now(), "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "device": "cuda", "gpu": torch.cuda.get_device_name(0), "workers": 4, "threads_per_fit": 1,
        "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "commands": commands, "source_sha256": hashes,
        "references": {name: str(path) for name, path in REFERENCES.items()},
        "model_dtype": "float64", "order_and_head_dtype": "float32",
    })
    rows, statuses = {}, {}
    write_report(out, rows, statuses)
    save(out / "status.json", {"state": "running", "completed": 0, "total": 4})

    def run_one(name, command):
        started = time.monotonic()
        status = {"state": "running", "started_utc": now()}
        row = None
        try:
            with (out / f"{name}.log").open("w") as log:
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                status["pid"] = proc.pid
                save(out / f"{name}_status.json", status)
                print(f"Started {name}; PID={proc.pid}; device=cuda", flush=True)
                status["returncode"] = proc.wait()
            if status["returncode"]:
                raise RuntimeError(f"Training returned {status['returncode']}")
            result = compare(name, out)
            assert result["new_device"].startswith("cuda"), result["new_device"]
            row = {("gpu_" + key[4:] if key.startswith("cpu_") else key): value
                   for key, value in result.items()}
            status["state"] = "complete"
        except Exception:
            status.update(state="failed", error=traceback.format_exc())
        status.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started)
        save(out / f"{name}_status.json", status)
        return name, status, row

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_one, name, command) for name, command in commands.items()]
        for future in as_completed(futures):
            name, status, row = future.result()
            statuses[name] = status
            if row is not None:
                rows[name] = row
            write_report(out, rows, statuses)
            save(out / "status.json", {"state": "running", "completed": len(rows), "total": 4,
                                       "runs": statuses})
            print(f"Finished {name}: {status['state']}; comparison={row}", flush=True)
    changed = [path for path, digest in hashes.items() if sha(ROOT / path) != digest]
    success = len(rows) == 4 and not changed
    save(out / "status.json", {"state": "complete" if success else "failed", "completed": len(rows),
                               "total": 4, "finished_utc": now(), "runs": statuses,
                               "changed_sources_during_run": changed})
    if not success:
        raise RuntimeError(f"Reproduction incomplete or sources changed: {out}")


if __name__ == "__main__":
    main()
