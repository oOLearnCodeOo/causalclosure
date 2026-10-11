#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ "$ROOT" == /scratch/sfeng51/SMNC_proj/CausalClosure ]] || { echo 'Wrong project root' >&2; exit 2; }
workers="${1:-8}"
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || { echo 'Usage: bash launch.sh [workers] [--smoke]' >&2; exit 2; }
if [[ $# -gt 0 ]]; then shift; fi
for arg in "$@"; do [[ "$arg" == --smoke ]] || { echo 'Only --smoke is accepted as an extra launcher argument' >&2; exit 2; }; done
python_bin="${PYTHON_BIN:-python}"
"$python_bin" -c 'import numpy, torch' || { echo 'Activate the uncertainty Python environment first' >&2; exit 2; }
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]] && (( workers > SLURM_CPUS_PER_TASK )); then echo 'Workers exceed SLURM allocation' >&2; exit 2; fi
run_dir="$(mktemp -d "$ROOT/results/normalization_followup_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT"
nohup "$python_bin" -u "$ROOT/experiments/normalization_followup/run.py" --output "$run_dir" --workers "$workers" "$@" >"$run_dir/run.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$run_dir/PID"
hostname >"$run_dir/HOST"
printf '%s\n' "${SLURM_JOB_ID:-none}" >"$run_dir/SLURM_JOB_ID"
printf '%s\n' "$run_dir" >"$ROOT/results/normalization_followup_latest.txt"
printf 'Background launch submitted (see the log for the final startup status). PID=%s\nResult directory: %s\nCheck command: bash %s/experiments/normalization_followup/check.sh "%s"\n' "$pid" "$run_dir" "$ROOT" "$run_dir"
