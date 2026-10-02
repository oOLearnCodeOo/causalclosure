#!/usr/bin/env bash
set -euo pipefail

ROOT=/scratch/sfeng51/SMNC_proj
PYTHON_BIN=/home/sfeng51/.conda/envs/uncertainty/bin/python
OUT="$ROOT/results/recovery_trajectories/gaussian/d100_er5_8/dagma_matched_smnc"
SCRIPT="$ROOT/experiments/dagma_smnc_matched/run_gaussian_d100_er5_8.py"

cd "$ROOT"
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

printf 'START time=%s host=%s slurm_job=%s cuda_visible=%s\n' \
  "$(date -Is)" "$(hostname)" "${SLURM_JOB_ID:-none}" "${CUDA_VISIBLE_DEVICES:-none}"

"$PYTHON_BIN" -u "$SCRIPT" --family linear --device cpu --resume > "$OUT/logs/linear.log" 2>&1 &
LINEAR_PID=$!
"$PYTHON_BIN" -u "$SCRIPT" --family nonlinear --device cuda --resume > "$OUT/logs/nonlinear.log" 2>&1 &
NONLINEAR_PID=$!
printf 'linear_pid=%s nonlinear_pid=%s\n' "$LINEAR_PID" "$NONLINEAR_PID"
printf '%s %s\n' "$LINEAR_PID" "$NONLINEAR_PID" > "$OUT/launcher.pids"

set +e
wait "$LINEAR_PID"; LINEAR_RC=$?
wait "$NONLINEAR_PID"; NONLINEAR_RC=$?
set -e
printf 'END time=%s linear_rc=%s nonlinear_rc=%s\n' "$(date -Is)" "$LINEAR_RC" "$NONLINEAR_RC"
exit $(( LINEAR_RC != 0 || NONLINEAR_RC != 0 ))
