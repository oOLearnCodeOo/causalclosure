#!/usr/bin/env bash
set -u
cd /scratch/sfeng51/SMNC_proj
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
G=results/recovery_trajectories/gaussian/d100_er5_8/dagma_matched_smnc
E=results/recovery_trajectories/exp/noise_sensitivity_d100_er8/dagma_matched_smnc
bash experiments/dagma_smnc_matched/run_gaussian_d100_er5_8_background.sh >> "$G/logs/resume_launcher.log" 2>&1 &
GAUSSIAN_PID=$!
for SCALE in 0p8 1p0 2p0 3p0 4p0 5p0; do
 /home/sfeng51/.conda/envs/uncertainty/bin/python -u experiments/dagma_smnc_matched/run_exp_nonlinear.py --scale "$SCALE" --device cuda --resume >> "$E/logs/resume_scale${SCALE}.log" 2>&1 || break
done
wait "$GAUSSIAN_PID"
