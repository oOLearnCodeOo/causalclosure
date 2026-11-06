#!/usr/bin/env bash
#SBATCH --job-name=sachs_reproduce
#SBATCH --account=grp_hyan6
#SBATCH --partition=public
#SBATCH --gres=gpu:a100.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from SMNC_proj}"
OUT="${1:?Supply a fresh absolute output directory}"
PYTHON=/home/sfeng51/.conda/envs/uncertainty/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$PROJECT_ROOT"
exec "$PYTHON" -u experiments/sachs_reproduce/gpu.py --out "$OUT"
