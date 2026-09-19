#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=public
#SBATCH --time=7-00:00:00
#SBATCH --gpus=a100:1
#SBATCH --mem=64G
#SBATCH --job-name=dagrad_nl
#SBATCH --array=0-60%10
#SBATCH --output=/scratch/sfeng51/SMNC_proj/benchmark/dagrad/logs/%x-%A_%a.out

set -eo pipefail

PROJECT_ROOT=/scratch/sfeng51/SMNC_proj
GROUP_FILE=${PROJECT_ROOT}/benchmark/dagrad/jobs/nonlinear_groups.tsv
DATA_DIR=/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_nonlinear
OUT_DIR=${DAGRAD_OUT_DIR:-${PROJECT_ROOT}/benchmark/dagrad/results/nonlinear}
MAIN_ITER=${DAGRAD_MAIN_ITER:-5}
NUM_STEPS=${DAGRAD_NUM_STEPS:-1000}

GROUP_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${GROUP_FILE}")
if [[ -z "${GROUP_LINE}" ]]; then
    echo "No group configured for array task ${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
fi
read -r D S0 ER <<< "${GROUP_LINE}"

module load mamba
source activate uncertainty

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONUNBUFFERED=1

cd "${PROJECT_ROOT}"

echo "JOB START $(date --iso-8601=seconds)"
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} d=${D} s0=${S0} er=${ER}"
which python
python -c 'import torch; print(f"torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}"); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA")'

python benchmark/dagrad/dagrad/run_dagrad_notears.py \
    --model nonlinear \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}" \
    --only-d "${D}" \
    --only-s0 "${S0}" \
    --only-er "${ER}" \
    --device cuda \
    --main-iter "${MAIN_ITER}" \
    --num-steps "${NUM_STEPS}" \
    --num-threads "${SLURM_CPUS_PER_TASK}" \
    --skip-existing

echo "JOB END $(date --iso-8601=seconds)"
