#!/usr/bin/env bash
# Run in an already allocated compute-node session. Never changes Slurm/MPS/GPU assignment.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$HERE/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
FAMILY=${1:-}
case "$FAMILY" in linear|nonlinear) ;; *) echo 'Usage: bash run_server.sh {linear|nonlinear} [extra run_recovery.py options]' >&2; exit 2;; esac
shift
REF_LINEAR=${REF_LINEAR:-$REPO/results/smnc_rep_0807_per_m_lambda}
REF_NONLINEAR=${REF_NONLINEAR:-/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_newv2_inter_output/no_order__mode=none__incmp=0__barrier=A__mu=0.3__muord=0__mucyc=0.1__lr=0.0002__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=20}
if [[ "$FAMILY" == linear ]]; then REF=$REF_LINEAR; INIT=${INIT_DTYPE:-float64}; else REF=$REF_NONLINEAR; INIT=${INIT_DTYPE:-float32}; fi
read -r -a D <<< "${DIMS:-60}"
read -r -a E <<< "${ERS:-4 8}"
read -r -a M <<< "${MIDS:-1 2 3 4 5}"
read -r -a V <<< "${VARIANTS:-decomp unnormalized normalized}"
THREADS=${THREADS:-4}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
extra=()
if [[ ${TRUST_PICKLE:-0} == 1 ]]; then extra+=(--trust-pickle); fi
exec "$PYTHON_BIN" "$HERE/run_recovery.py" \
  --family "$FAMILY" --reference-root "$REF" \
  --source-dir "$REPO/src" --out "${OUT:-$REPO/results/recovery_trajectories/$FAMILY/d60_er4_8}" \
  --dims "${D[@]}" --ers "${E[@]}" --mids "${M[@]}" --variants "${V[@]}" \
  --initialization-dtype "$INIT" --device "${DEVICE:-cuda}" --threads "$THREADS" \
  --trace-every "${TRACE_EVERY:-1000}" --require-n "${REQUIRE_N:-10000}" \
  "${extra[@]}" "$@"
