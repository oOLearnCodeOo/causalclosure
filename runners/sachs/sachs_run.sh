#!/usr/bin/env bash
# Five Sachs nonlinear ablations, seed=0, 17-edge reference, RAW evaluation.
# Usage: PYTHON=/path/to/python bash runners/sachs/sachs_run.sh [variant ...]
# Optional: DEVICE=cuda OUT_ROOT=/path/to/fresh/results DRY_RUN=1
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
DATA="$ROOT/data/sachs/Data Files"
CUES="$DATA/order_cue_sanity_check_17edge"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/sachs_nonlinear}"
common=( "$ROOT/runners/sachs/run_sachs_nonlinear_new.py"
  --sachs-root "$ROOT/data/sachs" --data-files-dir "$DATA"
  --gt-path "$DATA/Ground_Truth_17edge.csv" --algo-dir "$ROOT/src"
  --dataset all --device "${DEVICE:-cuda}" --seed 0 --policy standard
  --T 4 --mu-init 0.1 --mu-factor 0.1 --s 1.0
  --warm-iter 10000 --max-iter 10000 --lr 2e-4 --hidden 10
  --lambda-A-l1 0.02 --lambda-dec-l2 0.005 --w-threshold 0.3
  --smnc-tau 0.1 --smnc-scale-tau 0.1 )
if (( $# == 0 )); then
  set -- no_order_no_cycle closure_raw no_order data_order_bal12 data_plus_oracle
fi
for variant in "$@"; do
  case "$variant" in
    no_order_no_cycle) extra=( --order-cue-source none --mu-order 0 --hard-forbid-direct-from-order 0 --mu-cycle 0 --mu-cycle-factor 0 --smnc-gamma 1 ) ;;
    closure_raw) extra=( --order-cue-source none --mu-order 0 --hard-forbid-direct-from-order 0 --mu-cycle 0.3 --mu-cycle-factor 0.1 --smnc-gamma 0 ) ;;
    no_order) extra=( --order-cue-source none --mu-order 0 --hard-forbid-direct-from-order 0 --mu-cycle 0.3 --mu-cycle-factor 0.1 --smnc-gamma 1 ) ;;
    data_order_bal12|data_plus_oracle)
      if [[ "$variant" == data_order_bal12 ]]; then
        order_o=balanced_12_O.csv; order_m=balanced_12_M.csv
      else
        order_o=O_data_plus_oracle_order.csv; order_m=M_data_plus_oracle_order.csv
      fi
      extra=( --order-cue-source csv --order-o-csv "$CUES/$order_o" --order-m-csv "$CUES/$order_m"
        --mu-order 0.5 --mu-order-factor 0.99 --hard-forbid-direct-from-order 1
        --mu-cycle 0.3 --mu-cycle-factor 0.1 --smnc-gamma 1 ) ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
  esac
  cmd=( "$PYTHON" -u "${common[@]}" --out-dir "$OUT_ROOT/$variant" "${extra[@]}" )
  printf '%q ' "${cmd[@]}"; printf '\n'
  if [[ "${DRY_RUN:-0}" == 1 ]]; then continue; fi
  if [[ -e "$OUT_ROOT/$variant" || -e "$OUT_ROOT/$variant.log" ]]; then
    echo "Output already exists for $variant; choose a fresh OUT_ROOT." >&2; exit 1
  fi
  mkdir -p "$OUT_ROOT"
  "${cmd[@]}" > "$OUT_ROOT/$variant.log" 2>&1
  echo "Completed $variant: $OUT_ROOT/$variant"
done
