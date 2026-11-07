# smnc_fast: memory-lean SMNC final-scale cycle head

A standalone re-implementation of the `smnc_final` cycle head (SMNC with the
final-scale readout, `smnc_tau=0.1`, `smnc_gamma=1.0`, `smnc_logit_clip=50`).
It computes the same objective as the head in
`src/differentiable_order_wg_newv2_debug.py` and uses much less memory.
It does not import or modify anything else in this repo.

**Status: not used for any number in the paper.** All reported results come
from the original head. This module has been checked against the original
head (below) but has not been run inside a full training run.

## What changed

1. One dyadic round (`U <- soft_union(U, U (x)_tau U)`) is a custom autograd
   function. It saves `U` and the product `UU` and recomputes the rest in the
   backward pass, instead of keeping the roughly 15 `d x d` temporaries that
   autograd stores per product.
2. The last round only needs `diag(U^(K))` for the final-scale head, so it is
   computed in `O(d^2)` without a matrix product.
3. The `K+1` scale matrices are not stacked and normalized; only the final
   scale is read.
4. Optional (benchmark script only): TF32 products and CUDA graph capture.

The cost is still `O(d^3 log d)` in time. The matrix products dominate at
large `d`, so the time gain in fp32 is modest. The memory gain is large.

## Files

- `smnc_fast.py`: `baseline_cycle_loss` (verbatim copy of the repo logic at
  commit 2d89c15, kept for comparison) and `fast_cycle_loss`.
- `test_correct.py`: compares both against the baseline in float64 and
  float32, with random masks and fully masked rows.
  `python test_correct.py cpu 7 33 100`
- `bench_a6000.py`: head-only forward + backward timing and peak memory,
  plus an accuracy check at `d=400`.
  `python bench_a6000.py OUT.json`
- `bench_a6000_out.json`: the result of one run on an RTX A6000
  (torch 2.5.1+cu121, GPU job `smnc-opt-bench-a6000-r2`). The `host` field
  is the cluster node name.

## Results (one run, RTX A6000, forward + backward of the head only)

| d | original ms | optimized ms (fp32) | optimized ms (TF32) | original peak MiB | optimized peak MiB |
|---|---|---|---|---|---|
| 500 | 16.1 | 8.6 | 8.5 | 121 | 28 |
| 1000 | 15.9 | 9.6 | 8.0 | 548 | 125 |
| 2000 | 69.4 | 49.4 | 35.2 | 2347 | 516 |
| 4000 | 409.7 | 318.4 | 191.1 | 10161 | 2176 |
| 6000 | 1225.7 | 1002.5 | 533.8 | 24566 | 5140 |
| 8000 | 2667.2 | 2280.0 | 1066.2 | 43520 | 9094 |

CUDA graph replay, original / optimized (ms): d=100 1.3 / 0.7, d=500 3.2 / 1.8,
d=1000 12.8 / 8.0. Eager at d=100 is 9.6 ms for the original head; the small-d
cost is launch overhead.

Peak memory is the maximum allocated during a step minus what was allocated
before it. Timings are medians of 20 / 10 / 6 steps for `d <= 1000` /
`d <= 3000` / larger. SDCD and DAGMA were not timed in this run.

## Accuracy against a float64 run of the original head (d = 400)

Maximum gradient error divided by the maximum gradient entry:

| input mean of Z | original fp32 | optimized fp32 | original TF32 | optimized TF32 |
|---|---|---|---|---|
| -3 | 5e-7 | 8.4e-6 | 1.5e-4 | 1.4e-4 |
| -8 | 1.6e-6 | 9.3e-6 | 4.0e-4 | 3.1e-4 |

In float64 the optimized head agrees with the original to about 5e-15
(`test_correct.py`). For inputs that make the closure scores very small,
both fp32 versions lose some gradient entries to underflow (fraction of
nonzero entries 0.87 optimized, 0.85 original, against 0.9975 in float64).
TF32 is not recommended for results that go into a table.

## Not covered

- No end-to-end training run with this head (no accuracy, SHD, or F1 claim).
- Only one GPU type, one torch version, one run per setting.
- The memory figures are for the head alone, not for a full training step
  (the data-fit term, the log-det term, and the optimizer add to them).
