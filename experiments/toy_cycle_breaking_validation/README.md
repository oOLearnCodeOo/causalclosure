# Toy cycle-breaking validation (against the public explainer page)

An interactive explainer page was built separately to illustrate the paper's length/multiplicity/magnitude
bias arguments, using a from-scratch toy reduction of each method's closed-form penalty (no repo code).
This experiment re-checks those same claims using **this repo's own implementation** instead of the
hand-derived toy, to see whether the qualitative story holds up against the real solver.

Two of this repo's existing probes were used as-is (`experiments/probes/`); nothing in `src/` or `baselines/`
was modified. One pre-existing bug was fixed along the way (see below).

## 1. Static local probe — directly reproduces the paper's Fig. 2

`experiments/probes/plot_fig2_like_dagmaA_cycleorder_k.py` builds hand-constructed directed cycles of
length `k` (no training loop) and measures the raw decycling push each method would apply, exactly the
construction behind the paper's own cycle-length sensitivity figure.

**Bug fixed to run it:** the script's only import path for the WG solver classes was a hardcoded
`/scratch/sfeng51/uncertainty_proj/...` path from the original development machine, which doesn't exist
on a fresh clone. Added this repo's current `baselines/classical_linear/dagma_wg_linear.py` as an
additional fallback candidate in `import_wg_classes()` (purely additive — the old candidates are still
tried first, so this doesn't change behavior on a machine where the old path does exist).

Command:
```bash
python3 experiments/probes/plot_fig2_like_dagmaA_cycleorder_k.py --out-dir <dir> --d-max 40
```

Result (`results/fig2_reproduction/curve_noorder.csv`), the infinity-norm of each method's push at
increasing cycle length `k`:

| k  | NOTEARS `\|grad\|_inf` | DAGMA `\|grad\|_inf` | Ours `\|ΔA_total\|_inf` | Ours / DAGMA |
|----|------------------------|----------------------|--------------------------|--------------|
| 5  | 1.12e-2                | 2.99e-1              | 2.07e-1                  | 0.7x         |
| 10 | 7.94e-8                | 2.89e-2              | 2.23e-2                  | 0.8x         |
| 20 | 0.0 (exact)            | 3.26e-4              | 5.82e-4                  | 1.8x         |
| 30 | 0.0 (exact)            | 3.72e-6              | 4.20e-5                  | 11.3x        |
| 39 | 0.0 (exact)            | 6.64e-8              | 5.36e-6                  | 80.8x        |

This **confirms the explainer page's central claim directly from the repo's own code**: NOTEARS'
trace-exponential push underflows to exact zero by k≈20; DAGMA's log-det push decays geometrically; this
repo's own WG/closure push decays far more slowly, and the gap widens with k (0.8x at k=10 to 81x at
k=39). No numbers here were copied from the explainer page — they come from this run.

## 2. Dynamic probe — training two disjoint cycles together

`experiments/probes/two_cycle_joint_smnc_probe.py` builds one short and one long disjoint cycle
(true path edges + one weak "back-edge" closing each loop — the same single-weak-edge construction used
in the explainer's toy) and trains `logdet_only`, `raw`, and `smnc` variants with the repo's actual
solver (`src/differentiable_order_wg_newv2_debug.py`), unmodified, on CPU.

Commands and full per-step logs are under `results/two_cycle_L4_L8_3way_400steps/` (short=4, long &isin;
{8, 16}, 400 steps, the script's defaults) and `results/two_cycle_L4_L16_3way_2000steps/` (short=4,
long=16, 2000 steps, to check whether more steps changes the picture).

| method | long L | steps | short broken | long broken | long `cycle_loss` |
|---|---|---|---|---|---|
| logdet_only | 8  | 400  | no  | no  | 0 (no cycle term in this arm) |
| raw         | 8  | 400  | **yes** | **yes** | 0.0099 |
| smnc        | 8  | 400  | no  | no  | 0.1269 |
| logdet_only | 16 | 400  | no  | no  | 0 |
| raw         | 16 | 400  | **yes** | no  | 0.0098 |
| smnc        | 16 | 400  | no  | no  | 0.2093 |
| raw         | 16 | 2000 | **yes** | no  | 0.0097 |
| smnc        | 16 | 2000 | no  | no  | 0.2093 |

Two honest findings, not spun to favor either side:

- **`raw` reproduces the length-bias direction**: it breaks both cycles when the long one is only
  length 8, but only the short cycle once the long one is length 16 — length-bias showing up inside
  actual training, matching the static probe and the explainer's claim.
- **`smnc` did not break either cycle under this script's default hyperparameters** (SGD, `lr=0.2`,
  `mu_cycle=10`, `tau_g=1.0`), even extended 5x to 2000 steps, and re-tried with Adam at `lr=0.05` for
  800 steps (not included in the table — same outcome). Its `cycle_loss` is ~20x larger in scale than
  `raw`'s throughout, suggesting the shared learning rate is simply not calibrated to SMNC's loss scale
  in this probe — the explainer page's own toy only gets a fair comparison by individually calibrating
  each method's step size first, which this script does not do. This is not a contradiction of the
  static-probe result above; it is the paper's own documented limitation surfacing in practice
  ("introduces additional hyperparameters ... broader robustness to hyperparameter choices remains
  open"). A fair dynamic comparison would need a per-method learning-rate sweep, which is out of scope
  for this validation pass.

## Reproducing

```bash
cd causalclosure
python3 experiments/probes/plot_fig2_like_dagmaA_cycleorder_k.py --out-dir /tmp/fig2 --d-max 40
python3 experiments/probes/two_cycle_joint_smnc_probe.py --long-lengths 8,16 --out-dir /tmp/twocycle --steps 400
```
Both run on CPU in well under two minutes each; no GPU or cluster access required.
