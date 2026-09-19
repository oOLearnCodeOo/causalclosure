# Code inventory

## Current core

- `src/differentiable_order_wg_newv2_debug.py`: bounded-WG + stable/exact SMNC linear solver.
- `src/differentiable_nonlinear_newv2.py`: nonlinear MLP + SMNC solver.
- `src/utils.py`: widely used legacy graph/metric helpers.
- `src/utils_inter.py`: newer inter-order generation helpers.

## Current runners

- `runners/synthetic/run_differentiable_order_wg_newv2_debug.py`
- `runners/synthetic/run_differentiable_nonlinear_newv2_inter.py`
- `runners/sachs/run_sachs_linear.py`
- `runners/sachs/run_sachs_nonlinear_new.py`
- `runners/runtime/run_runtime_smnc_linear.py`
- `runners/runtime/summarize_rebuttal_runtime_gamma.py`

## Reproducibility baselines

- `baselines/classical_linear/`: classical WG/DAGMA linear runs.
- `baselines/kcycle/`: K-truncated cycle loss.
- `baselines/order_v2/`: pre-SMNC order/reachability implementation.
- `baselines/shared_latent/`: linear/nonlinear shared-latent variants.
- `baselines/nonlinear_classical/`: classical and hard-order nonlinear variants.

## Research probes

`experiments/probes/` contains standalone gradient-field experiments. They deliberately duplicate some math so that individual figures can be reproduced independently. They are not library modules.

## Legacy

- `legacy/newv2_prior/`: previous newv2 runners and the pre-debug linear solver.
- `legacy/early_entrypoints/`: old entrypoints, including two that import modules no longer present at their original top-level paths.
- `legacy/old_code/`: the original repository's existing archive, copied without modification.

## Known cleanup issues

1. Synthetic runners duplicate metrics, reachability and order-sampling code.
2. `utils.py` lacks `sample_node_subset_orderinfo`, while `utils_inter.py` provides it.
3. There are currently no formal unit tests.
4. Several plotting scripts differ mainly in hard-coded defaults and should eventually share one loader/plot library.
5. Baseline subdirectories may require more than one entry in `PYTHONPATH`; they have intentionally not been rewritten during the copy-first phase.

## Copy-phase fixes

- Fixed one parser-level quoting error in the copied nonlinear inter runner's policy log line. The source repository was not modified.

## Provenance

All files were copied from:

```text
/scratch/sfeng51/uncertainty_proj/differentiable_framework
```

The source repository was left untouched. Generated experiment directories and archives were intentionally not copied.
