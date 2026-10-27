# SMNC Project

This is a code project safely organized out of `/scratch/sfeng51/uncertainty_proj/differentiable_framework`.

- Organized on: 2026-08-05
- The code, results, and Git state in the original directory were not moved or deleted.
- The new directory only copies code and notebooks; the roughly 4.8 GB of historical experiment results were not copied.
- The implementation in `src/` and the entry points in `runners/` are the current priority for maintenance.
- The code requires Python 3.10+; training and CLI imports also require installing the PyTorch experimental environment.

## Method overview

![SMNC computation pipeline and full-model integration](docs/figures/smnc/smnc_02_full_model_integration_600dpi.png)

[View vector PDF](docs/figures/smnc/smnc_02_full_model_integration.pdf) · [Editable TikZ source](docs/figures/smnc/smnc_02_full_model_integration.tex) · [Figure documentation](docs/figures/smnc/README.md)

## Directory layout

```text
SMNC_proj/
├── src/                    # Current core implementation of linear/nonlinear SMNC and graph utilities
├── runners/
│   ├── synthetic/          # Main Gaussian synthetic experiments
│   ├── sachs/              # Sachs experiments
│   └── runtime/            # Runtime and rebuttal summaries
├── baselines/              # classical, K-cycle, order-v2, shared-latent
├── experiments/probes/     # Long-cycle, multi-cycle, back-push, cue gradient probes
├── analysis/               # Plotting, tables, and result reconstruction
├── data_generation/        # Synthetic data generation
├── legacy/                 # Code superseded by the new version or depending on old interfaces
├── notebooks/              # Research notebooks
├── results/                # Unified output location for new experiments
└── docs/                   # Code inventory and organization notes
```

## Current main entry points

### Linear synthetic

```bash
cd /scratch/sfeng51/SMNC_proj
PYTHONPATH=src python runners/synthetic/run_differentiable_order_wg_newv2_debug.py \
  --data-dir /path/to/gauss_linear \
  --out-dir results/linear
```

### Nonlinear synthetic

```bash
cd /scratch/sfeng51/SMNC_proj
PYTHONPATH=src python runners/synthetic/run_differentiable_nonlinear_newv2_inter.py \
  --data-dir /path/to/gauss_nonlinear \
  --out-dir results/nonlinear
```

### Sachs

```bash
python runners/sachs/run_sachs_linear.py --algo-dir src --out-dir results/sachs_linear
python runners/sachs/run_sachs_nonlinear_new.py --algo-dir src --out-dir results/sachs_nonlinear
```

### Runtime

```bash
python runners/runtime/run_runtime_smnc_linear.py \
  --code-dir src \
  --data-dir /path/to/gauss_linear \
  --out-dir results/runtime_linear
```

## Current conventions

1. New experiments must write explicitly into `results/`; outputs are no longer placed in the source directory.
2. `src/differentiable_order_wg_newv2_debug.py` is the current authoritative linear version.
3. `src/differentiable_nonlinear_newv2.py` is the current authoritative nonlinear version.
4. `legacy/` is only for reproducing old results and is not an entry point for new experiments.
5. Baseline or legacy algorithm files are not deleted until test coverage is complete.

## Upcoming organization priorities

- Merge `utils.py` and `utils_inter.py`, eliminating duplicated metrics/order utilities across runners.
- Turn `src/` into a proper Python package, removing the `PYTHONPATH` dependency.
- Add tests for stable-GEMM, order label direction, hard mask, and Top-K.
- Fix the issue in the main runner where Top-K is taken on the post-threshold matrix.

## Linear / Nonlinear Component Ablation Experiments

The new [experiments/component_ablation/](experiments/component_ablation/README.md)
collects controlled ablations of decomposition, boundedness, closure, and normalization.
The source versions are `a786423` (linear) and `e35468e` (nonlinear) from `differentiable_framework`;
the seven code/test files are kept as-is, with source hashes and migration validation records in that directory.

This directory is an independent experiment snapshot; it does not replace the authoritative `src/` implementation above or the main experiment entry points.
Run it from this repository's root; `PYTHONPATH=src` is not needed; data still uses the external data directory,
and results are written explicitly into `results/component_ablation/linear/` and `results/component_ablation/nonlinear/`.
Full commands, the official DAGMA option, full-data runs, and resume instructions are in that directory's README.

```bash
python -m pytest -q experiments/component_ablation/tests
```
