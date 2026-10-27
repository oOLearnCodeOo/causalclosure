# Linear / Nonlinear Component Ablation Experiments

This collects the controlled-ablation code for decomposition, boundedness, closure, and normalization.
This directory was migrated in from the `smnc-linear-component-ablation-20260918` branch of
`oOLearnCodeOo/differentiable_framework`: linear comes from `a786423`,
nonlinear from `e35468e`. The four solver/runner files and three test files were copied verbatim,
with no changes to the algorithm, default hyperparameters, numerical backend, or evaluation rules; per-file Git blob SHAs are in
[SOURCE_MANIFEST.json](SOURCE_MANIFEST.json). This is a snapshot of experiments at a specified version, and it does not automatically track updates to `src/`.

## Why it lives here

`experiments/component_ablation/` plainly denotes "component ablation experiments," distinct from the mechanism probes in
`experiments/probes/`. This is an independent, reproducible set of experiments; it does not override the authoritative implementation in `src/`,
nor does it mix into `baselines/` or the existing main experiments under `runners/synthetic/`.

The four Python files are kept at the same directory level: nonlinear reuses the stable-GEMM, metrics, data validation, and file-writing functions from the linear file. This avoids having to change imports just to split directories, and keeps the original source code hashes consistent.

```text
experiments/component_ablation/
├── README.md
├── SOURCE_MANIFEST.json
├── MIGRATION_VALIDATION.md
├── smnc_linear_ablation.py
├── run_smnc_linear_ablation.py
├── smnc_nonlinear_ablation.py
├── run_smnc_nonlinear_ablation.py
└── tests/
    ├── test_smnc_linear_ablation.py
    ├── test_smnc_linear_ablation_audit.py
    └── test_smnc_nonlinear_ablation.py
```

**All commands below are run from the root of the `CausalClosure` repository; `PYTHONPATH=src` is not needed.**
Experiment data is not copied into the repository; results are explicitly written into `results/component_ablation/` uniformly.
Do not omit `--out-dir`: to keep the code fully identical before and after migration, the runner still internally keeps the old relative-path defaults.

## Which components are compared

| Data/entry point | Default comparison | Explanation |
|---|---|---|
| Linear | `dagma` → `wg` → `bounded_wg` → `closure_raw` → `smnc` | Each adjacent comparison corresponds to decomposition, boundedness, closure, and normalization respectively |
| Nonlinear | `dagma` → `closure_raw` → `smnc` | The same nonlinear MLP is fixed, comparing closure and normalization |

Both entry points support `--include-official-dagma`, which adds `dagma_official`, which actually calls the installed official package.
`dagma` is a matched-optimizer/network baseline implementation, and it does not claim to call the official package. The linear official NumPy version runs
on CPU, so its runtime should not be directly compared against the CUDA version; the nonlinear official PyTorch version uses the selected device.

The nonlinear structural quantity is induced from the first-layer weights: `A[i,j]=||fc1[j,:,i]||_2`, `G=A/(A+c)`,
which is not an independently trainable W/Z decomposition, so there is no fabricated duplicate "decomposition-only" row. In both experiment sets, `closure_raw` and `smnc` differ only in gamma. The component differences are conditional increments,
which does not mean the components are independent of each other, necessarily improve results, or simply add up. All external order cues and hard reverse masks are disabled throughout.

## Environment and tests

Use the existing Python >=3.10, NumPy, PyTorch environment; do not reinstall cluster CUDA/PyTorch for this migration.
Tests require pytest; the official comparison requires the dagma package. When the official package is missing, no other implementation is substituted for it.

```bash
python -m pytest -q experiments/component_ablation/tests

python experiments/component_ablation/run_smnc_linear_ablation.py \
  --smoke --device cpu --out-dir results/component_ablation/smoke_linear

python experiments/component_ablation/run_smnc_nonlinear_ablation.py \
  --smoke --device cpu --out-dir results/component_ablation/smoke_nonlinear
```

Smoke is a small-scale pipeline check, not a method-accuracy experiment. Repeating a smoke run should use a new output directory, or keep the original settings and add
`--resume`. The historical source-code comparison in the tests requires explicitly providing `SMNC_REFERENCE_MODULE` and
`SMNC_NONLINEAR_REFERENCE_MODULE`; when not provided, 5 and 6 tests are skipped respectively. When the official package is not installed,
another 5 are skipped. Do not treat skipped as passed, and do not treat an old test record from the source commit as this run's result.

## Full linear run

```bash
python experiments/component_ablation/run_smnc_linear_ablation.py \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear \
  --out-dir results/component_ablation/linear \
  --all-data --include-official-dagma --device cuda --dry-run
```

After confirming the count, remove `--dry-run` to start training. With N datasets found, the default five groups give 5N runs,
and 6N with the official baseline added. The linear scanner reads `.pt` files with matching names and does not automatically determine the data-generation mechanism;
make sure to point it only at the linear data directory, never at a parent directory mixed with nonlinear/old results.

## Full nonlinear run

```bash
python experiments/component_ablation/run_smnc_nonlinear_ablation.py \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_nonlinear \
  --out-dir results/component_ablation/nonlinear \
  --all-data --include-official-dagma --device cuda --dry-run
```

After confirming the manifest, remove `--dry-run`. The default three groups give 3N runs, and 4N with the official baseline added.
By default it scans `*nonlinear*.pt`; for non-standard naming you can explicitly set `--file-glob '*.pt'`, but the data directory
must genuinely contain only the target nonlinear data. Nonlinear uses a real MLP, with full-sample forward/backward passes, not minibatches.

Both entry points' `--all-data` ignores the dims/ers/seeds filters. To do a subset first, replace it with:

```text
--dims 60 90 --ers 2 8 --seeds 1 2 3 4 5
```

File names need d=, s0=, m=; s0/d is currently required to be an integer; the content needs X/W_true, with the edge count matching s0.
Dry-run only checks file discovery and configuration; it does not mean the data tensor content has been fully validated.
Use `--trust-pickle` only for your own trusted old-style NumPy/pickle `.pt` data.

## Default settings and interpretation boundaries

| Setting | Linear | Nonlinear |
|---|---|---|
| T / nominal update count | 5 / 90,000 | 5 / 50,000 |
| Learning rate | 0.005 | 0.0002 |
| mu_init | 10 | 0.3 |
| lambda1 | 0.01, applied to A | 0.0001, applied to fc1 |
| Extra L2 | none | Adam coupled weight decay: mu × 0.005 |
| mu_cycle | 1 | 0.1 |
| readout | smnc_final | smnc_all |
| RAW threshold | 0.1 | 0.2 |
| nonlinear hidden / depth | n/a | 20 / 1 |

Both backbones are float64, the head defaults to float32, TF32 is disabled, and early stopping is disabled by default.
Domain-failure retries may change the actual number of updates, s, and the learning rate; see the audit for details. This is a fixed-configuration ablation,
not a best-of comparison after each method is separately tuned. A fair coefficient-sensitivity experiment for normalization should be run as its own separate pairing;
do not select coefficients based on the test-graph ground-truth recovery score.

By default, the two closure arms share stable_gemm and have logit hard clip disabled; exact/float64 can be used for numerical diagnostics.
Stable GEMM can still underflow under extreme score differences. Nonlinear additionally keeps `legacy_clipped` as a historical numerical implementation for comparison; raw/normalized must not use different backends. By default, nonlinear allows self-input during training,
penalized by the barrier, and the diagonal is zeroed out at export time; the audit saves diagonal_max before zeroing. This is not an explicit
zero-self-input model; `--no-allow-self-loops` should be used together with it and must not be run alongside the current official adapter.

## Output and resuming

```text
results/component_ablation/
├── linear/       # Per-method results, summary, paired_summary, etc. for linear data
├── nonlinear/    # Per-method results, summary, paired_summary, etc. for nonlinear data
├── smoke_linear/ # Optional, small-scale pipeline check
└── smoke_nonlinear/
```

These directories are created by the run commands; the migration does not upload datasets, model weights, or historical results.
Each run saves the continuous A, the thresholded A, the TOPK computed from the continuous A, as well as configuration, audit, and model state.
`summary.csv` shows per-method metrics, `paired_summary.csv` shows the component increment on the same m; also check
`counts.csv` and `run_status.json` for failure/pending counts. The set of successfully paired runs can still have selection bias.
TOPK uses the oracle s0 and is only a ranking diagnostic; it does not replace RAW; there is no post-hoc edge-removal projection onto a DAG.

Only the original command plus `--resume` will skip already-verified successful results. After the data path, environment, or configuration changes, do not forcibly
reuse the old manifest; use a new output directory instead. Each output directory can have only one writing task at a time; nonlinear's
.writer.lock must only be cleaned up after confirming there is no active writing process.

The actual validation scope of this migration is in [MIGRATION_VALIDATION.md](MIGRATION_VALIDATION.md).
