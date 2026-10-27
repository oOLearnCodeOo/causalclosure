# Replaying the Nonlinear Ablation with Original Per-Sample Configurations

Entry point: `run_nonlinear_reference_ablation.py`. Calls
`src/differentiable_nonlinear_newv2.py` directly, not the simplified `smnc_nonlinear_ablation.py`,
and does not modify the existing linear entry point, solver, or nonlinear solver.

## Reference directory and intervention

A directory of **normalized nonlinear results** must be provided, containing
`d*_s0*_er*_result/m=*/metrics.json`, the full `cfg_used`, `dataset_path`, and `seed`.
`smnc_rep_0807_per_m_lambda` is the earlier linear reference and cannot be used to initialize nonlinear.
An inconsistent configuration schema, a duplicate dataset mapping to multiple configurations, or the presence of actual order cues all error out; nothing is guessed.

| variant | The one change relative to that sample's original cfg_used |
|---|---|
| `no_cycle` | `mu_cycle=0`, the same nonlinear backbone with the cycle loss removed |
| `closure_raw` | `smnc_gamma=0`, keeping the original cycle coefficient and schedule |
| `smnc` | no configuration change, used to verify replay of the original result |

By default `no_cycle` and `closure_raw` are run together; normalized is not rerun. To add only unnormalized, use
`--variants closure_raw` (a single process). `no_cycle` is not an independent WG decomposition, nor does it claim to be the official
DAGMA; it keeps every other term of the original model, including any additional regularization term that may exist in the reference configuration.

Each sample's own hidden/depth, lambda_A_l1, lambda_dec_l2, mu_init, cycle_every,
cycle_scales, head dtype, the temperature other than gamma, sqrt epsilon, logit clip, A-to-p mapping,
threshold, initialization seed, number of training steps, and early-stopping settings are all unchanged. The closure numerical backend in the original solver
is also not swapped for another implementation. CLI overrides of fixed training hyperparameters are not supported.

The reference's `hard_forbid_direct_from_order=True` can be kept: when `used_order=false` and
`order_mode=none` are explicit and no cues are passed, this flag produces no hard mask. A historical result's
`dataset_order_mode=legacy` is also acceptable, but it must simultaneously record `order_source=none`, an empty
`order_value`, and empty `ord_stats`; the original runner does not read legacy cues when `order_mode=none`.
The program does not change this field just to make the directory name look nicer, nor does it pass cues inside the data into fit.

Some samples in the old results have `cfg_used.mu_order=1` but no actual order cues; the replay keeps this
per-sample coefficient. When the original solver receives empty supervision, the order loss is 0, so there is no need to rewrite the configuration.

## Updates and checks

Run from the root of the CausalClosure repository (your server directory may be named SMNC_proj):

```bash
git pull --ff-only
python -m pytest -q experiments/component_ablation/tests/test_nonlinear_reference_ablation.py
```

The variable below comes from the normalized nonlinear path currently referenced by
`analysis/plots_gaussian_nonlinear_benchmark_withsmnc_top3abbr.py`. **The server scratch was not accessed this time, so the path's continued existence cannot be guaranteed.**
If the experiment directory has been moved locally, change the variable to the actual nonlinear reference directory — do not change it to the linear directory.

```bash
REF_NONLINEAR='/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_newv2_inter_output/no_order__mode=none__incmp=0__barrier=A__mu=0.3__muord=0__mucyc=0.1__lr=0.0002__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=20'

python experiments/component_ablation/run_nonlinear_reference_ablation.py \
  --reference-root "$REF_NONLINEAR" \
  --out-dir results/component_ablation/nonlinear_reference_matched_mps \
  --variants no_cycle closure_raw \
  --device cuda --threads 1 --mps on --exclusive-gpu \
  --dry-run
```

Dry-run reads and validates the per-sample JSON/schema and prints the actual parameters, without starting MPS/training; the tensor content and
data hash are checked in the formal phase. Not passing a filter replays all reference samples; `--all-data`,
`--data-dir`, or a trailing `--` are not needed. A subset supports `--dims ... --ers ... --seeds ...`; `--limit 1` can be used for a trial run.

After confirming, remove `--dry-run` to start both groups at once. Use `--mps on --exclusive-gpu` only with an already-approved, exclusive whole-card allocation where the site allows user MPS;
for an existing approved service use `--mps existing`, specifying the pipe as needed.
Do not start another controller on a GPU currently occupied by linear, and do not attach to a service that an old launcher is about to clean up.
The MPS lifecycle and actual worker PID verification reuse `run_parallel_ablation.py`; its policy is not changed.

First verify that one original normalized sample can be replayed, under a **new out-dir**, using `--variants smnc --limit 1`.
This is more reliable than directly assuming the old results are bit-identical to the current source code/hardware. To load your own old pickle/NumPy .pt
files, add `--trust-pickle`; do not use this option on untrusted files.

## Initialization precision (an environment setting not part of cfg_used)

The current original nonlinear runner does not call set_default_dtype; the original decoder's fc2 is allocated and randomly initialized using the global default
precision, and then converted to float64. So the linear global float64 setting cannot be directly reused here, or even with the same seed the initial network would change.

The new entry point defaults to `--initialization-dtype float32`, matching that original runner's behavior in a fresh process.
**Backbone training is still float64**; the head uses the dtype from each sample's cfg_used. If your local
runner at the time additionally set global float64, add `--initialization-dtype float64` to all groups together; this setting
is written into the manifest. The program saves the SHA256 of every initial state_dict and checks that the initial values match across the new groups.
The old cfg_used alone cannot recover an unrecorded historical global dtype; replay a small normalized sample from the original when needed.
PyTorch default-dtype documentation: https://docs.pytorch.org/docs/2.7/generated/torch.set_default_dtype.html

## Output and resuming

Each variant is saved independently to `<out>/<variant>/d*_s0*_er*_result/m=*/`, containing metrics.json,
result.pt, and train.log. The initial/final network parameters, the original continuous adjacency, and the original solver's thresholded adjacency are saved separately.
`topk` is ranked from the continuous adjacency; `topk_after_threshold` is ranked from the already-thresholded adjacency. The latter is used to check against the historical
convention, but the tie-breaking rule does not claim to be exactly consistent across different implementations. Both are oracle-sparsity diagnostics.

The root directory has summary.csv, per_run.csv, paired_differences.csv, paired_summary.csv,
counts.csv, run_status.json, parallel_status.json, manifest.json, and logs for each launch.
The original normalized's raw metrics are compared separately in reference_comparison.csv, labeled
`historical_normalized_not_rerun`, so the old result is never disguised as a successful run from this round.
Pairing only uses results where both sides succeeded on the same dataset; paired_summary lists the number of failed/incomplete pairs separately.
Concurrent elapsed time is not an exclusive-GPU method runtime; a file's existence does not mean the task succeeded.

Use a brand-new output directory; do not reuse the previous fixed-configuration nonlinear directory. The same command plus `--resume`
only skips successful results that pass verification. A change in the reference JSON, data, source code, initialization dtype, MPS mode, or parameters
causes the resume to be refused; results must not be forcibly mixed by deleting the manifest. The reference and output must be mutually exclusive directories.

## Validation scope for this round

New tests: **29 passed**: per-sample parameter preservation, single-field-only changes, NaN auxiliary-metric handling, rejection of a linear configuration,
rejection of actual cues/duplicate configuration, full-parameter consistency with the original solver for three interventions under two initialization dtypes,
three real CPU workers (two synthetic datasets, six fits total), resume, corrupted results, and failure auditing.
The MPS-related tests only mock-verify the worker PID check and lifecycle delegation; this is not an actual CUDA/MPS test.
The two existing linear test files were also run; combined total **59 passed / 8 skipped**, which is not the full test suite for the whole repository.
Of the 8 skipped, 5 are because the historical linear reference was not specified, and 3 because the official DAGMA package is not installed.
Environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, pytest 9.0.2.
The actual nonlinear results on the server were not read, and nothing was run on A100/MPS or submitted as a Slurm job.
