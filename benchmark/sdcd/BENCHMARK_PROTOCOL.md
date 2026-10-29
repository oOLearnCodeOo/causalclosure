# Recovered SDCD benchmark: historical protocol and TOPK comparison

This directory archives the source files recovered from
`/scratch/sfeng51/SMNC_proj/benchmark/sdcd`.
The original source files are preserved byte-for-byte, including historical
postprocessing behavior. This addition does not change training, evaluation,
existing paper tables, or any other baseline.

## Source identity and scope

The 51 upstream Python files match the Git blob hashes in
[azizilab/sdcd commit 909feb3a446bf923e1d002e5781a4c979d177cf7](https://github.com/azizilab/sdcd/tree/909feb3a446bf923e1d002e5781a4c979d177cf7).
The recovered directory has no Git metadata, so this is a content match,
not a recovered execution-time commit record.
`audit/source_manifest.json` records SHA-256 hashes for the 63 original
source/configuration/license files included here.
The upstream README is preserved; notebooks and figure assets linked from it
are available upstream and are not part of this source archive.
The upstream license and third-party notices are retained.

The custom benchmark entry points are `run_sdcd.py` and
`run_sdcd_nonlinear.py`, with the observational adapter in `sdcd_obs.py`.
The adapter loads the official trainer and creates observational masks and
regimes. It also supplies an optional no-op wandb stub and a minimal Gumbel
dependency; the archived runs set `use_gumbel=False`.

## Recovered runs

The server archive contains 61 conditions x 5 datasets x 2 SEM families:
610 metrics files, 610 dataset metadata files, 610 result.pt files,
122 group logs and 122 group summaries, plus two root summaries.
The historical copy is at
`/scratch/sfeng51/uncertainty_proj/benchmark/sdcd_method/sdcd-master`.
Among 2,131 compared Python/JSON/log/result files, only the two runner files
differ between these locations, in their default input/output paths.
The archives do not represent independent replications.

`audit/d100_records.json` includes the original metrics and dataset metadata
objects for the 60 d=100 runs, their server-relative paths, and original-file
SHA-256 hashes. It preserves the linear metrics block named `threshold`
and the nonlinear block named `raw`; both denote thresholded predictions.
In the linear metrics JSON the `threshold` metrics block shadows the scalar
threshold field; the scalar value remains in dataset_meta.json/result.pt.
`audit/d100_summary.csv` recomputes means and **sample** standard deviations.
All 36 SDCD mean/std cells in paper Tables 7-9 match these records.

For these 60 runs, the saved continuous scores reproduced A_threshold through
the official threshold/DAG readout and A_topk through the archived custom
TOPK readout. Independently recomputed directed SHD and directed F1 matched
all archived values. Directed SHD is FP+FN, with a reversal costing two edits;
directed F1 is 2TP/(2TP+FP+FN). These results do not rely on the plotting
scripts' missing-variant duplication fallback.

Binary result.pt files and input datasets remain on the server, not in this
Git addition. Their structure is:

```text
sdcd_results/{linear,nonlinear}/d100_s0{200,400,500,600,700,800}_er{2,4,5,6,7,8}_result/
  run.log
  summary.json
  m={1,2,3,4,5}/
    dataset_meta.json
    metrics.json
    result.pt
```

Current input files are under
`/scratch/sfeng51/SMNC_proj/data/synthetic/gauss_{linear,nonlinear}`.
The 60 inspected inputs match the SHA-256 entries in that data directory's
`copy_manifest.json`; their ground-truth matrices and covariance condition
numbers match the result archives. The old nonlinear `/projects/...`
paths in the metadata are no longer available. The manifest establishes
the recorded copy provenance, not a new direct hash comparison with those
unavailable original paths.

## Historical training configuration

All 305 runs in each SEM family record the same configuration overrides.

| Setting | Linear | Nonlinear |
|---|---|---|
| Input scaling | standard_scale=False | standard_scale=False |
| Hidden layers | upstream default: 1 x 10 | explicit override: 2 x 10 |
| Variance model | nn | nn |
| Stage 1/2 overrides | none | none |
| Training/early-stopping overrides | none | none |
| skip_stage1 / skip_masking / warm_start | False | False |
| finetune / use_gumbel | False | False |

The runner casts X to float32 and the inspected A_raw tensors are float32.
Both stages use sigmoid networks. Stage 1 uses at most 2,000 epochs,
batch size 256, Adam learning rate 0.002, alpha 0.01, beta 0.0002,
and mask threshold 0.2, with no acyclicity penalty. Stage 2 uses at most
2,000 epochs, batch size 256, learning rate 0.001, alpha 0.0005,
beta 0.005, a linear gamma schedule with increment 0.005, power-iteration
acyclicity with 15 iterations, freeze_gamma_at_dag=True,
freeze_gamma_threshold=0.01, and output threshold 0.1.
Validation fraction is 0.2. Validation is checked every 20 epochs with
early-stopping patience 10; stage-2 stopping is gated by gamma freezing.
These are epoch caps, not per-run completed-epoch counts.

The trainer calls `set_random_seed_all(0)` internally
(`sdcd/models/_sdcd.py:128`). The outer runner seed recorded in metadata
does not become a distinct optimizer seed. The five repeats are different
generated datasets. Runtime environment versions and hardware were not
fully archived; the existing poetry.lock is not proof of the environment
used for the historical runs.

The official observational script normalizes columns before constructing
its dataset (`scripts/observational_benchmark.py:76-80,203-211`).
The recovered runs therefore do not measure the official z-scored protocol.
The nonlinear runs also override the default architecture; a future
standardization-only comparison must hold that architecture fixed.
Simply rerunning the current nonlinear CLI defaults would use one layer,
not the historical two-layer configuration.

## What is special about SDCD TOPK?

There are two separate behaviors, and they should not be conflated.

1. **DAG-constrained greedy selection.** Official SDCD's thresholded output
   sorts continuous scores and skips cycle-creating edges
   (`sdcd/models/_sdcd.py:339-366`). Our custom TOPK helper uses an analogous
   greedy DAG constraint with the oracle edge budget s0. This is a coherent
   method-specific extension, but the s0-based helper is custom benchmark
   code, not an upstream SDCD API. It is not identical to unconstrained
   global ranking top-k.
2. **Zero-score completion.** The custom helper
   (`sdcd_obs.py:284-305`) scans zero-score entries after positive entries
   are exhausted and inserts accepted edges with binary weight one until
   it reaches k. This can reintroduce edges excluded by the prescreening
   mask. It is not needed to obtain a DAG.

The comparison is:

| Implementation | Ranking input | Extra cycle rejection in TOPK | Zero-score entry becomes an edge? |
|---|---|---|---|
| SMNC runners / src utilities | A_est, after model readout | No | No |
| Linear DAGMA | returned W_est | No | No |
| GOLEM | B_est, before its separate processed output | No | No |
| COSMO | weighted adjacency | No | No |
| NOTEARS (DAGrad) | W_raw | No | No |
| Historical SDCD | continuous A_raw | Yes | Yes, when needed to fill k |

Evidence in the surrounding repository:
- `src/utils.py:323-345`, `src/utils_inter.py:351-373`.
- `runners/synthetic/run_differentiable_order_wg_newv2_debug.py:1191-1197`.
- `runners/synthetic/run_differentiable_nonlinear_newv2_inter.py:1045-1049`.
- `benchmark/dagma/utils_new.py:356-378` and
  `benchmark/dagma/run_gaussian_linear_dagma.py:246-250`.
- `benchmark/golem/run_golem.py:161-177,341-352`.
- `benchmark/cosmo-method/cosmo-main/run_cosmo.py:327-345,391-395,535-541`.
- `benchmark/dagrad/dagrad/run_dagrad_notears.py:436-453`.

Some helpers cap k at the number of nonzeros; others copy selected original
weights into an otherwise zero matrix. In either case, a selected zero
remains zero and is not counted as an edge. SDCD instead inserts a binary
edge even when the selected score is zero.

A sparse three-node input with one positive edge and k=3 produces one edge
with each of the five non-SDCD helpers above, but three edges with historical
SDCD (two zero-score insertions). On the 60 archived d=100 runs, 29 runs
contain 4,706 such insertions, all outside the stage-1 mask. All 60 archived
SDCD TOPK outputs differ from plain global top-k with the same ordering.
This establishes a protocol difference, not that every method must use
identical postprocessing or that the RAW results are invalid.

Historical TOPK is preserved in this commit. A future change should explicitly
choose between reproducing this legacy DAG-constrained protocol,
DAG-constrained selection restricted to positive support, and ordinary
global ranking top-k. Saved continuous matrices permit these comparisons
without retraining. Paper numbers must not be silently replaced.

## Reproduction entry points (not executed during this audit)

Use a separate output directory. To request the recovered architectures:

```bash
python benchmark/sdcd/run_sdcd.py \
  --data_dir data/synthetic/gauss_linear \
  --output_root results/sdcd_reproduction/linear --device cpu

python benchmark/sdcd/run_sdcd_nonlinear.py \
  --data_dir data/synthetic/gauss_nonlinear \
  --output_root results/sdcd_reproduction/nonlinear --device cpu \
  --model '{"num_layers": 2, "dim_hidden": 10}'
```

These commands illustrate explicit inputs and architecture; CPU here is a
reproduction choice, not a recovered historical device. They have not been
used to retrain the models or establish training-level bitwise reproducibility.
The documented optional dependencies must be available.

## Validation and remaining limitations

- All 55 archived Python files pass compilation without executing training.
- The 63 transferred source files match the server SHA-256 manifest.
- All 51 upstream Python files match the pinned upstream commit.
- All 60 d=100 metric records and 36 table cells were checked as described above.
- Source/result identity and numerical reconstruction do not recover the
  complete execution-time software/hardware manifest.
- Historical group summaries use population std; the paper/sample summary
  uses ddof=1. Use per-run records when reaggregating.
- The existing utils.py TN count includes diagonal entries and thus affects
  FPR; it does not affect the verified dSHD/F1-dir values. This archival
  commit does not alter it.
