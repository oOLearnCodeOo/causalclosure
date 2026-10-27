# Continuous Data Recovery Trajectories: Decomp / unnormalized / normalized

## New v2 analysis

See [METRICS.md](METRICS.md): AP/skeleton/orientation, differences between the continuous model and the exported graph, optional Jacobian, and a one-step comparison at the original outer-stage boundary. Training is unchanged; diagnostics can read already-completed fits from a separate process. Follow-up work notes are in [WORK_HANDOFF.md](WORK_HANDOFF.md).

## Research question

**Given the same original continuous observational data X, three arms start from the same normal initialization and call the original `solver.fit` in full.**
This experiment explains the component-level differences in recovery: when candidate relations appear, how true/false edge strength diverges, at which stages FP/FN and orientation errors change, and how these changes relate to the joint update of the data fit and the magnitude/structure parameters.
This is not a new primary benchmark, nor a synthetic cycle-decycling probe.

This directory does not generate new data, does not plant back-edges, does not initialize from the true parameters/true graph, does not freeze W, does not prescribe an edge-removal cost, does not replace the fitting objective, does not add order information, and the main training does not fork at intermediate checkpoints (an optional offline one-step diagnostic at the outer-stage boundary is in METRICS.md). The true graph is used only for input-integrity checks and offline evaluation after `fit` returns; it never enters the optimizer. The production `src/` code and the existing experiment/MPS entry points are not modified.

## Strict matching across the three arms

Each existing `normalized` result's `metrics.json` provides the full `cfg_used`, `dataset_path`, training `seed`, and `d/s0/er/m`. Settings and locations are read only from the JSON; the reference model's weights are not used.

| Run name | The one change relative to that sample's original normalized `cfg_used` |
|---|---|
| `decomp` | `mu_cycle=0` |
| `unnormalized` | `smnc_gamma=0` |
| `normalized` | no config change, rerun in full |

The three arms share the same decoder, lambda, mu/s schedule, learning rate, initialization, temperature, numerical backend, head dtype, clipping, readout range, threshold, warm/max_iter, and early-stopping settings. Raw does not switch to a different readout: it keeps the reference's final/all-scale setting and only changes gamma. The actual initialization parameter hashes must match.

For linear, `decomp` is an explicit bounded W/G, with W/G fully jointly learned. Nonlinear uses the same name for command uniformity, but it actually means `no_cycle` on the original induced-structure backbone — **it is not an independent W/G decomposition, nor is it official DAGMA**; all decoder parameters are still trained. Do not compare the absolute loss values across the two families. The main comparison is decomp vs. normalized; raw is used for attribution, and the three arms are not required to show a strictly monotonic performance ordering.

This is a component-level intervention under the original reference configuration, not a best-of comparison after separately tuning each method. Each dataset's original configuration may differ, so it cannot be claimed that the whole experiment uses a single set of hyperparameters. With the original early stopping kept, the three arms share the same training cap, but the actual number of steps may differ and is recorded in every case. Historical normalized scores are listed separately for verification, and must never be filled into a new pairing as if it were a newly completed training run.

## First-round scope

Default per family: d=60, ER=4/8, m=1..5, 10 existing datasets, 30 training runs; 60 runs total across the two families. ER=s0/d, so s0=240/480; m is the data-repetition index, not the training seed. n=10000 is checked by default; it is neither sliced nor auto-adjusted against the training budget. Linear/nonlinear use their own respective original data; they are not treated as the same X.

First check config replay of the original results and the full three-arm trajectory for one sample, then run the full selection. Seeds or checkpoints are not chosen based on which method wins, and there is no prior guarantee that normalized will improve recovery.

## Code and observation approach

- `common.py`: input and config validation, metric computation.
- `record_training.py`: a read-only observer subclass that still calls the original fit/minimize/optimizer; it does not split up training.
- `run_recovery.py`: full paired training, original parameter snapshots, failure and resume logging.
- `analyze_recovery.py`: independently recomputes recovery metrics, edge addition/removal, and cycle diagnostics after training ends.
- `run_server.sh`: a CPU/CUDA convenience entry point; it does not manage Slurm/MPS.
- `tests/test_recovery.py`: full-parameter consistency tests against the unwrapped original solver, plus IO/metric tests.

By default, a snapshot is saved before every 1000 updates and at the start and end of each outer-stage attempt. Failed/rolled-back attempts are listed separately and are not spliced into a single successful trajectory. The local_updates count is the number of updates proposed by that attempt; linear's domain rollback may revoke or shrink a previous proposal, so not every index represents a finally accepted step. Elapsed time includes logging overhead and should not be used to claim exclusive-GPU method runtime.

Snapshot contents: for linear, A/Wf/G/M/Z; for nonlinear, A, the induced G, and the full decoder state_dict; plus stage, attempt, mu, mu_cycle, s, learning rate, fit_score, and some routine regularization statistics. The actual training covariance and scale factor are saved. Linear fit_score is the scaled score used internally by the original solver; fit_scale is listed separately.

**Snapshots are not resumable optimizer checkpoints**: Adam momentum is not saved, and there is no mid-run resume/fork. `--resume` only skips fits that are complete and pass hash verification; an interrupted single fit must be explicitly rerun from the original seed.

## Running on the server

Run from the repository root, on a compute node with an existing GPU allocation, in the Python environment where you can already run both solvers. This directory depends only on the Python standard library, NumPy, and PyTorch; no new plotting library or NetworkX is needed.

```bash
cd /scratch/sfeng51/SMNC_proj
R=experiments/recovery_trajectories
python -m unittest discover -s "$R/tests" -v
```

Below are the reference locations from an earlier repo replay note; **this time we did not access the server scratch to confirm they still exist**. If the directory has moved, only change these two variables, and do not treat the linear reference as the nonlinear reference:

```bash
export REF_LINEAR="$PWD/results/smnc_rep_0807_per_m_lambda"
export REF_NONLINEAR='/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_newv2_inter_output/no_order__mode=none__incmp=0__barrier=A__mu=0.3__muord=0__mucyc=0.1__lr=0.0002__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=20'
```

If a root directory contains multiple configurations with the same d/er/m, you must narrow it down to a single experiment directory; the program will not choose for you based on score or timestamp. When moving old data, you may additionally pass `--data-dir /absolute/path`, which locates files by their original basename and records the new data hash.

### 1. Full dry-run precheck, no training started

```bash
TRUST_PICKLE=1 bash "$R/run_server.sh" linear --dry-run
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --dry-run
```

`TRUST_PICKLE=1` is only for your own trusted historical NumPy/pickle `.pt` files; it can be omitted for pure-tensor files. Dry-run reads the full content of all selected JSON and .pt files, checks shapes, n, true-graph edge count, missing/duplicate samples, full schema, and absence of cues, and prints the actual step count/lambda/head etc. without creating output. It is compatible with the legacy dataset_order_mode=legacy, but must also explicitly record used_order=false, order_mode=none, order_source=none; it does not modify old records, nor does it pass the Order tensor from the .pt file into fit.

### 2. Single-sample, three-arm, full-budget check

```bash
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/linear/single_case \
  bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/nonlinear/single_case \
  bash "$R/run_server.sh" nonlinear --resume
```

Check historical_reference_check.csv to verify this run's normalized result is close to the historical result. Historical global dtype, source version, and hardware may not be recorded, so bit-identical reproduction of old scores cannot be guaranteed; the actual pairing uses only the three arms newly run in this round. By default, linear initializes with dtype=float64 and nonlinear with float32; the backbone is trained in float64 for both, the head keeps cfg_used, and TF32 is disabled. If the historical nonlinear run explicitly used global float64, all three arms should jointly set INIT_DTYPE=float64 and use a new OUT. Do not change the setting for only one of the arms.

### 3. Formal run: d60, ER4/8, m1..5

```bash
TRUST_PICKLE=1 bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --resume
```

Each command automatically runs all data and all three method arms in sequence. The script does not create background processes, does not request Slurm, does not start/stop MPS, and does not modify CUDA_VISIBLE_DEVICES; it uses the currently allocated visible GPUs. The MPS pipe/visible devices are recorded per session, but a change there does not by itself block resuming on a newly allocated GPU with the same numerical environment.

Filtering example (use a different OUT for a different selection):

```bash
TRUST_PICKLE=1 DIMS=60 ERS=8 MIDS='1 2 3 4 5' \
  OUT=results/recovery_trajectories/linear/er8 \
  bash "$R/run_server.sh" linear --resume
```

Changing the data selection, variants, logging frequency, reference configuration, source code, or numerical environment requires a new OUT. Failed/interrupted fits under the same protocol are resumed with the original command plus `--resume --retry-failed`: the old directory is archived to previous_attempts/, and the fit is rerun from the original seed. It will not overwrite a file that succeeded but is corrupted. One OUT holds an exclusive lock; do not write to it concurrently.

## Output and interpretation

Default output: `results/recovery_trajectories/{linear,nonlinear}/d60_er4_8/`.
Analysis runs automatically on successful completion, and can also be run separately on a directory that did not fully finish but has some successful fits:

```bash
python "$R/analyze_recovery.py" --out results/recovery_trajectories/linear/d60_er4_8
python "$R/analyze_recovery.py" --out results/recovery_trajectories/nonlinear/d60_er4_8
```

| File | Purpose |
|---|---|
| paired.csv / paired_summary.csv | The recovery difference for the same data and same actual initial value, delta = latter minus former; only uses pairs where both sides succeeded |
| per_run.csv / run_status.json / run_status.csv | Completed, failed, and not-run are kept separate; failures are not given a filler empty-graph score |
| trajectory_success.csv | Per-stage fit score, SHD/F1/TP/FP/FN, reversed edges, number of predicted edges, AP, TOPK, true/false edge score quantiles, Wf/G group means, true/false edge additions/removals between adjacent snapshots |
| trajectory_all_attempts.csv | Additionally retains the raw records of failed retries; not treated as a single successful curve |
| cycle_diagnostics.csv | Cycle-containing edges at A in 0.01/0.1/0.3 and G in 0.1/0.5, the shortest cycle length containing each edge, and SCC diagnostics |
| historical_reference_check.csv | New normalized results compared against old records, for replay verification only |

Each `d*_s0*_er*_result/m=*/{decomp,unnormalized,normalized}/` also has cfg_used, train.log, trace_index.json, snapshots/*.npz, and final.npz. Files are kept so specific edge trajectories can be inspected afterward.

SHD=FP+FN, a reversed edge counts as two, signed linear uses abs(A), diagonal excluded. AP correctly merges ties; TOPK ranks from unthresholded adjacency over nonzero candidates, using the true s0, and is only an oracle sparsity diagnostic. The analysis reconstructs A from the saved parameters and checks metrics/all file hashes.  The Cycle column classifies by the shortest cycle each edge participates in; it does not enumerate all cycles, and still less can it substitute for the recovery metrics.

The first round should report back paired.csv, trajectory_success.csv, cycle_diagnostics.csv, run_status.csv, and manifest.json. Do not cherry-pick a favorable seed, and do not compare methods using differently defined total objectives.
The source code's original numerical implementation is kept as-is, including possible clipping/underflow behavior; the recovery differences in this experiment cannot automatically be extrapolated as a property independent of all numerical backends. Full test scope is in VALIDATION.md; there are no server performance results corresponding to this directory.
