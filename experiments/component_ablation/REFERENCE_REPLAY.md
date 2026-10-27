# Replaying the Linear Ablation with Existing Per-m Configurations

Entry point: `run_linear_reference_ablation.py`. Only adds a linear experiment entry point; it does not modify nonlinear,
the original solver, or the existing fixed-configuration ablation program.

## Why we can't just rewrite a command with a fixed lambda1

`smnc_rep_0807_per_m_lambda` stores the final configuration per dataset. The z and mu policy in the directory name
cannot substitute for each `metrics.json`'s `cfg_used`. This entry point reads them directly, and reconstructs the same dataset/initialization from the JSON's
`dataset_path` and `seed`, rather than recomputing a bucketing strategy or re-tuning. It calls this repository's `src/differentiable_order_wg_newv2_debug.py`, not the earlier simplified ablation solver.

| variant | The one change relative to each reference sample's cfg_used |
|---|---|
| `bounded_wg` | `mu_cycle = 0` |
| `closure_raw` | `smnc_gamma = 0` |
| `smnc` (optional check) | no configuration changed |

`lambda1`, `z_init_offdiag`, `mu_init`, `mu_cycle_factor`, `cycle_every`, `tol`,
`warm_iter/max_iter`, threshold, head dtype, backend, logit clip, etc. all keep each sample's own value.
For example, if the reference has z=-5, clip=50, it will not be silently swapped for the old ablation entry point's z=-4, clip=0.
It does not accept a CLI override of fixed training hyperparameters, to avoid overriding the per-m configuration; a missing/extra cfg field errors out directly,
rather than being filled in from a new default. The reference must be a normalized SMNC with no cues, no hard mask, and barrier_on=A. The two modified versions use their own separate processes; this is still not training a single model on merged data.

## Command

Run from the root of the CausalClosure repository (which may be locally named SMNC_proj on the server):

```bash
git pull --ff-only

python experiments/component_ablation/run_linear_reference_ablation.py \
  --reference-root /scratch/sfeng51/SMNC_proj/results/smnc_rep_0807_per_m_lambda \
  --out-dir results/component_ablation/linear_per_m_lambda_matched_mps \
  --variants bounded_wg closure_raw \
  --device cuda --threads 1 --mps on --exclusive-gpu \
  --dry-run
```

dry-run prints the per-sample lambda1, z, mu, and changed_cfg_fields, without starting GPU training or MPS.
After confirming the manifest, remove `--dry-run` to train both versions. For your own trusted old NumPy/pickle .pt files
you may add `--trust-pickle`; do not use this option on unfamiliar files.

**This new entry point does not need `--data-dir`, `--all-data`, or a trailing `--` separator.**
When no filter is given, it uses all matching reference metrics under reference-root; the data path comes from each JSON.
If this root directory contains duplicate policies/configurations, the same (d,s0,er,m) will error out explicitly; in that case
point reference-root precisely at the corresponding unique policy subdirectory — it will not arbitrarily pick one configuration for you.
Optional `--dims 60 90 --ers 2 8 --seeds 1 2 3 4 5` to do a subset, or `--limit 1` for a single-sample check.

MPS ownership, UUID selection, and client PID checks reuse `run_parallel_ablation.py`:
`--mps on --exclusive-gpu` can only be used with an approved, exclusive whole-card allocation with no other compute process running.
This flag does not itself request a GPU. For an existing site-configured service, use `--mps existing`, adding
`--mps-pipe-dir /path/to/approved_pipe` as needed; this will not shut down the external service.
Any still-running old experiment and its managed MPS lifecycle must be handled separately — do not start another controller on the same card,
and do not let an external client depend on a service that an old launcher is about to shut down. For a plain two-process setup, use `--mps off`.

Output goes to a new directory; do not use the old `linear_missing_mps` path, and do not add resume on top of it.
The same new command plus `--resume` can continue from already-verified successful results. A change in configuration, reference JSON, data, or source code causes the resume to be refused.

## Results, interpretation, and limitations

Output is `<out>/<variant>/d*_s0*_er*_result/m=*/{metrics.json,result.pt,train.log}`.
Each run records `cfg_reference`, `cfg_used`, and `changed_cfg_fields`, and stores the reference JSON and data hashes.
The data is only used for tensor reading and validation; the true graph is used only for verification/evaluation and is not passed into the solver.

It saves raw, the topk computed from the continuous A, and `topk_after_threshold` (ranked from the already-thresholded A).
The latter only aligns with the "threshold first, then TOPK" convention; it does not claim bit-identical tie-breaking across different libraries — comparisons against historical results should state the exact ranking rule being used. The continuous A and the thresholded A are both exported, so they can be uniformly recomputed if needed.
`summary.csv` / `paired_summary.csv` summarize the new version when the process finishes; pairing only uses the same m where both sides succeeded.
The historical normalized metrics are kept in the reference data; they are not automatically disguised as a third arm that has actually been rerun.

Matching configuration does not mean the old results have been verified to be bit-identically reproducible: if the old source code/hardware differs, this still needs to be verified.
A new out-dir with `--variants smnc --limit 1` can be used separately to replay the original configuration for a check.
This does not eliminate the risk of test-set leakage in the historical parameter choices, nor does it represent any method's best performance after independent, fair tuning.
The total MPS time is not an exclusive-GPU method runtime; the new program does not change the solver's successful training trajectory,
but it only performs an additional check of the outer stages' success count and the finiteness of the output; it does not claim to fix all of the historical solver's domain-detection boundaries.

## Validation

12 new CPU tests passed, covering per-sample lambda/mu preservation, single-field intervention, missing-field rejection, duplicate-configuration rejection,
numerical consistency with directly calling the same solver, two independent CPU workers, and resume/corruption/config guards.
The tests use synthetic reference JSON and small data; they did not read the actual smnc_rep_0807_per_m_lambda result files on the server, did not run real CUDA/MPS, and did not verify that its full set of historical results has been exactly reproduced.

```bash
python -m pytest -q experiments/component_ablation/tests/test_linear_reference_ablation.py
```
