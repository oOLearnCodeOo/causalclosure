# Exp Synthetic Data Generation

The historical raw data has been copied as-is, with the original fields, into `data/synthetic/{exp_linear,exp_nonlinear,gauss_linear,gauss_nonlinear}/`.
The historical code is archived unchanged in `legacy_exp/`. The exact original batch-generation entry point has not been confirmed.
**This entry point is the new protocol exp_sem_v1, and it does not claim bit-identical reproduction of the old data.**

## Generative model

- An ER random DAG with d variables and exactly s0=er*d edges; X is generated in topological order.
- Linear: edge weights are sampled uniformly from [-1.5,-0.5] or [0.5,1.5], x_j=X_pa W_pa,j+noise.
- Nonlinear: by default uses the existing simulate_data_v2's MLP (100 hidden units, sigmoid); mim is also available as an option.
- The noise is an uncentered exponential distribution; `--noise-scale` is the scale (mean), not the rate, defaulting to 0.2.
- Default n=10000, m=1..5. X is not standardized and is saved as float32; the graph direction is [source,target].
- The two SEMs use the same DAG but independent random streams. Generating separately, generating together, changing task order, or changing the number of workers does not change the graph and X for the same task. Dependency version changes may still affect results.
- Each file saves W_true, X, d/s0/er/m/seed/config; linear additionally saves W_weighted. Full noise, seed stream, code hash, and dependency versions are written into config and manifests/*.json.
- By default, G_obs/Mask are not generated, to avoid overhead that unordered experiments do not need; `--sample-num 1000` saves these two items. This option does not change W_true or X.

## Commands (run from the SMNC_proj root)

First check with a dry run, then remove `--dry-run` to run for real. A separate new batch is recommended, to avoid mixing with historical data:

```bash
PY=/home/sfeng51/.conda/envs/uncertainty/bin/python
$PY data_generation/run_exp_data.py \
  --family both --dims 100 --ers 2 4 5 6 7 8 --mids 1 2 3 4 5 \
  --out data/synthetic/exp_generated_v1 --workers 4 --dry-run
```

Separate entry points:

```bash
$PY data_generation/run_exp_linear.py --dims 100 --ers 8 --out data/synthetic/exp_generated_v1
$PY data_generation/run_exp_nonlinear.py --dims 100 --ers 8 --out data/synthetic/exp_generated_v1
```

Output structure:

```text
exp_generated_v1/
  exp_linear/dag_data_d=100_s0=800_m=1_without_standardization_exp_linear.pt
  exp_nonlinear/dag_data_d=100_s0=800_m=1_without_standardization_exp_nonlinear.pt
  manifests/exp_linear_d100_er8_m1.json
  manifests/exp_nonlinear_d100_er8_m1.json
```

No existing target is overwritten. `--skip-existing` checks the configuration, code/dependency versions, and SHA-256, and skips on a match; it errors out on a mismatch or incompleteness.
Different nodes should split work using non-overlapping --dims or --mids, using the same base-seed; by default each worker uses 1 BLAS thread.
The default ER set follows 2,4,5,6,7,8; ER3 must be added explicitly if needed. A small d that cannot accommodate the required edge count prints SKIP.
Large-scale generation has not yet been started by this round's copy/code-creation operation.
