# new_hardgate validation — 2026-09-27

Repository baseline read live: `hyan46/CausalClosure`, main at
`f175e134dc90e957e1d483b2ef79dbd121a3d26b`.
The original linear source used locally was extracted from the supplied experiment archive;
its Git blob SHA was verified as `8ce878e1fb5fe36bec0464fa4449d3151436f458`, matching the repository.
No original solver, nonlinear file, old experiment, or MPS launcher was edited.

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5; torch CPU threads=1 in tests.

Executed:

```bash
python -m unittest discover -s experiments/new_hardgate/tests -v
# Ran 20 tests — OK
python -m compileall -q src/new_hardgate_linear.py experiments/new_hardgate
```

Coverage:

- Exact binary forward, straight-through surrogate backward, and zero contribution of a closed edge
  even when its weight is large; weight gradient is zero for that sampled closed connection.
- Bernoulli probabilities independent of relaxation temperature, with 80,000 draws.
- Batch covariance loss identical to direct centered sample residuals.
- Exact Bernoulli expected loss AND gradients verified by enumerating all 2-node masks.
- Inverse W/P rescaling preserves the mean but no longer preserves expected prediction risk.
- Identical raw closure with gamma0/1; finite exact-reference gradients at d=2;
  float32 head actually receives float32 tensors and returns gradients to float64 parameters.
- Identical initialization across variants and isolated random generators.
- M and Z update in soft, hard-ST, and exact-expectation modes for all variants.
- Callback exports do not alias parameters; recording frequency does not alter fitted values.
- Invalid logdet domain rejected even in a case where determinant sign is positive.
- Rejected proposals restore both parameters and Adam state and reuse the SAME mask.
- Gate support and nonzero-weight support are explicitly distinct.
- Invalid configurations, missing datasets, dry-run with no output, signed/reversed edges and AP ties.
- Complete six-fit CLI execution, recomputed exports/metrics, paired initialization hashes,
  successful resume without rewriting, changed-protocol and corrupted-artifact rejection.
- Failed fits require explicit retry; earlier failed artifacts are archived before restart.

Fixtures are d=4, n=64, with only 7–9 accepted updates per fit. Scores from them are NOT scientific
recovery results or a performance benchmark. Test subcases are not independent experimental seeds.
This is a new solver: no optimizer parity with the old production fit is claimed.

Not tested: CUDA, MPS, HPC paths, complete-budget recovery, stochastic convergence, or general
improvement in SHD/F1. Server users should preflight and run one original dataset first.
No jobs remain running in the background.
