# Validation — recovery trajectories and prediction-to-graph diagnostics

Validated on 2026-09-27. Implementation validation only, not a recovery-accuracy result.
No user server data, HPC tasks, CUDA/MPS execution or full-budget scientific runs were used.

## Environment and original solver identity

Python 3.13.5; PyTorch 2.10.0+cpu; NumPy 2.3.5; CPU tests use one thread.
Inspected repository baseline: f175e134dc90e957e1d483b2ef79dbd121a3d26b.
GitHub source blob IDs match the local source bytes used in tests:

- linear: 8ce878e1fb5fe36bec0464fa4449d3151436f458
- nonlinear: 671072ebe75678b280adfbf7e2a9a852f105435d

Only experiments/recovery_trajectories is added/updated; original solvers and other jobs are unchanged.

## Executed checks

```bash
python -m unittest discover -s experiments/recovery_trajectories/tests -v
# 31 test methods passed
python -m compileall -q experiments/recovery_trajectories
bash -n experiments/recovery_trajectories/run_server.sh
```

19 original tests re-run: exact single-field config interventions; cue-free legacy compatibility;
dataset integrity; signed metrics/ties; missing/duplicate refs; failed attempts, resume/corruption
and changed-protocol guards; full parameter/RNG parity with the unobserved original solver for
both families, all three variants and both initialization dtypes; recording intervals, covariance
scaling, early stopping and all-scale readout.

12 additional tests: skeleton/direction metrics and positive scale invariance; AP ties; budgets
without zero-edge invention; exact linear extraction formula; nonlinear group masks/self-input
separation without model mutation; original mse/log_mse parity; Jacobian versus finite differences
and batches; restored RNG/dtype; evaluation fallback explicitly NOT heldout; actual X_test use;
native stage-2 first-proposal parity for both families and all variants (all trainable parameters
match the original next snapshot); full diagnostic CLI, cache/resume/corruption detection.

Fixtures use d=5, n=48, short stages. Their metrics are not research results. Server commands retain
full cfg_used without substituting the test budgets. CUDA numerical behavior is not tested here.

One-step analysis is restricted to native stage starts where the source itself initializes Adam.
It does not replay arbitrary mid-stage optimizer states. Extraction and Jacobian computations
only operate on copies. Without independent data, scores are labeled training diagnostics.
None of low extraction gap, small loss or few cycles proves causal correctness.

## On-server validation still needed

Run preflight on the original .pt/JSON data, then a full-budget case per family. Compare normalized
replay with history accounting for unrecorded initialization, hardware and library differences.
Only newly matched variants form the component comparison. Read METRICS_zh.md for interpretation.
