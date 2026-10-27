# d=32 Actual Pilot Run Results (2026-09-26)

Actually completed **76 optimizations/fits, 38 pairs, across 34 distinct data matrices**. 0 failures, 0 missing. The numerical-backend comparison reuses existing data, so the 76 runs should not be treated as 76 independent repetitions. Short runs from the unit tests are not counted here.
All 76 results had their final adjacency reconstructed from the saved model parameters at analysis time, with the data/initial-state/final-file/trajectory hashes, true values, and SHD/F1/AP all checked.
14 CPU unit/integration tests passed. Environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5; CUDA not tested.

## Experiment scope

- Controlled main group: single/overlap, L=4/8/16, two seeds, two families, 48 runs; disjoint single-seed adds 12 more.
- Controlled numerical comparison: single, L=8/16, single seed, two families, 8 runs, using the reference logsumexp.
- Plain ER2: s0=64, two seeds, two families, 8 fits.
- All groups use d=32, n=2000. Controlled is a single stage of 1200 steps, mu=0.1, mu_cycle=0.1, s=1; ER is 5 stages, 2000 steps per stage.
- lr=3e-4, main recovery threshold 0.3, cycle diagnostic threshold 0.01, both head and training in float64. All comparisons are paired within the same data and initial value.
- The controlled initialization is the true parameters plus a back-edge q=0.4; the true linear weight magnitude and the nonlinear first-layer group norm are both 0.7.
- The nonlinear mechanism is a matched sigmoid teacher, not the earlier MLP100 data. Source still uses the numerical implementation in the production files.

## Final SHD: no stable advantage

|Group|Family|Pairs|Mean Backbone SHD|Mean SMNC SHD|Win/Tie/Loss (SMNC)|
|---|---|---:|---:|---:|---|
|Controlled source|linear|15|0.0667|0.0667|0/15/0|
|Controlled source|nonlinear|15|7.4667|7.4667|0/15/0|
|Controlled reference|linear|2|0.0000|0.0000|0/2/0|
|Controlled reference|nonlinear|2|6.0000|6.0000|0/2/0|
|Plain ER2 source|linear|2|50.0000|50.0000|0/2/0|
|Plain ER2 source|nonlinear|2|105.0000|108.5000|0/0/2|

Because the controlled group has a privileged initialization, low SHD cannot be taken as evidence of normal recovery ability; identical scores also do not mean the predicted matrix/training trajectory are bit-identical.
The plain ER recovery quality is still not high, and completing within a fixed budget does not mean convergence; one should not cherry-pick a single favorable metric or extrapolate it to the user's full configuration.

## Three mechanism observations worth keeping

**1. "Initial long cycle" does not mean training keeps only a long cycle throughout.** In all 15 source-controlled nonlinear cases, the sampled trajectory for both methods showed at least one instance of the designated q entering a cycle shorter than the initial L; this was not observed in any of the 15 linear cases. This is an observation on the effective adjacency at the 0.01 threshold, not the exact support of every soft gate.

**2. There is an extra gradient on long cycles, but it does not directly imply a better SHD.** Below are the directional derivatives in the Z_q direction at the initial point for single, seed=1, linear case; each term already includes this round's coefficient, and a positive number means the gradient tends to decrease Z_q. Adam's adaptive scaling has not yet been applied.

|L|fit incl. L1|DAGMA barrier|SMNC cycle|
|---:|---:|---:|---:|
|4|0.002879619|0.02302197|0.000114329|
|8|0.004775562|0.001303603|0.0002249199|
|16|0.004808908|4.327569e-06|0.0004321494|

At L=16, the cycle term's gradient in this direction is about 100x the barrier's, but fit's corresponding gradient is still about 11x the cycle term's.
For the same L=16 nonlinear case, the radial fit gradient is about 0.062114 and the cycle gradient is about 0.00038472; the units of the two are not comparable side by side with the linear Z gradient.
This supports the observation that "the local cycle signal has not fully vanished," but it does not support the conclusion that "SMNC has already improved recovery accuracy on this batch of data."

**3. Removing edges at the output threshold does not mean the cycle is exactly broken.** Some q values drop below 0.3 but remain above 0.01, so the SHD may already be zero while the low-threshold candidate graph can still contain a cycle. The first time it drops below 10% of its initial value is only observed at checkpoints; not reaching this is recorded as null.

## Reviewable files and boundaries

`pilot_pairs.csv` contains all 38 pairs, with no degenerate results filtered out. This GitHub commit includes the code, the report, and the per-case CSVs, but not the NPZ binary files produced by the runs.
Re-running saves the data, the actual initial value, the final parameters, and the trace; `audit_results.py` can independently recompute from these saved files.
initial_state is the initial value passed to the original solver; the original solver may reset its fixed diagonal parameters, with the off-diagonal pairing unchanged.
Even when the initial_gradients cycle field is located under the backbone directory, it is a same-point diagnostic assuming SMNC is enabled, not the term actually used by the backbone.
The number of background nodes and edges varies with L/motif; only the intervention between arms within the same case is strictly matched. No seed or hyperparameter was reselected based on the results.

Production source code baseline checked against: `468920e49fb99031814fda2b6a410801012f361d`.
linear source Git blob: `8ce878e1fb5fe36bec0464fa4449d3151436f458`;
nonlinear source Git blob: `671072ebe75678b280adfbf7e2a9a852f105435d`.
This commit only adds experiments, tests, and the report, and does not modify either solver.
