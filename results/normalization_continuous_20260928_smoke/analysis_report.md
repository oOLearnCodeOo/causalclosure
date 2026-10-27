# Continuous Data Structure Recovery: Independent Validation of Normalization



This is a pipeline smoke test and must not be used for scientific conclusions.



Main comparison (normalized − raw) directed AP: +0.00000, 95% paired-seed bootstrap interval [+0.00000, +0.00000].

Relative to the no-extra-closure-term baseline: +0.01429, interval [+0.01429, +0.01429].



The statistics above are first averaged with equal weight across the two graph families and four strength levels for each test seed, then resampled over independent seeds. Hyperparameters were selected only on validation seeds; the intervals do not include tuning uncertainty.



## Experimental design



Fixed at 8 variables, 100 samples, independent N(0,1) noise, no variable deletion, no input standardization. The two graph families are a signed chain and a 12-edge sparse random DAG. Strength is [0.4]. Validation seed [900]; test seed [901]. The same seed/graph family shares topology, base coefficients, noise, and shuffled column order across different strengths.



All methods retain the DAGMA acyclicity term. The raw and normalized variants of the extra closure term differ only by gamma at matched weights. The data term mu is multiplied by 0.1 at each stage from an initial value of 10, with the closure term weight scaled by 0.1 in step; the initial closure weight candidates are 0.01, 0.1, 1, 10. Main budget is 30000 updates.



## Configuration selected and locked on the validation set



|Graph family|Method|Initial closure weight|Validation AP|Validation selection threshold|
|---|---|---:|---:|---:|
|chain|bounded_wg|0.0|0.2596|0.05|
|chain|closure_raw|0.1|0.2497|0.05|
|chain|smnc|0.1|0.2603|0.05|



Weights were selected by validation directed AP for each graph family, averaged across the four strength levels; thresholds were selected by validation F1. The test set was not involved in selection. The no-extra-closure-term baseline is kept separately.



## Independent test: mean directed AP



|Graph family|Strength|No extra closure term|raw|normalized|normalized − raw|95% paired interval (exploratory)|
|---|---:|---:|---:|---:|---|
|chain|0.4|0.5228|0.5370|0.5370|+0.0000|[+0.0000, +0.0000]|



Per-condition intervals have not been corrected for multiple comparisons and are exploratory only. Full per-seed results, skeleton AP, F1, SHD, DAG fraction, and collapse counts are all saved in the CSVs.



## Summary comparison (AP difference)



|Comparison|Mean difference|95% seed-paired interval|
|---|---:|---|
|tuned_norm_minus_raw|+0.00000|[+0.00000, +0.00000]|
|tuned_norm_minus_baseline|+0.01429|[+0.01429, +0.01429]|
|tuned_raw_minus_baseline|+0.01429|[+0.01429, +0.01429]|
|anchor_norm_minus_raw|+0.00000|[+0.00000, +0.00000]|



The anchor comparison fixes both methods' initial closure weight at 0.1, and is used to separate performance at matched coefficients from performance after independent tuning. It is not another independent test.



## Pre-specified check with extended training



|Graph family|Strength|Comparison|Mean difference at 30000 updates|Mean difference at 90000 updates|
|---|---:|---|---:|---:|



This check uses only the first two test seeds of each condition; it can reveal sensitivity to the training budget, but it does not prove convergence and does not substitute for the main 8-seed experiment.



## Mathematical mechanism and bounds on the conclusion



The current closure term turns the final score u into softplus(u/c), where c=1 for raw and c=2^ceil(log2(d)) for normalized. The derivative with respect to u is sigmoid(u/c)/c. A very negative closure score can therefore receive a larger gradient, but this changes both penalty sensitivity and the optimization trajectory; it does not add information that is not already in the data.

cycle_gradient_probe.csv and cycle_gradient_probe.png separately examine candidate cycles of different lengths. When the raw gradient for a long cycle is very small, normalization may improve numerical sensitivity; this mechanism by itself is not equivalent to better recovery of the true graph.

Acyclicity alone cannot determine the true orientation among all valid DAGs. Here we use equal-variance independent Gaussian innovation noise to avoid the noise-variance changes introduced by the earlier round's variable deletion; orientation can still be hard to estimate with finite samples.

A positive conclusion should jointly consider: whether it beats raw with independently tunable weights, whether it beats the no-extra-closure-term baseline, whether it is supported by skeleton/F1-type metrics, and whether it holds under a longer training budget. A positive mean in a single condition is not sufficient to support a general advantage.

The results cover only the current implementation, an 8-node linear Gaussian model, two graph types, the given weight grid, and the given training budget. There are only 3 validation seeds and 8 test seeds; this is not a conclusion about all continuous, nonlinear, or large-graph settings.



## Completeness check



Number of fits: 3 validation, 3 test, 0 extended-budget; 0 recorded failures. All required test pairings succeeded; otherwise the analysis would have stopped rather than silently dropping seeds.

Checked: tuning and test seeds are separated; the locked configuration was not changed; matched conditions share input hashes; fixed-weight raw/normalized differ only by gamma; the extended budget changes only the iteration count; the hashes of the original solver and data-evaluation code are unchanged.

Raw data, estimated matrices, full trajectories, failure records, protocols, and code snapshots are all retained. All files are located within CausalClosure; no old files were deleted.
