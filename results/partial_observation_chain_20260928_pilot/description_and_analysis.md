# Randomly Retaining a Subset of Variables: Server Experiment Results

This round found no stable evidence that "the fewer variables retained, the greater normalization's advantage." Under the default schedule, normalized is clearly worse; after synchronized decay, the gap narrows substantially, but there is no gain that keeps increasing as the retention ratio decreases. This conclusion is limited to this chain model, these parameters, and this training budget.

Both sets of experiments are complete: 80 fits under the default schedule; 40 fits under the synchronized-decay control. Each set has 5 random seeds; there were also 8 short smoke runs that only checked the pipeline.
The original chain has 16 variables, 2000 samples per dataset, and an original edge coefficient of 0.8; we retain 16, 12, 8, or 4 variables. The same seed uses nested random column subsets of the same full dataset, and all methods share the data and shuffled column order.
Higher AP is better below. The only methodological difference between raw and normalized is gamma=0 / 1; between the two schedules, only mu_cycle_factor changes.

|Variables retained|Default raw AP|Default normalized AP|Synchronized-decay raw AP|Synchronized-decay normalized AP|
|---|---:|---:|---:|---:|
|16/16|0.8875 ± 0.1080|0.3532 ± 0.1172|0.9600 ± 0.0609|0.9450 ± 0.0597|
|12/16|0.5048 ± 0.2111|0.2071 ± 0.0959|0.5114 ± 0.2125|0.5089 ± 0.2129|
|8/16|0.8414 ± 0.2418|0.3696 ± 0.1797|0.8439 ± 0.2399|0.8441 ± 0.2376|
|4/16|0.7855 ± 0.3568|0.6095 ± 0.2314|0.7993 ± 0.3521|0.7870 ± 0.3566|

± is the standard deviation across seeds, not a confidence interval. Per-seed paired differences within each schedule are in paired_normalization.csv. The full four-method comparison, skeleton AP, and F1/SHD at different thresholds are in REPORT.md and metrics.csv.

## After removing variables, what is the true graph?

For the current independent-noise linear chain, let the retained indices be s1 < s2 < ..., and let g be the gap between two adjacent retained variables; then the edge coefficient is 0.8^g. The unretained intermediate nodes are marginalized out, and the result is still a chain over the retained nodes; so if we retain 1, 3, 5, 7, the target is indeed 1→3→5→7. The edge weight is 0.8², not the original 0.8.
The corresponding innovation noise is a weighted sum of the noise from the skipped steps, with variance sum(k=0..g-1) 0.8^(2k). The first retained node also includes all the noise before it. Different intervals use disjoint original independent noise terms, so these innovation noise terms remain independent.
Each subset was verified: the population covariance computed from the marginal graph and aggregated noise matches the corresponding submatrix of the full data's population covariance exactly (numerical tolerance 1e-11). A general DAG may produce hidden common causes, so this chain-graph conclusion cannot be directly applied there.

## The mathematical relationship between "weakening information" and normalization

In this data model, spanning more nodes generally reduces the correlation between retained variables. data_diagnostics.csv saves the population correlation and the pairwise mutual information I=-0.5 log(1-rho²) (in nats) for each subset, so one can directly verify whether the information actually weakens.
The current code's normalization acts on the closure score, not on standardizing the input data. The closure has K=ceil(log2(m)) rounds; with gamma=1, the final score u is divided by c=2^K; with gamma=0, c=1. The penalty for each diagonal term is softplus(u/c), whose derivative with respect to u is sigmoid(u/c)/c.
When u is very negative, the unnormalized gradient is approximately exp(u), while the normalized gradient is approximately exp(u/c)/c, which may mitigate an overly small gradient; but when u is close to 0, normalization instead shrinks the gradient by roughly a factor of c. So "weaker information" does not directly imply "normalization is better."
Here c is the maximum propagation scale, not the actual length of each individual path; the closure also includes shorter paths and a smooth maximum. normalization_gradient_diagnostic.csv directly computes the actual gradients of the two penalties using the same set of uniform gate values, to help explain the numerical mechanism. The magnitude of the gate values should not be directly equated with data correlation.
Normalization does not add information to the observed data itself. It changes the sensitivity of the structural penalty and the optimization trajectory; whether it ultimately helps recovery depends on the original signal, sample size, noise model, structural-term weight, and whether training is sufficient.

## Why add a supplementary weight-schedule control?

In the existing default setting, the data-term coefficient mu is 10, 1, 0.1, 0.01, 0.001, while the structural-term coefficient mc is always 1. The ratio of the two coefficients ranges from 0.1 to 1000. The synchronized-decay control sets mc to 1, 0.1, 0.01, 0.001, 0.0001, keeping the coefficient ratio at 0.1; this does not guarantee that the two actual gradient norms are equal.
Raw and normalized are still compared at matched weights. The supplementary control is used to determine whether the observed phenomenon is sensitive to the training schedule, not to cherry-pick the single best seed or threshold.

## Bounds on the conclusion

This is a small experiment with 30000 planned updates, fewer than the existing implementation's default of 90000 updates; this does not claim that optimization has converged or that any method is generally better. Retries, the actual number of updates, and the full training log are all saved.
The retention ratio simultaneously changes dimensionality, edge count, effective edge weight, noise variance, and the number of closure rounds, so it tests "overall performance in the partial-variable setting"; to test the weak-information mechanism in isolation, one should instead fix the number of retained variables and vary only the gap or the noise.
The conditional-independence relations of a Gaussian observational chain alone cannot uniquely determine all orientations. The orientation results also depend on the fitting objective and the noise assumptions; hence skeleton AP is also reported. The baseline positive-class proportion for AP also changes with dimension, so the method differences within the same subset should be compared first.
A fixed threshold may delete genuinely weak true edges, so the primary comparison uses threshold-free AP, with results at five thresholds also kept. The true graph was not used to pick the best threshold, nor was the true ordering given to the solver.

## Files and verification

Code was only added under CausalClosure/experiments/partial_observation; results are written only into CausalClosure/results. No files were deleted in this round, and the existing solver was not modified. The input data and true graph for each of the two experiment sets have been checked element-wise for consistency; the SHA-256 of the source files before and after the run has also been checked.
Main experiment directory: /scratch/sfeng51/SMNC_proj/CausalClosure/results/partial_observation_chain_20260928_pilot
Synchronized-decay directory: /scratch/sfeng51/SMNC_proj/CausalClosure/results/partial_observation_chain_20260928_matched_decay
Reproduction parameters, source code snapshot, input data, estimated matrices, failure status, and figures are all saved.

## Did the retention ratio actually weaken the inter-variable information?

|Variables retained|Mean absolute correlation of adjacent variables|Mean mutual information of adjacent variables (nats)|
|---|---:|---:|
|16/16|0.7747|0.4668|
|12/16|0.7261|0.4047|
|8/16|0.6262|0.3036|
|4/16|0.4890|0.1884|

The above is first averaged over adjacent true edges within each subset, then averaged over the 5 seeds, using the generative model's population covariance. It measures the signal change produced by this particular sampling, rather than lumping together the correlations of all node pairs.

## Additional training-budget check (single seed, 4 variables retained)

|Schedule|Method|AP at 30000 updates|AP at 90000 updates|
|---|---|---:|---:|
|default|closure_raw|1.0000|1.0000|
|default|smnc|0.3036|0.5317|
|matched|closure_raw|1.0000|1.0000|
|matched|smnc|1.0000|1.0000|

These 4 additional fits change only the training budget; the input data has been checked element-wise for consistency. They are a single-case robustness check and cannot substitute for a convergence conclusion across multiple seeds.
