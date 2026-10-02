# Partial-observation chain pilot

Completed 8/8 fits. Full nodes=16, samples=2000, coefficient=0.8.
One full dataset per seed; nested random subsets and shuffled columns are shared by all methods.
The existing component-ablation solver is imported without modification. Raw and normalized closure differ only in gamma.
Training budget: warm_iter=100, max_iter=100, five stages. This is a pilot, not a claim of convergence.
Penalty schedule: mu_init=10.0, mu_factor=0.1; mu_cycle=1.0, mu_cycle_factor=1.0.

|Retained|Method|Directed AP mean (SD)|Skeleton AP mean (SD)|F1 at 0.1|
|---|---|---:|---:|---:|
|16/16|dagma|0.3321 (0.0000)|0.4794 (0.0000)|0.2800|
|16/16|bounded_wg|0.3174 (0.0000)|0.3984 (0.0000)|0.1111|
|16/16|closure_raw|0.3070 (0.0000)|0.3898 (0.0000)|0.1111|
|16/16|smnc|0.3269 (0.0000)|0.4186 (0.0000)|0.0000|
|4/16|dagma|1.0000 (0.0000)|1.0000 (0.0000)|1.0000|
|4/16|bounded_wg|0.9167 (0.0000)|0.9167 (0.0000)|0.5000|
|4/16|closure_raw|1.0000 (0.0000)|1.0000 (0.0000)|0.5000|
|4/16|smnc|0.6667 (0.0000)|0.8056 (0.0000)|0.0000|

## Paired normalized minus raw closure

|Retained fraction|AP delta mean|SD across paired seeds|Wins / ties / losses|
|---|---:|---:|---|
|1.0|0.01981|0.00000|1 / 0 / 0|
|0.25|-0.33333|0.00000|0 / 0 / 1|

## Interpretation and limitations

For X[j] = a X[j-1] + eps[j], marginalizing intermediate chain nodes yields an edge a**gap between consecutive retained nodes. The omitted innovations aggregate into independent noises with variance sum(a**(2*k), k=0..gap-1). The first retained node also includes all upstream noise. Population covariance equality is tested for every subset.
The target is this marginal chain, not the induced submatrix of the original adjacency, and not its transitive closure. This construction does not extend to a general DAG without accounting for latent confounding.
Fewer retained nodes can produce weaker effective edges, but also change dimension, sparsity, innovation variances, and the number of closure rounds. Compare methods within each paired subset; a cross-fraction difference alone does not identify a normalization mechanism.
A fixed threshold can remove true small coefficients. AP is therefore the primary metric; metrics.csv includes five fixed thresholds, with no oracle threshold selection. AP prevalence also changes with dimension and is recorded.
A Gaussian chain does not identify causal direction from conditional independences alone; directed recovery additionally reflects the score and noise assumptions. Skeleton AP is reported separately. No standardization is applied.
Existing closure recurrence has K=ceil(log2(m)) rounds and uses softplus(u_K / 2**(gamma*K)) on diagonal entries. For negative u_K, normalization makes saturated penalties less tiny but includes a 1/2**K gradient factor. It changes regularization sensitivity, not the information in the observations. A stable advantage must be established empirically across seeds, penalty strengths, and training budgets.
All data, source snapshots, exact configs, estimates, traces, failures, and paired differences are saved in this directory. No existing experiment files were overwritten.
