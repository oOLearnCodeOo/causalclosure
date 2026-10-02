# Partial-observation chain pilot

Completed 80/80 fits. Full nodes=16, samples=2000, coefficient=0.8.
One full dataset per seed; nested random subsets and shuffled columns are shared by all methods.
The existing component-ablation solver is imported without modification. Raw and normalized closure differ only in gamma.
Training budget: warm_iter=5000, max_iter=10000, five stages. This is a pilot, not a claim of convergence.
Penalty schedule: mu_init=10.0, mu_factor=0.1; mu_cycle=1.0, mu_cycle_factor=1.0.

|Retained|Method|Directed AP mean (SD)|Skeleton AP mean (SD)|F1 at 0.1|
|---|---|---:|---:|---:|
|16/16|dagma|0.9195 (0.1136)|0.9929 (0.0077)|0.8907|
|16/16|bounded_wg|0.9210 (0.1119)|0.9929 (0.0077)|0.8907|
|16/16|closure_raw|0.8875 (0.1080)|0.9859 (0.0132)|0.8532|
|16/16|smnc|0.3532 (0.1172)|0.4759 (0.1307)|0.0000|
|12/16|dagma|0.5152 (0.2112)|0.9853 (0.0137)|0.5593|
|12/16|bounded_wg|0.5114 (0.2126)|0.9853 (0.0137)|0.5553|
|12/16|closure_raw|0.5048 (0.2111)|0.9853 (0.0137)|0.5553|
|12/16|smnc|0.2071 (0.0959)|0.4108 (0.1335)|0.0000|
|8/16|dagma|0.8432 (0.2407)|0.9929 (0.0098)|0.8457|
|8/16|bounded_wg|0.8439 (0.2399)|0.9929 (0.0098)|0.8457|
|8/16|closure_raw|0.8414 (0.2418)|0.9929 (0.0098)|0.8457|
|8/16|smnc|0.3696 (0.1797)|0.6481 (0.0453)|0.0889|
|4/16|dagma|0.7993 (0.3521)|1.0000 (0.0000)|0.7333|
|4/16|bounded_wg|0.7993 (0.3521)|1.0000 (0.0000)|0.7333|
|4/16|closure_raw|0.7855 (0.3568)|1.0000 (0.0000)|0.7333|
|4/16|smnc|0.6095 (0.2314)|0.8267 (0.2573)|0.4800|

## Paired normalized minus raw closure

|Retained fraction|AP delta mean|SD across paired seeds|Wins / ties / losses|
|---|---:|---:|---|
|1.0|-0.53431|0.05393|0 / 0 / 5|
|0.75|-0.29766|0.15217|0 / 0 / 5|
|0.5|-0.47183|0.16350|0 / 0 / 5|
|0.25|-0.17600|0.34651|2 / 0 / 3|

## Interpretation and limitations

For X[j] = a X[j-1] + eps[j], marginalizing intermediate chain nodes yields an edge a**gap between consecutive retained nodes. The omitted innovations aggregate into independent noises with variance sum(a**(2*k), k=0..gap-1). The first retained node also includes all upstream noise. Population covariance equality is tested for every subset.
The target is this marginal chain, not the induced submatrix of the original adjacency, and not its transitive closure. This construction does not extend to a general DAG without accounting for latent confounding.
Fewer retained nodes can produce weaker effective edges, but also change dimension, sparsity, innovation variances, and the number of closure rounds. Compare methods within each paired subset; a cross-fraction difference alone does not identify a normalization mechanism.
A fixed threshold can remove true small coefficients. AP is therefore the primary metric; metrics.csv includes five fixed thresholds, with no oracle threshold selection. AP prevalence also changes with dimension and is recorded.
A Gaussian chain does not identify causal direction from conditional independences alone; directed recovery additionally reflects the score and noise assumptions. Skeleton AP is reported separately. No standardization is applied.
Existing closure recurrence has K=ceil(log2(m)) rounds and uses softplus(u_K / 2**(gamma*K)) on diagonal entries. For negative u_K, normalization makes saturated penalties less tiny but includes a 1/2**K gradient factor. It changes regularization sensitivity, not the information in the observations. A stable advantage must be established empirically across seeds, penalty strengths, and training budgets.
All data, source snapshots, exact configs, estimates, traces, failures, and paired differences are saved in this directory. No existing experiment files were overwritten.
