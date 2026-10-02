# Partial-observation chain pilot

Completed 40/40 fits. Full nodes=16, samples=2000, coefficient=0.8.
One full dataset per seed; nested random subsets and shuffled columns are shared by all methods.
The existing component-ablation solver is imported without modification. Raw and normalized closure differ only in gamma.
Training budget: warm_iter=5000, max_iter=10000, five stages. This is a pilot, not a claim of convergence.
Penalty schedule: mu_init=10.0, mu_factor=0.1; mu_cycle=1.0, mu_cycle_factor=0.1.

|Retained|Method|Directed AP mean (SD)|Skeleton AP mean (SD)|F1 at 0.1|
|---|---|---:|---:|---:|
|16/16|closure_raw|0.9600 (0.0609)|0.9914 (0.0150)|0.9431|
|16/16|smnc|0.9450 (0.0597)|0.9896 (0.0142)|0.9238|
|12/16|closure_raw|0.5114 (0.2125)|0.9853 (0.0137)|0.5553|
|12/16|smnc|0.5089 (0.2129)|0.9853 (0.0137)|0.5553|
|8/16|closure_raw|0.8439 (0.2399)|0.9929 (0.0098)|0.8457|
|8/16|smnc|0.8441 (0.2376)|0.9929 (0.0098)|0.8457|
|4/16|closure_raw|0.7993 (0.3521)|1.0000 (0.0000)|0.7333|
|4/16|smnc|0.7870 (0.3566)|1.0000 (0.0000)|0.7333|

## Paired normalized minus raw closure

|Retained fraction|AP delta mean|SD across paired seeds|Wins / ties / losses|
|---|---:|---:|---|
|1.0|-0.01499|0.02814|0 / 2 / 3|
|0.75|-0.00245|0.00153|0 / 0 / 5|
|0.5|0.00018|0.00450|1 / 3 / 1|
|0.25|-0.01234|0.02254|0 / 3 / 2|

## Interpretation and limitations

For X[j] = a X[j-1] + eps[j], marginalizing intermediate chain nodes yields an edge a**gap between consecutive retained nodes. The omitted innovations aggregate into independent noises with variance sum(a**(2*k), k=0..gap-1). The first retained node also includes all upstream noise. Population covariance equality is tested for every subset.
The target is this marginal chain, not the induced submatrix of the original adjacency, and not its transitive closure. This construction does not extend to a general DAG without accounting for latent confounding.
Fewer retained nodes can produce weaker effective edges, but also change dimension, sparsity, innovation variances, and the number of closure rounds. Compare methods within each paired subset; a cross-fraction difference alone does not identify a normalization mechanism.
A fixed threshold can remove true small coefficients. AP is therefore the primary metric; metrics.csv includes five fixed thresholds, with no oracle threshold selection. AP prevalence also changes with dimension and is recorded.
A Gaussian chain does not identify causal direction from conditional independences alone; directed recovery additionally reflects the score and noise assumptions. Skeleton AP is reported separately. No standardization is applied.
Existing closure recurrence has K=ceil(log2(m)) rounds and uses softplus(u_K / 2**(gamma*K)) on diagonal entries. For negative u_K, normalization makes saturated penalties less tiny but includes a 1/2**K gradient factor. It changes regularization sensitivity, not the information in the observations. A stable advantage must be established empirically across seeds, penalty strengths, and training budgets.
All data, source snapshots, exact configs, estimates, traces, failures, and paired differences are saved in this directory. No existing experiment files were overwritten.
