# Continuous Data Structure Recovery: Independent Validation of Normalization



In this independent test, there is not yet stable positive evidence that normalization improves on raw after tuning: the paired interval for the mean difference contains zero.



Main comparison (normalized − raw) directed AP: -0.00398, 95% paired-seed bootstrap interval [-0.02196, +0.01254].

Relative to the no-extra-closure-term baseline: -0.00941, interval [-0.03034, +0.00833].



The statistics above are first averaged with equal weight across the two graph families and four strength levels for each test seed, then resampled over independent seeds. Hyperparameters were selected only on validation seeds; the intervals do not include tuning uncertainty.



## Experimental design



Fixed at 8 variables, 2000 samples, independent N(0,1) noise, no variable deletion, no input standardization. The two graph families are a signed chain and a 12-edge sparse random DAG. Strengths are [0.8, 0.4, 0.2, 0.1]. Validation seeds [100, 101, 102]; test seeds [200, 201, 202, 203, 204, 205, 206, 207]. The same seed/graph family shares topology, base coefficients, noise, and shuffled column order across different strengths.



All methods retain the DAGMA acyclicity term. The raw and normalized variants of the extra closure term differ only by gamma at matched weights. The data term mu is multiplied by 0.1 at each stage from an initial value of 10, with the closure term weight scaled by 0.1 in step; the initial closure weight candidates are 0.01, 0.1, 1, 10. Main budget is 30000 updates.



## Configuration selected and locked on the validation set



|Graph family|Method|Initial closure weight|Validation AP|Validation selection threshold|
|---|---|---:|---:|---:|
|chain|bounded_wg|0.0|0.6187|0.05|
|chain|closure_raw|10.0|0.6208|0.05|
|chain|smnc|10.0|0.6433|0.1|
|sparse_dag|bounded_wg|0.0|0.8554|0.05|
|sparse_dag|closure_raw|0.1|0.8693|0.05|
|sparse_dag|smnc|1.0|0.8665|0.05|



Weights were selected by validation directed AP for each graph family, averaged across the four strength levels; thresholds were selected by validation F1. The test set was not involved in selection. The no-extra-closure-term baseline is kept separately.



## Independent test: mean directed AP



|Graph family|Strength|No extra closure term|raw|normalized|normalized − raw|95% paired interval (exploratory)|
|---|---:|---:|---:|---:|---|
|chain|0.8|1.0000|1.0000|1.0000|+0.0000|[+0.0000, +0.0000]|
|chain|0.4|0.8897|0.8431|0.8283|-0.0148|[-0.0620, +0.0319]|
|chain|0.2|0.4470|0.4597|0.4226|-0.0371|[-0.0775, +0.0017]|
|chain|0.1|0.4288|0.4287|0.4175|-0.0113|[-0.2060, +0.1685]|
|sparse_dag|0.8|1.0000|1.0000|1.0000|+0.0000|[+0.0000, +0.0000]|
|sparse_dag|0.4|0.8948|0.8948|0.9112|+0.0164|[+0.0046, +0.0318]|
|sparse_dag|0.2|0.8318|0.8409|0.8453|+0.0044|[-0.0009, +0.0101]|
|sparse_dag|0.1|0.5988|0.5800|0.5906|+0.0106|[-0.0256, +0.0482]|



Per-condition intervals have not been corrected for multiple comparisons and are exploratory only. Full per-seed results, skeleton AP, F1, SHD, DAG fraction, and collapse counts are all saved in the CSVs.



## Summary comparison (AP difference)



|Comparison|Mean difference|95% seed-paired interval|
|---|---:|---|
|tuned_norm_minus_raw|-0.00398|[-0.02196, +0.01254]|
|tuned_norm_minus_baseline|-0.00941|[-0.03034, +0.00833]|
|tuned_raw_minus_baseline|-0.00543|[-0.01413, +0.00210]|
|anchor_norm_minus_raw|+0.00053|[-0.00949, +0.00891]|



The anchor comparison fixes both methods' initial closure weight at 0.1, and is used to separate performance at matched coefficients from performance after independent tuning. It is not another independent test.



## Pre-specified check with extended training



|Graph family|Strength|Comparison|Mean difference at 30000 updates|Mean difference at 90000 updates|
|---|---:|---|---:|---:|
|chain|0.4|norm_minus_raw|+0.00000|+0.00000|
|chain|0.4|norm_minus_baseline|+0.00000|+0.00000|
|chain|0.1|norm_minus_raw|-0.43358|-0.44155|
|chain|0.1|norm_minus_baseline|-0.43402|-0.44198|
|sparse_dag|0.4|norm_minus_raw|+0.01374|+0.01374|
|sparse_dag|0.4|norm_minus_baseline|+0.01374|+0.01374|
|sparse_dag|0.1|norm_minus_raw|+0.07424|-0.01273|
|sparse_dag|0.1|norm_minus_baseline|-0.01273|-0.01273|



This check uses only the first two test seeds of each condition; it can reveal sensitivity to the training budget, but it does not prove convergence and does not substitute for the main 8-seed experiment.



## Mathematical mechanism and bounds on the conclusion



The current closure term turns the final score u into softplus(u/c), where c=1 for raw and c=2^ceil(log2(d)) for normalized. The derivative with respect to u is sigmoid(u/c)/c. A very negative closure score can therefore receive a larger gradient, but this changes both penalty sensitivity and the optimization trajectory; it does not add information that is not already in the data.

cycle_gradient_probe.csv and cycle_gradient_probe.png separately examine candidate cycles of different lengths. When the raw gradient for a long cycle is very small, normalization may improve numerical sensitivity; this mechanism by itself is not equivalent to better recovery of the true graph.

Acyclicity alone cannot determine the true orientation among all valid DAGs. Here we use equal-variance independent Gaussian innovation noise to avoid the noise-variance changes introduced by the earlier round's variable deletion; orientation can still be hard to estimate with finite samples.

A positive conclusion should jointly consider: whether it beats raw with independently tunable weights, whether it beats the no-extra-closure-term baseline, whether it is supported by skeleton/F1-type metrics, and whether it holds under a longer training budget. A positive mean in a single condition is not sufficient to support a general advantage.

The results cover only the current implementation, an 8-node linear Gaussian model, two graph types, the given weight grid, and the given training budget. There are only 3 validation seeds and 8 test seeds; this is not a conclusion about all continuous, nonlinear, or large-graph settings.



## Completeness check



Number of fits: 216 validation, 288 test, 24 extended-budget; 0 recorded failures. All required test pairings succeeded; otherwise the analysis would have stopped rather than silently dropping seeds.

Checked: tuning and test seeds are separated; the locked configuration was not changed; matched conditions share input hashes; fixed-weight raw/normalized differ only by gamma; the extended budget changes only the iteration count; the hashes of the original solver and data-evaluation code are unchanged.

Raw data, estimated matrices, full trajectories, failure records, protocols, and code snapshots are all retained. All files are located within CausalClosure; no old files were deleted.



## Weak-signal trend (exploratory)



The slopes below represent the average change in the normalized − raw directed-AP difference each time edge strength is halved; a positive slope means the relative gain increases as the signal weakens. A slope does not imply the difference itself is positive. This analysis is exploratory and has not been corrected for multiple comparisons.



|Scope|Comparison|Change in AP difference per halving|95% seed-paired interval|
|---|---|---:|---|
|all|tuned_norm_minus_raw|-0.00181|[-0.02646, +0.02145]|
|chain|tuned_norm_minus_raw|-0.00560|[-0.06310, +0.04756]|
|sparse_dag|tuned_norm_minus_raw|+0.00199|[-0.00982, +0.01407]|
|all|anchor_norm_minus_raw|+0.00472|[-0.00047, +0.01143]|
|chain|anchor_norm_minus_raw|+0.00582|[+0.00044, +0.01234]|
|sparse_dag|anchor_norm_minus_raw|+0.00362|[-0.00492, +0.01802]|



## Summary of skeleton and actual output graphs



|Method|Mean skeleton AP|Mean directed F1 (validation threshold)|Mean edgewise SHD|DAG fraction|Collapse count|
|---|---:|---:|---:|---:|---:|
|bounded_wg|0.9989|0.7805|4.047|0.922|0/64|
|closure_raw|0.9987|0.7764|4.109|0.938|0/64|
|smnc|0.9951|0.7109|4.094|0.969|8/64|



The above are equally weighted averages over all independent test conditions; SHD is counted as directed-edge edit distance, with reversed edges counted twice. Collapse is defined as the maximum absolute edge weight being below 1e-6. Both DAG fraction and F1 are computed at the threshold selected on the validation set for each method.



## Figures



![Independent test directed AP](test_directed_ap.png)



![Paired AP difference for normalization](paired_normalization_gain.png)



![Validation-set weight sensitivity](validation_weight_sensitivity.png)



![Gradient mechanism for candidate long cycles](cycle_gradient_probe.png)



Error bars in the AP curves are standard deviations across test seeds; the difference plot shows paired bootstrap intervals. The last figure is an independent mechanism probe at 16 nodes in float64; the main fits use the original solver's default closure-computation precision.



## Supplement: weight-search boundary check



For the chain graph, the raw weight range was extended from 10.0 to 1000.0, and normalized from 10.0 to 10.0. The new weights are used only for validation-set comparison.

norm_minus_raw after extended selection: +0.00465, 95% interval [-0.01828, +0.02503].

norm_minus_baseline after extended selection: -0.00941, 95% interval [-0.03034, +0.00833].



84 new fits were added (including four extended-configuration long-training runs), 0 failures; full results are in the sibling directory normalization_continuous_20260928_boundary/boundary_check.md.

This supplement is kept as a secondary analysis; the original main comparison remains fully intact.

## How to interpret these results

This round's conclusion: the current implementation of normalization has a clear numerical-gradient effect, but in this set of continuous-data-recovery experiments it does not show a stable overall recovery gain, nor evidence that "the weaker the signal, the larger the gain." This is different from "normalization is ineffective on all problems."

### 1. Fix the number of variables first, then control the signal alone

This main experiment fixes 8 observed variables and 2000 samples, and only lowers the structural coefficients, avoiding the earlier approach of removing variables, which would simultaneously change graph dimensionality, path length, and the noise model. Both the chain graph and the sparse DAG have three arms: no extra closure term, raw closure, and normalized closure. All three retain the same DAGMA backbone and acyclicity constraint.

"Normalization" here specifically means dividing the closure readout by the scale length; it is not standardizing the input data. For each graph family and each method, a single weight is selected from the validation set and shared across the four signal levels. This design tests the robustness of the same configuration to changing signal; it does not exhaustively tune separately for each signal level.

### 2. The main comparison and the supplementary check consistently lack stable positive evidence

The main comparison normalized − raw directed AP is −0.00398, 95% paired-seed bootstrap interval [−0.02196, +0.01254]. Relative to the no-extra-closure-term baseline it is −0.00941, interval [−0.03034, +0.00833]. The eight-seed intervals are conditioned on the configuration selected on the validation set and do not include tuning uncertainty.

Fixing both raw and normalized weights at 0.1 simultaneously gives an AP difference of +0.00053, interval [−0.00949, +0.00891]. Because the validation grid boundary was hit, an extended check moved the chain-graph raw weight from 10 to 1000; after extension the overall difference is +0.00465, interval [−0.01828, +0.02503], still showing no stable gain. The best validation weight for raw remains at the upper bound of the extended grid, so it cannot be claimed that the global optimum weight has been found.

The sparse DAG shows a local improvement at strength 0.4: both the baseline and raw AP are 0.8948, while normalized is 0.9112. But at strength 0.1, normalized is 0.5906, below the baseline's 0.5988. In the pre-specified two-seed extended-training check, normalized − raw in this weak-signal condition changes from +0.0742 to −0.0127. So the local gain also cannot be treated directly as an advantage independent of training budget.

### 3. AP alone is not enough: extremely small edge weights can still be ranked correctly

At chain-graph strength 0.1, the main normalized configuration collapses in all 8/8 test runs, with the maximum absolute edge weight only about 6.5e−20 to 2.2e−19. Its AP is still 0.4175, because AP only evaluates relative ranking; but F1 at the validation-selected threshold is 0, and the output is an empty graph at all test thresholds from 0.01 to 0.2. The corresponding baseline and raw F1 are both about 0.5213.

Averaged over all conditions, the validation-threshold F1 for baseline/raw/normalized are 0.7805/0.7764/0.7109 respectively. At the shared threshold of 0.05, normalized is also worse, so this phenomenon cannot be attributed solely to different methods using different thresholds. An empty graph itself trivially satisfies acyclicity, so a higher DAG fraction alone does not prove better recovery either.

Skeleton AP is mostly close to 1, while directed AP drops noticeably for the weak chain graph, suggesting that orientation recovery is the main difficulty. This should not be broadly attributed to "the Gaussian model being unidentifiable": this round uses independent equal-variance Gaussian noise, which satisfies the additional identifiability condition; finite samples and optimization error can still affect orientation recovery. [Peters and Bühlmann, 2014](https://arxiv.org/abs/1205.2536)

![Directed F1 at the validation threshold](test_f1.png)

### 4. Mathematically, why the gradient gets stronger without recovery necessarily improving

The code retains paths of different lengths, and the final readout is uniformly divided by $M=2^{\lceil\log_2 d\rceil}$. Let the product of gate values along a single dominant cycle be $\rho=\prod_{e\in C}g_e$; ignoring the soft-max smoothing over multiple paths and double counting, the approximate forms of the two readouts are

$
C_{\mathrm{raw}}\approx\log(1+\rho),\qquad
C_{\mathrm{norm}}\approx\log(1+\rho^{1/M}).
$

For the $\log g_e$ of a given cycle edge, the corresponding derivatives are approximately

$
\frac{\partial C_{\mathrm{raw}}}{\partial\log g_e}=\frac{\rho}{1+\rho},\qquad
\frac{\partial C_{\mathrm{norm}}}{\partial\log g_e}=\frac{1}{M}\frac{\rho^{1/M}}{1+\rho^{1/M}}.
$

When $\rho$ is very small, normalization can substantially increase the gradient. The actual float64 mechanism probe confirms this: for a 16-length cycle with gate value 0.1, the cycle-edge gradient norm increases from about 3.6e−16 to 0.02045. This supports "mitigates overly small gradients for long cycles," but it does not prove that graph recovery necessarily improves. The denominator is the final scale M, not each path's actual length, so short cycles get rescaled too.

On the other hand, for a single regression equation $Y=bX+\epsilon$ with independent zero-mean noise, the total squared-loss gain from changing a zero coefficient to the true coefficient is $b^2\operatorname{Var}(X)/2$. As the signal weakens, this gain shrinks quadratically, while the structural penalty need not shrink in step.

The current parameterization is $A=W\odot G$, with $|W|\leq5$. Reducing G lowers the structural penalty, and W can grow to compensate for the effective edge weight A, but the compensation is bounded above. The saved diagnostics show that normalized pushes the true edges' |W| to about 5 in several conditions, while for the weakest chain graph it pushes both G and A together toward near zero. This is consistent with the explanation of an overly strong penalty, but it is not the only proven cause.

So the mechanism hypothesis worth keeping is "normalization improves the gradient scale for certain candidate cycles"; the current evidence does not support upgrading this to "the weaker the signal in the variables, the better the structure recovery." Normalization does not add discriminative information that is not already present in the data.

### 5. The most informative next experiments

First check the relative scale between the loss terms: within each strength level, select the weight on independent validation data while allowing the selection of 0 (i.e., turning off the extra closure term); keep the test data isolated as before. At the same time, record the gradient norms of the data term and the structural term, as well as the changes in G, W, and the actual edge weight A. This would distinguish "this strength level genuinely does not need the extra term" from "a shared weight causes excessive shrinkage under weak signal."

If the goal is to verify the long-path mechanism, separately scale up the graph size and control the candidate long cycles while matching the initial structural gradient magnitude; do not extrapolate a negative result from one small graph to all graph sizes, and do not cherry-pick only the graph family that shows improvement. Genuine recovery still requires reporting directed AP, F1, SHD, collapse rate, and the extended-training comparison together.

### Completion status and files

612 formal fits were completed in total: 264 validation, 320 independent test, 28 extended-training checks; all runs succeeded. There were also 6 smoke-test fits that only exercised the validation pipeline and are not included in the scientific conclusions above.

The main experiment report, raw fits, input data, paired statistics, and figures are saved in this directory; the weight-extension check is in the sibling directory normalization_continuous_20260928_boundary; the four extended-configuration long-training runs are in the sibling directory normalization_continuous_20260928_boundary_budget. All of this work is located within CausalClosure.
