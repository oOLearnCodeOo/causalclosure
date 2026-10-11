# Continuous Data Recovery: Interpretation of Results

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
