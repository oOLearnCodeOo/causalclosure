# Controlled normalization study (registered before fitting)

Scope: all code and outputs remain within /scratch/sfeng51/SMNC_proj/CausalClosure. Existing solvers, prior experiments and results are preserved. No files are deleted.

## Scientific question
Does normalization of the existing final-scale closure penalty improve continuous linear-Gaussian graph recovery beyond an unnormalized penalty whose scalar weight is tuned independently, or beyond the same backbone without an extra closure penalty?

## Fixed design
- Eight observed variables, 2000 observations; independent Gaussian innovations of variance one; no marginalization and no column standardization.
- Two families: signed chain with seven edges, and random topologically ordered sparse DAG with exactly twelve edges (magnitudes uniform in [0.8,1.2] before strength scaling).
- Edge strength multipliers 0.8, 0.4, 0.2, 0.1. Within seed/family, topology, signs, base magnitudes, innovations and shuffled column order are identical across strengths. The learner never receives the true order.
- Validation seeds 100,101,102; independent test seeds 200..207. Test data are generated only after selection is locked.
- Same bounded-weight gated Torch DAGMA backbone throughout. Baseline bounded_wg has no additional closure term. Raw closure has gamma=0; normalized closure has gamma=1. Raw/normalized configurations differ only in gamma when their scalar weights agree. All arms start with zero effective adjacency.
- Five stages, mu_init=10 and mu_factor=0.1. Positive initial closure weights mc in [0.01,0.1,1,10], each with mu_cycle_factor=0.1. The mc/mu coefficient ratio therefore remains constant over stages. lambda1=0.01 and all other solver parameters inherit AblationConfig defaults.
- Primary scheduled budget: 5000 iterations in each of four warm stages and 10000 in the last stage (30000 total). Domain retries are logged and actual updates are reported.

## Selection and comparisons
For each family and each closure variant, select its positive weight by mean validation directed AP pooled equally across the four strengths and three validation seeds. A candidate is eligible only if every required validation fit succeeds. Exact ties choose the smaller weight. The baseline is kept separately, so an ineffective extra term remains visible.

For each selected method and family, choose a threshold from [0.01,0.03,0.05,0.1,0.2] by pooled validation directed F1. Threshold ties choose the smaller threshold. Freeze both weight and threshold in selection.json before starting any test fit.

Test selected raw, selected normalized, baseline, and raw/normalized at the common initial closure weight mc=0.1. Identical tasks are evaluated once and reused across comparisons. Never select a weight or threshold using test outcomes.

Primary endpoint: macro-average paired held-out directed AP(normalized minus raw), equally weighting families and strength levels, with 95% bootstrap intervals resampling the eight test seed IDs as clusters. This preserves coupling across strengths. Also report per-condition paired differences, normalized-minus-baseline, skeleton AP, validation-threshold F1/edgewise SHD/DAG rate, fixed-threshold sensitivity, collapsed fits, and training effort. Cellwise intervals are exploratory and are not corrected for multiple comparisons. Intervals condition on the validation-selected configuration and do not include hyperparameter-selection uncertainty.

A positive overall point estimate alone is insufficient for a stable positive claim. Look for an interval excluding zero, a practically visible magnitude (one AP percentage point is a descriptive reference), agreement with secondary recovery metrics, and no reversal in the budget checks. Report all strengths and both families, including negative results.

## Predeclared additional checks
- Repeat the selected three methods at strengths 0.4 and 0.1, both families, test seeds 200 and 201, with the existing solver default budget of 90000 updates (warm_iter=20000, max_iter=10000). This is a limited budget sensitivity check, not proof of convergence.
- Separate mathematical probe: 16-node matrices containing cycles of length 2,4,8,16, cycle gates 0.01,0.1,0.5, and noncycle logits -80. Compare raw/normalized loss and gradients on the cycle edges in float64. This probes numerical sensitivity and is not evidence of recovery improvement by itself.
- Validate SEM reconstruction, DAG targets, exact coupling across signal strengths, disjoint seeds, gamma-only ablation, source hashes and shared data hashes. Record failures without silently averaging them away.

## Outputs and reproducibility
run_study.py --self-test runs integrity checks. --smoke uses one condition and tiny budgets to verify the entire validation/test pipeline without a scientific conclusion. Normal runs create a new output directory; existing directories are refused. Artifacts include manifest and source snapshots, locked selection and its hash, all input data, estimates, optimization traces, statuses and results by phase. The final analysis adds CSV summaries, figures and a Chinese report.

This is a bounded study of the current implementation on linear Gaussian synthetic data. It does not establish conclusions about nonlinear models, latent confounding, larger graphs, or all hyperparameter values. All methods retain the DAGMA acyclicity term, so the ablation concerns the additional closure term and its normalization.
