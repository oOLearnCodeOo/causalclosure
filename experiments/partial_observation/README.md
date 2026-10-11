# Variable-subset chain experiment

Run from /scratch/sfeng51/SMNC_proj/CausalClosure using the existing uncertainty environment.

    PYTHONDONTWRITEBYTECODE=1 python experiments/partial_observation/run_variable_subsets.py --self-test
    PYTHONDONTWRITEBYTECODE=1 python experiments/partial_observation/run_variable_subsets.py --output results/partial_observation_chain_NEW_RUN

Defaults: 16 full variables; 2000 samples; a=0.8; retain 16, 12, 8, 4 variables; seeds 0..4; four methods; eight single-thread CPU workers. Uses an already allocated compute node. It does not submit cluster jobs.

Methods reuse experiments/component_ablation/smnc_linear_ablation.py without modifying it:
- dagma: matched Torch DAGMA backbone, no gates or closure.
- bounded_wg: bounded weights and gates, no closure penalty.
- closure_raw: same bounded weights and gates, gamma=0.
- smnc: same bounded weights and gates, gamma=1.

The raw/normalized comparison changes only gamma. No oracle order, edge count, or ground-truth tuning is supplied to the solver. Same data and zero initial adjacency are used for each method. Fits are centered by the existing solver; columns are not standardized.

Five stages use 5000 updates in each of the first four stages and 10000 in the last stage (30000 scheduled updates; domain retries are recorded). Other defaults are inherited from AblationConfig, including mu_init=10, mu_factor=0.1, mu_cycle=1 and mu_cycle_factor=1. These are a pilot budget; the existing module defaults to 90000 updates. Override --warm-iter 20000 --max-iter 10000 for that budget. --mu-cycle and --cycle-decay allow explicit sensitivity studies, recorded in each manifest.

Each seed generates one full chain and one nested selection priority. Input column order is independently shuffled. The marginal target connects consecutive retained nodes, with weight a**gap, rather than taking an adjacency submatrix. Aggregated innovation variances are saved and the marginal covariance is checked against the corresponding full covariance submatrix. General DAGs need a separate treatment of latent confounding and are not supported here.

REPORT.md, comparison.png, summary.csv, metrics.csv, paired_normalization.csv, manifest.json and STATUS.json are saved under the supplied NEW output folder. The folder must be within CausalClosure/results and must not already exist. Per-seed full data, subsets and targets are retained, as are fit matrices, exact configurations, source snapshots, attempts and optimization traces. Failed fits are recorded explicitly and are excluded from successful-fit averages, whose counts are shown. The script does not delete any files.

Directed AP and skeleton AP are primary; F1 and edgewise SHD are reported at thresholds 0.01, 0.03, 0.05, 0.1 and 0.2. Edgewise SHD counts a reversal as two edits. Error bars show across-seed standard deviations, not confidence intervals. Paired normalized-minus-raw AP differences are provided. Compare methods within the same fraction: dimensions, sparsity, baseline AP prevalence, effective weights, noise variances, and closure depth all change across fractions. Gaussian observational chains also leave direction ambiguous without additional score/noise assumptions.

Validation covers the marginal covariance identity for positive and negative coefficients, exact shared sample columns, nested subsets, tied AP rankings, reversed-edge metrics and acyclicity checks. A separate 500-step smoke run checks all methods and artifact creation; it is not a scientific result.

The completed 2026-09-28 runs use result suffixes pilot, matched_decay, budget_default and budget_matched under results/partial_observation_chain_20260928_*. Rebuild their verified report and unclipped SD plots with:

    PYTHONDONTWRITEBYTECODE=1 python experiments/partial_observation/analyze_variable_subsets.py

The analyzer is deliberately bound to these saved runs; it validates source hashes, raw/normalized config equality, shared input data and all completion states. It saves description_and_analysis.md, data_diagnostics.csv, normalization_gradient_diagnostic.csv, budget_comparison.csv, verification.json and schedule_comparison.png in the pilot result folder.
