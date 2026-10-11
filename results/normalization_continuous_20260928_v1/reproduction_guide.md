# Reproducing the Continuous-Data Normalization Experiments

Working directory: /scratch/sfeng51/SMNC_proj/CausalClosure; Python environment: uncertainty. The existing core solver is unchanged; new scripts are in experiments/normalization_continuous/.

Re-analysis of existing results (run in order):


default result root: results/normalization_continuous_20260928_v1

~~~bash
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/analyze_study.py --output results/normalization_continuous_20260928_v1
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/analyze_boundary.py
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/finish_report.py
~~~

When refitting the main experiment, a new result directory must be used. The following entry points generate data according to the design fixed in PROTOCOL.md, lock in the validation selection, and run the independent test and the extended-training check; they do not reuse an existing results directory:

~~~bash
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/run_study.py --self-test
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/run_study.py --output results/normalization_continuous_replication --workers 24
~~~

The boundary extension (check_boundary.py) and the four additional extended-training runs (run_boundary_budget.py) are bound to this main result path and refuse to overwrite an existing result directory; they record this round's validation-driven supplementary process and are not entry points meant to be rewritten arbitrarily into an existing output. Use new paths for any new experimental design, and keep validation/test isolation.

Main analysis: test_summary.csv, overall_paired_summary.csv, test_all_thresholds.csv, weak_signal_trend.csv, budget_comparison.csv, verification.json.
Boundary analysis: extended_test_summary.csv, extended_overall_summary.csv, extended_budget_comparison.csv, boundary_check.md, under the sibling directory normalization_continuous_20260928_boundary.
Final interpretation: analysis_report.md, research_interpretation.md; final fit count and report hash: report_finalization.json.

The main experiment's source code snapshot and hash, configuration, seeds, input hashes, per-fit A/W/G values, iteration logs, and run status are all saved. AP is also affected by the relative ranking of near-zero edge weights, so it must be interpreted together with threshold F1 and the collapse check.
