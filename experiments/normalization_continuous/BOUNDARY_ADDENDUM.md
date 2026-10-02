# Validation boundary addendum

Trigger observed before reviewing any primary test scores: on the three validation seeds, both chain variants selected the original maximum initial closure weight 10. The sparse-DAG selections were interior (raw 0.1 and normalized 1) and are not expanded.

Add initial weights 100 and 1000 for both chain variants, on the same validation seeds 100,101,102 and strengths 0.8,0.4,0.2,0.1, with the same 30000-update budget and all other settings. This is 48 additional fits using existing shared input files. Select using the original validation rule across the full six-positive-weight grid. Do not use primary test outcomes for selection.

The primary study and its selection remain a separately reported registered comparison. If the expanded selection changes, fit only the newly selected methods on the existing held-out seeds 200..207; reuse original fits for unchanged settings. Report this as a secondary, validation-driven sensitivity check. If the maximum 1000 is still selected, disclose the unresolved boundary instead of claiming global optimality.

Use eight single-thread CPU workers while the primary study uses twenty-four, within the active 32-CPU allocation. Save all artifacts under results/normalization_continuous_20260928_boundary. Preserve prior files and results.
