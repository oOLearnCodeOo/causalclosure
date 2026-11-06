# Sachs CPU reproduction

Updated: 2026-11-06T01:39:22.880844+00:00. Compared 4/4 runs.

All runs use archived configurations and seed 0, pooled standardized data, and output threshold 0.3. SHD below is directed FP + FN, matching the prior table. The reference baseline, hard-only and hard+soft runs used CUDA; positive-only used CPU.

| Method | Reference F1 | CPU F1 | Reference SHD | CPU SHD | Changed edges | Max weight difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.533333 | 0.533333 | 14 | 14 | 0 | 0.00088761 |
| hard_only | 0.500000 | 0.500000 | 14 | 14 | 0 | 0.000268756 |
| soft_positive_only | 0.722222 | 0.722222 | 10 | 10 | 0 | 0 |
| hard_soft | 0.833333 | 0.833333 | 6 | 6 | 0 | 0.497679 |

Status: baseline: complete; hard_only: complete; soft_positive_only: complete; hard_soft: complete

This checks single-seed reproduction. It does not test robustness across seeds. Matching thresholded graphs does not imply numerically identical fitted weights.
