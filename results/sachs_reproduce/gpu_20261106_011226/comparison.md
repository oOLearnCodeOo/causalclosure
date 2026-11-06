# Sachs GPU reproduction

Updated: 2026-11-06T01:53:51.713538+00:00. Compared 4/4 runs.

Original training code and archived configurations; seed 0, standardized data, threshold 0.3. SHD is directed FP + FN. Original positive-only used CPU; the other three reference runs used CUDA.

| Method | Reference F1 | GPU F1 | Reference SHD | GPU SHD | Changed edges | Max weight difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.533333 | 0.533333 | 14 | 14 | 0 | 0.000660791 |
| hard_only | 0.500000 | 0.500000 | 14 | 14 | 0 | 0 |
| soft_positive_only | 0.722222 | 0.722222 | 10 | 10 | 0 | 0.00240375 |
| hard_soft | 0.833333 | 0.833333 | 6 | 6 | 0 | 0.331075 |

Status: baseline: complete; hard_only: complete; soft_positive_only: complete; hard_soft: complete

This checks single-seed reproduction, not robustness across seeds. Matching graphs does not imply identical continuous weights.
