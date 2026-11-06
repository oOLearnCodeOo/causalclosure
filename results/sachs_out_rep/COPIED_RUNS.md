# Copied Sachs results

These are copies of previously completed runs, not newly trained results. The original files remain in place. Source paths and SHA-256 hashes are recorded in `copied_runs.json`; all four copied files match the earlier Sachs audit.

| Method | Local directory | Initial mu_init | Initial mu_order | Hard mask |
| --- | --- | ---: | ---: | --- |
| Hard-only | `hard_only/dataset=all_seed=0/` | 0.1 | 0 | Yes |
| Soft-positive-only | `soft_positive_only/dataset=all_seed=0/` | 0.1 | 0.5 | No |

Each directory contains `metrics.json` and `result.pt`. Hard-only uses reverse-edge exclusion from 12 positive order cues, with no soft closure loss. Soft-positive-only supervises the 12 positive closure entries only; reverse-zero entries are unsupervised.

Both runs use output threshold 0.3, mu_cycle 0.3, T=4 and mu_factor=0.1. The initial soft-positive-only mu_order is 0.5, with mu_order_factor=0.99. The data are pooled and standardized Sachs observations. These are seed-0 results: the archived hard-only run used CUDA and the positive-only run used CPU. Original metrics are preserved verbatim, including historical source paths; they are provenance records, not portable launch configurations.

Existing controls remain at `no_order/dataset=all_seed=0/` (mu_init=0.1, mu_order=0) and `data_order_bal12/dataset=all_seed=0/` (hard + two-sided soft, mu_init=0.1, initial mu_order=0.5). The existing positive-only experiment runner is [run_test.py](../../experiments/sachs_positive_only/run_test.py).
