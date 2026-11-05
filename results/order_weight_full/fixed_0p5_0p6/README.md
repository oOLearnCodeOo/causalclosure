# Nonlinear closure supervision: shared thresholds 0.5 and 0.6

[结果总览](report.md) · [合并 Excel](comparison.xlsx)

| Data | Threshold 0.5 | Threshold 0.6 |
|---|---|---|
| Raw | [Table](raw/t0p5/report.md) | [Table](raw/t0p6/report.md) |
| Standardized | [Table](standardize/t0p5/report.md) | [Table](standardize/t0p6/report.md) |

Each table includes all 61 d/ER settings and five matched replicates per setting. All four methods use the same output threshold within a table: `W_mag_est >= threshold`. Soft-only and Hard+Soft use `mu_order=0.01`; Baseline and Hard-only use no soft penalty. All fits use `mu_init=0.3`. No models were retrained for threshold comparison.

`summary.csv` contains 244 setting rows. `runs.csv` contains 4,880 per-replicate graph evaluations (two preprocessing variants × two thresholds × four methods × 305 datasets). F1 is `2TP/(2TP+FP+FN)`; SHD is `FP+FN`, counting a reversed edge twice. The tables retain worse, tied and better settings.

Thresholds were explored using ground truth. These comparisons are descriptive, not independent validation or significance tests. The d60/ER5 m1 dataset includes the earlier weight-selection pilot. The wider relative soft advantage at 0.6 does not imply better absolute recovery than at 0.5.

## Rebuild the tables from the published records

From the repository root, with Python 3.9 or newer and no third-party packages:

```bash
python experiments/order_weight/fixed_tables.py --runs results/order_weight_full/fixed_0p5_0p6/runs.csv --out /tmp/nonlinear_fixed_tables
```

Use a new or empty output directory. This recomputes per-setting means, sample standard deviations and paired comparisons from the published records; it does not retrain models or threshold matrices again. Full trained matrices and the complete 85-threshold scan remain in the original local experiment workspace.

`validation.json` records the original generation provenance; `verification.json` records comparison checks. `source_validation.json` records the prior 3,660-matrix recomputation audit. Absolute `/scratch/...` paths in provenance identify the original workspace. SHA-256 hashes in `publication.json` verify the uploaded numerical artifacts.
