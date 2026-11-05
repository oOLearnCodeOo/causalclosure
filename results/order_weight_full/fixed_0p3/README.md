# Nonlinear closure supervision: common output threshold 0.3

[Raw 全部d/ER结果](raw/t0p3/report.md) · [Standardized 全部d/ER结果](standardize/t0p3/report.md) · [合并 Excel](comparison.xlsx)

All four methods use `W_mag_est >= 0.3`. Soft-only and Hard+Soft use `mu_order=0.01`; Baseline and Hard-only use no soft penalty. All fits use `mu_init=0.3`. Raw and standardized are separate, each with 61 d/ER settings and five matched replicates per setting. This is postprocessing of the same saved matrices, without retraining.

## 加入soft是否改善

每个设置比较5次重复的F1/SHD均值。两项改善表示F1严格提高且SHD严格降低。

| 数据 | Soft vs Baseline：两项改善 | Hard+Soft vs Hard：两项改善 | Soft vs Hard：两项改善 |
|---|---:|---:|---:|
| Raw | 17/61 | 19/61 | 5/61 |
| Standardized | 42/61 | 36/61 | 10/61 |

标准化Hard+Soft的F1在全部61个设置中高于Hard-only，其中36个设置SHD也降低。其配对差值中位数为F1 +5.02个百分点、SHD减少2.0。Raw的Hard+Soft改善较局部，配对差值中位数为F1 −0.73个百分点、SHD增加6.4，不能概括为整体提升。

| ER | Raw：Hard+Soft两项改善 | Standardized：Hard+Soft两项改善 |
|---:|---:|---:|
| 2 | 0/11 | 2/11 |
| 4 | 1/11 | 5/11 |
| 5 | 1/10 | 5/10 |
| 6 | 5/10 | 7/10 |
| 7 | 5/10 | 8/10 |
| 8 | 7/9 | 9/9 |

The gain is more prevalent in standardized and higher-ER settings, but it is not monotonic in every d. Available d sets differ slightly across ER. All worse, tied and better settings are retained. F1 is `2TP/(2TP+FP+FN)` and SHD is `FP+FN` (a reversal counts twice). These are exploratory ground-truth comparisons, not significance tests or independent validation. The d60/ER5 m1 dataset includes the earlier weight-selection pilot.

## Reproduce

From the repository root, with Python 3.9 or newer and no third-party packages:

```bash
python experiments/order_weight/fixed_tables.py --thresholds 0.3 --runs results/order_weight_full/fixed_0p3/runs.csv --out /tmp/nonlinear_fixed_0p3
```

Use a new or empty output directory. This rebuilds means, sample standard deviations and comparisons from the 2,440 published replicate records. It does not retrain models or threshold matrices again. Full trained matrices and the complete 85-threshold scan remain in the original experiment workspace.

The new format matches the previously retained threshold-0.3 results. `validation.json` records provenance, `verification.json` documents numerical checks and reproduction, and [source_validation.json](source_validation.json) records the prior full matrix-recomputation audit. Absolute `/scratch/...` paths identify the original workspace.

[共同阈值0.5与0.6](../fixed_0p5_0p6/report.md) · [全部固定阈值结果索引](../README.md)
