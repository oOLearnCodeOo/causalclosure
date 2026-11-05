# Nonlinear closure supervision: fixed output thresholds

Soft-only and Hard+Soft use **mu_order=0.01**. Baseline and Hard-only use no soft penalty. In each table, **all four methods use the same output threshold**. Each preprocessing condition contains 61 d/ER settings × five matched replicates.

| Shared output threshold | Results | Excel |
|---:|---|---|
| 0.3 | [Raw and standardized](fixed_0p3/README.md) | [Download](fixed_0p3/comparison.xlsx) |
| 0.5, 0.6 | [Raw and standardized](fixed_0p5_0p6/report.md) | [Download](fixed_0p5_0p6/comparison.xlsx) |

## F1 and SHD both improve within a d/ER setting

| Data | Threshold | Soft vs Baseline | Hard+Soft vs Hard | Soft vs Hard |
|---|---:|---:|---:|---:|
| Raw | 0.3 | 17/61 | 19/61 | 5/61 |
| Raw | 0.5 | 47/61 | 43/61 | 27/61 |
| Raw | 0.6 | 53/61 | 50/61 | 32/61 |
| Standardized | 0.3 | 42/61 | 36/61 | 10/61 |
| Standardized | 0.5 | 49/61 | 47/61 | 11/61 |
| Standardized | 0.6 | 53/61 | 56/61 | 16/61 |

Counts compare the five-replicate means for each setting, with both higher F1 and lower SHD required. More wins at a higher threshold do not establish better absolute recovery. In particular, raising the threshold from 0.5 to 0.6 lowers all four methods' median F1. Read the full per-d/ER scores alongside these counts.

At 0.3, Hard+Soft raises standardized F1 in all 61 settings, with SHD also improving in 36. Benefits are more concentrated at higher ER. Raw shows localized rather than overall improvement. These comparisons use ground truth exploratorily; they are not independent validation or significance tests.
