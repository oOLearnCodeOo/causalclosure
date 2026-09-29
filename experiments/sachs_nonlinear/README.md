# Sachs nonlinear ablations

Run all five settings from the repository root:

```bash
PYTHON=/path/to/python bash runners/sachs/sachs_run.sh
```

Requires the packages in `requirements.txt` and CUDA by default. Set `DEVICE=cpu` for CPU execution (recorded results used CUDA). Pass variant names to run a subset; use `DRY_RUN=1` to print commands without training. Set `OUT_ROOT` to a fresh directory for reruns.

| Variant | Setting | RAW dSHD | RAW F1-dir |
|---|---|---:|---:|
| no_order_no_cycle | No order or closure cycle loss | 24 | 0.250 |
| closure_raw | Unnormalized cycle, gamma=0 | 16 | 0.467 |
| no_order | Normalized SMNC cycle, gamma=1 | 14 | 0.533 |
| data_order_bal12 | Normalized cycle + 12 data cues | 6 | 0.833 |
| data_plus_oracle | Normalized cycle + data/oracle cues (22 positive) | 5 | 0.848 |

These are single-seed runs (seed=0), pooled 14 conditions, 11672 samples, 11 variables, z-score standardization, and the 17-edge reference in `data/sachs/Data Files/Ground_Truth_17edge.csv`. F1-dir is computed as 2TP/(2TP+FP+FN) from each metrics.json `raw` block; dSHD is `shd_directed_edgewise`, not structural SHD or top-k evaluation.

The no-order normalized and unnormalized runs differ only in `smnc_gamma`; both use mu_cycle=0.3 with factor 0.1. Order runs use mu_order=0.5, factor 0.99, and hard reverse-edge exclusion. No-cycle retains the nonlinear DAGMA MLP, log-det constraint, and regularization; it is not an independent W/G decomposition or a separately executed official DAGMA baseline.

Archived `artifacts/<variant>/` contains unchanged metrics.json, result.pt, and run.log from the completed SMNC_proj runs on NVIDIA A30 / PyTorch 2.4.0. Historical absolute paths in those records describe provenance; portable reruns use `runners/sachs/sachs_run.sh`. The source runner and solver are `runners/sachs/run_sachs_nonlinear_new.py` and `src/differentiable_nonlinear_newv2.py`.

Order generation: `notebooks/sachs.ipynb`. Input data and all generated cue CSVs are included under `data/sachs/`. New runs write to ignored `results/sachs_nonlinear/`, leaving the archived results intact.
