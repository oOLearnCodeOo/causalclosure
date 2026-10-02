# DAGMA linear ER8 with SMNC hyperparameters

Run all 45 ER8 datasets (d=20,30,...,100; m=1,...,5), transferring the common
hyperparameters and seed from `results/smnc_rep_0807_per_m_lambda` per run.
The existing NumPy/SciPy DAGMA implementation and evaluation are reused.
SMNC-specific cycle/gating parameters have no DAGMA equivalent.

From the project root, run:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/sfeng51/.conda/envs/uncertainty/bin/python -u \
experiments/dagma_smnc_matched/run_er8.py --workers 8
```

Results: `results/dagma_linear_er8_smnc_matched_hparams_20260929/`.
`manifest.json` records all parameters, source paths, dataset/source hashes and seeds.
Each `noorder/d*_er8_result/m=*/` holds `metrics.json`, `result.pt`, and `run.log`.
`comparison_per_run.csv`, `comparison_summary.csv`, and `comparison.md` compare
DAGMA matched parameters, the recorded SMNC results, and DAGMA outdefault.
All repeats are included. Group summaries explicitly retain per-m configurations.
Use `--prepare-only` to validate inputs or `--summarize-only` for a partial report.
Rerunning resumes completed results only when configurations and seeds match.
Changing inputs or code hashes requires a new output directory.
