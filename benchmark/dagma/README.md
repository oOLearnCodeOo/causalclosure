# DAGMA linear benchmark

This folder contains the NumPy/SciPy DAGMA linear baseline used for the
Gaussian linear benchmark.

The default hyperparameters reproduce the effective configuration stored in
the legacy `gaussian_linear_dagma_outdefault` results:

- `lambda1=0.03`
- `w_threshold=0.3`
- `lr=0.0003`
- `warm_iter=20000`
- `max_iter=10000`
- `T=5`, `mu_init=1`, `mu_factor=0.1`
- `s=[1.0, 0.9, 0.8, 0.7, 0.6]`
- `beta1=0.99`, `beta2=0.999`

Results use the SMNC-style layout:

```text
results/noorder/d60_s0480_er8_result/
  m=1/metrics.json
  m=1/result.pt
  ...
  m=5/metrics.json
  m=5/result.pt
  summary.json
```

The runner reuses complete cached per-m results when their configuration
matches. A group summary is written only when all five `m` results exist.

Run the complete benchmark from this directory:

```bash
python -u run_gaussian_linear_dagma.py
```

Use `--only-d`, `--only-s0`, `--only-er`, and `--only-m` with comma-separated
integer values for targeted runs.
