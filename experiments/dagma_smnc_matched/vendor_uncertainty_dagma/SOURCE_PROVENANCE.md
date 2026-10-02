# DAGMA nonlinear source provenance

The nonlinear solver was copied from the user's `uncertainty_proj` workspace:

```text
/scratch/sfeng51/uncertainty_proj/dagma/nonlinear.py
/scratch/sfeng51/uncertainty_proj/dagma/locally_connected.py
/scratch/sfeng51/uncertainty_proj/dagma/utils.py
/scratch/sfeng51/uncertainty_proj/dagma/utils_new.py
```

The nonlinear experiment runner was adapted from
`/scratch/sfeng51/uncertainty_proj/dagma/run_gaussian_nonlinear_dagma.py` to read
the new exponential-noise datasets, preserve the SMNC training seeds, expose the
requested stage schedule, and store results under the matched experiment folder.
The upstream runner itself is not copied because its default input and output
paths point into `uncertainty_proj`.

The copied solver uses `DagmaMLP` and `DagmaNonlinear.fit`. The fit uses the
log-MSE objective, log-det acyclicity term, Adam, and the original solver's
retry behavior when an iterate leaves the M-matrix domain. The source SHA256
digests are recorded in each scale's `manifest.json`.

The copied files currently match their source files byte-for-byte:

| File | SHA256 |
|---|---|
| `nonlinear.py` | `25226e9b8a86f0b315d21f66d127b457417457d4f73267ef4593a3c6c6b8415c` |
| `locally_connected.py` | `04c7be56f2fd4050b5018734d73e3da3270064e579aa72e13ccf93902e96e621` |
| `utils.py` | `b6479ed893da82143e51ec33d5046595e221f7b38fcd96b470b2874367a456d3` |
| `utils_new.py` | `083df2dc2155abb671e8cfecee8a44267920ae29c04fe8361e4ba1abd2bb063f` |
