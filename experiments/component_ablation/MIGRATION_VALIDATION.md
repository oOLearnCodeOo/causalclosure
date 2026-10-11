# This Migration's Validation

## File integrity

This migration copies the four solver/runner files and three test files from the specified source commit into
`experiments/component_ablation/`. The Git blob SHA created for all seven files in the target repository
exactly matches the source file SHA, recorded per file in `SOURCE_MANIFEST.json`.
No changes were made to the algorithm, default parameters, imports, metric definitions, or training rules.

The new README explains CausalClosure's directory layout and result paths; it does not keep outdated run commands that would direct users back to the old repository branch. The target repository's existing src, runners, baselines, and experiments/probes
are not within the scope of this change, and the original repository is also not modified.

## Tests actually run in this migration

Run under the locally migrated directory layout:

```bash
python -m pytest -q \
  experiments/component_ablation/tests/test_smnc_linear_ablation.py \
  experiments/component_ablation/tests/test_smnc_linear_ablation_audit.py
```

Result: **30 passed / 8 skipped**. Of these, 5 were skipped because the historical newv2 module path was not set,
and 3 were skipped because the official dagma package is not installed. Environment: Python 3.13.5, PyTorch 2.10.0+cpu,
NumPy 2.3.5, no CUDA.

The nonlinear numerical tests were not rerun this time; a full source/target Git blob check was performed on its solver, runner, and test code, and the original same-level import and tests layout was preserved.
Test results previously recorded in the source commit are not results of this run and are not re-counted as passing here.

The user's full linear/nonlinear data, A100/CUDA, or the official-package numerical comparison were not run this time;
this is a code migration, not a new round of scientific experiments. The full tests can be run on the server:

```bash
python -m pytest -q experiments/component_ablation/tests
```

Items for which the historical reference module or the official package is not provided are explicitly marked skipped; the corresponding dependency is needed before they can actually be run.
