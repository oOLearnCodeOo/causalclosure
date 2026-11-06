# SDCD spectral penalty on the two-cycle probe

Data and scripts behind the appendix comparison of SDCD's spectral-radius penalty
with SMNC and raw closure (figures `images/sdcd/sdcd_smnc_allocation_trajectories.pdf`
and `images/sdcd/sdcd_weight_window.pdf`; regenerate both with `make_figures.py`).

## What was run

The paper's controlled two-cycle probe (appendix `app:two-cycle-optimization`):
d = 64, a short cycle L_s = 8 and a long cycle L_l in {24, 32, 40, 48}, path gates 0.8 and
closing gate 0.2 in both cycles, fidelity weight 5, log-det barrier at s = 1, full-batch SGD
with learning rate 0.2, float64, no logit clipping, removal threshold 0.1.

An SDCD variant adds `mu * h_SDCD(A)` with A = G. `h_SDCD` follows azizilab/sdcd @909feb3,
`sdcd/models/modules.py` `PowerIterationGradient`: u and v start at normalize(ones), 15 power
iterations on (A + 1e-6) at construction and 15 more per optimizer step, warm-started; the
gradient is u v^T / (u.v + 1e-6). `scripts/verify_port_vs_sdcd.py` checks the port against the
original class (difference 0.0 over 200 steps). The raw-closure and SMNC variants call the
paper probe's own code (`scripts/two_cycle_probe_orig_copy.py`, a verbatim copy of
`experiments/probes/two_cycle_joint_smnc_probe.py`).

## Provenance

- Code repo: causalclosure @2d89c15 (branch `experiment/toy-cycle-breaking-validation`);
  solver `src/differentiable_order_wg_newv2_debug.py` sha256 5779ed8a...; probe copy sha256 cd0c0400...
- SDCD: azizilab/sdcd @909feb3 (MIT License; see `LICENSE_SDCD.md`). The power-iteration
  logic in `scripts/two_cycle_sdcd_probe.py` and `scripts/static_allocation.py` is adapted from it.
- Environment: Python 3.10, PyTorch 2.5.1 (CPU), NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3; float64.
- Reproduction check: the archived raw-closure and SMNC runs reproduce on CPU with
  `scripts/two_cycle_probe_orig_copy.py` (the archive was made on CUDA):
  `results/two_cycle_ablation_L8_d64/mu80_steps500` (largest final-gate difference 3.3e-16) and
  `mu80_steps5000`, the run plotted by `make_figures.py` (identical first-break, DAG and
  extra-deletion counts; largest final-edge gate difference 4.4e-16, largest trajectory gate
  difference 4.2e-16 over all 12012 recorded rows; rerun 2026-10-24, `--num-threads 1`).
- Runs were made on 2026-10-24. The scripts still contain the absolute scratch paths of
  that session; adjust the output paths before rerunning.

## Files

| file | produced by | content |
|---|---|---|
| `data/step0_gradient_shares.csv` | `scripts/static_allocation.py` | step-0 share of each penalty's gradient on the short cycle; `experiment=paper` (the four probe problems) and `experiment=sweep` (long-cycle strength varied) |
| `data/sdcd_two_cycle_runs.csv` | `scripts/run_all.sh`, `scripts/run_all_weights.sh` | one row per SDCD run: weight schedule, optimizer, first-break updates, final gates, path retention, extra path edges removed |
| `data/sdcd_threshold_margin.csv` | `scripts/threshold_margin.py` | per constant weight, aggregated over L_l: how many long-cycle lengths break the short cycle, final short gate, retention, extra edges |
| `data/sdcd_trajectories_mu10_30.csv` | `scripts/run_all.sh` | gate trajectories (every 5 updates) of the SDCD runs at mu = 10 and 30 |
| `data/sdcd_ablations.csv` | `scripts/run_all.sh` (steps 2, 3, 6) | constant-weight SGD runs: SDCD as run vs without the log-det barrier (`sdcd_nologdet`), exact Perron vectors (`sdcd_exact`), and the power-iteration shift lowered from 1e-6 to 1e-12 or 0 (`shift_eps`; ablations, not SDCD defaults) |

### Single isolated cycle (`single_cycle/`)

The appendix's single-cycle statement (SDCD at mu = 10 breaks every L in {4, 8, 16, 24, 32}
within 18 updates without extra deletions) comes from `single_cycle/scripts/run_sdcd_sweep.py`,
which adds the same SDCD port to the paper's d = 32 single-cycle probe
(`single_cycle/scripts/long_cycle_joint_smnc_probe_sdcd.py`, a copy of
`experiments/probes/long_cycle_joint_smnc_probe.py` with an added SDCD variant; rho = 0.8,
q = 0.2, s = 1, fidelity 5, SGD lr 0.2, float64, threshold 0.1), sweeping
mu in {1, 3, 10, 30, 100} and 500 / 5000 updates. Before the sweep, the copied probe reproduced
the archived raw/SMNC single-cycle runs exactly (same first-break updates and final gates).

| file | content |
|---|---|
| `single_cycle/data/optimization_summary_sdcd.csv` | one row per (L, mu, steps): `first_correct_break_iteration`, `over_deletion`, `path_retention_ratio`, `q_edge_gate_final` |
| `single_cycle/data/gradient_ratio.csv` | initial closing-edge gradient vs L for log-det, raw, SMNC and SDCD |
| `single_cycle/data/run_config.json` | sweep configuration (its `script`/`probe_module` paths are the original scratch locations) |

The script writes to `sdcd_sweep/` next to itself; the 2.2 MB trajectory file is not included.

The full per-run output folders (all trajectories, final edges, configs) are not included here
because of their size; archive them in the code repo's `results/` before citing further runs.
