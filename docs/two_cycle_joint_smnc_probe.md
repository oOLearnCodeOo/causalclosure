# Short + long cycle: same-weight optimization probe

Entry point: `experiments/probes/two_cycle_joint_smnc_probe.py`.

This experiment checks whether a single fixed set of loss coefficients can break both cycles in the same graph while preserving the remaining edges.
It is a two-cycle extension of the fixed-`s` optimization experiment in `experiments/probes/long_cycle_joint_smnc_probe.py`,
not a reference gradient-matching experiment, and not a benchmark for recovering structure from observational data.

## Default settings

- Fixed total dimension `d=64`, with the two cycles disconnected from each other and all other nodes isolated.
- Short cycle length `4`; the second cycle's length is, in turn, `4,16,24,32`. `(4,4)` is the equal-length control.
- Each cycle's path edges start with gate `rho=0.8`, and each has one closing back-edge with `q=0.2`.
- The logits of all candidate edges participate independently in the optimization; non-candidate edges are permanently masked to zero.
- The candidate edges are fixed at `W_f=1`, so `A=G`, with no magnitude-branch update, data-fitting term, sparsity term, or order cues.
- `s=1`, fidelity weight `5`; the cycle weight for both raw and SMNC is **`10`**.
- Default `SGD(lr=0.2)`, 500 updates; CPU, single thread, float64, exact soft max-plus.
- Only at evaluation time is an edge with gate **strictly less than** `0.1` treated as removed; equal to the threshold is still kept.

For each length combination, three objectives are run separately, each restarting from the same initial graph:

```text
fidelity = 5/2 * sum_over_candidate_edges((G_e - G0_e)^2)
logdet   = -logdet(s*I - A*A) + d*log(s)

logdet_only: fidelity + logdet
raw:         fidelity + logdet + mu_cycle * mean_i softplus(U_final[i,i])
smnc:        fidelity + logdet + mu_cycle * mean_i softplus(U_final[i,i]/2^K)
```

where `*` is the elementwise product and `K=ceil(log2(d))`. By default `K=6`, normalization denominator `64`.
The denominator of the outer diagonal mean is always the total dimension `d`, including isolated nodes; fidelity is a sum, not divided by the edge count.
Both heads call the original closure, readout, and cycle BCE in `src/differentiable_order_wg_newv2_debug.py`; no separate closure is written in the new script.
Head logit clipping is disabled, to avoid saturation clipping affecting this diagnostic.

There is **no** gradient balancing, reference coefficient, `a * mu`, per-cycle weighting, automatic tuning, continuation,
post-threshold freezing/hard edge removal, or early stopping after decycling succeeds. The initial gradient is only an additional diagnostic and does not change the loss.
It is not presumed that SMNC will necessarily succeed; breaking only one cycle counts as not completing the whole decycling task.

## Running

From the repository root:

```bash
python experiments/probes/two_cycle_joint_smnc_probe.py --dry-run

python experiments/probes/two_cycle_joint_smnc_probe.py \
  --out-dir results/two_cycle_joint_smnc
```

The first command checks all the initial objectives and gradients and lists the tasks, without training or writing results; the second runs the default 12 optimizations and plots them.
`PYTHONPATH` does not need to be set; the solver is found by default relative to the script's location, or `--solver-file` can be specified explicitly.

To run just one short/long cycle combination:

```bash
python experiments/probes/two_cycle_joint_smnc_probe.py \
  --long-lengths 32 \
  --mu-cycle 10 \
  --out-dir results/two_cycle_L4_L32_mu10
```

`--mu-cycle 100` changes raw and SMNC **together to 100**; it does not give them different coefficients.
`--device cuda` enables CUDA; this experiment is fixed to float64, so MPS is not supported.
`--no-plots` can be used to output numerical results only, in an environment without matplotlib.
The optional `--optimizer adam` uses `(beta1,beta2)=(0.99,0.999), eps=1e-8`;
this is a different protocol from the default SGD and must be reported separately; the learning rate is still explicitly controlled by `--lr`.
`--smnc-matmul-backend stable_gemm` is also an optional diagnostic setting, not the default exact protocol.

A non-empty output directory is refused for overwriting by default; a re-run should use a different `--out-dir`, or explicitly specify `--overwrite`.
Overwriting removes the old completion marker and this script's known numeric tables, without deleting other users' files; plots for other lengths from old runs may still remain,
so it is recommended to use a different directory per configuration. All runs for a given configuration are only complete when `COMPLETED.json` exists.

## Result fields

| File | Content |
| --- | --- |
| `config.json` | The full protocol, K/denominator, solver and runner hashes, PyTorch version, Git HEAD if it could be read |
| `optimization_summary.csv` | The final result and first/sustained decycling step for each length combination/method |
| `trajectories.csv` | Loss, back-edge gates, path retention, and remaining cycle count at step 0, every `record_every` steps, and the final step |
| `initial_gradients.csv` | The initial gradients of fidelity, log-det, closure, and the full objective with respect to the two q-edge logits; not balanced |
| `final_edges.csv` | The zero-based node indices, which cycle it belongs to, initial/final gate, and removal status for each candidate edge |
| `plots/` | For each combination, the short/long back-edge trajectory, remaining cycle count, and short/long path retention rate, 5 PNGs in total |
| `COMPLETED.json` | A marker written once all runs are complete |

Main criteria:

- `remaining_cycles=0` / `dag_success=True`: both cycles are broken; it is not required that the q-edge specifically is the one removed.
  The script also runs an independent topological-sort check on the full thresholded graph, and the result should be consistent with the known cycle count.
- `selective_success=True`: both q-edges are removed, and not a single other path edge is additionally removed.
- `short_path_retention`, `long_path_retention`: total path gate / initial total gate for each cycle;
  `0.97` means 97% of the gate strength is retained, not 97% of the edges. The two cycles are reported separately, to prevent the long cycle from masking damage to the short cycle.
- `first_dag_success_step`: the step at which both cycles first become broken. `stable_dag_success_from_step`:
  acyclic continuously from that step to the final step; empty if a cycle remains at the end. `selective_success` and each cycle also have corresponding fields.
  These events are checked at every step, independent of the sampling interval used for saving the trajectory.

Still having a cycle after 500 steps only means this did not succeed under this fixed budget and weight; it cannot be equated with being unable to decycle under any weight/budget.
Loss values are on different numeric scales across objectives, so methods should not be ranked directly by the magnitude of the final objective.

## Tests and interpretation scope

```bash
python -m unittest discover -s experiments/probes/tests \
  -p 'test_two_cycle_joint_smnc_probe.py' -v
```

Tests cover exact masking, the original gate / zero-fidelity gradient, scaling at fixed total dimension, same-coefficient objectives,
the log-det closed-form formula and its gradient, two-block domain checks, consistency between the two backends, finite differences, the distinction between decycling and selective decycling,
threshold boundaries, per-cycle retention rate, no early stopping/hard removal, final-step logging, and CLI output protection.
The `SMNC_PROBE_SOLVER_FILE` environment variable is only used to specify the solver file for testing; the default test reads directly from the repository's authoritative solver.

Note: with two disconnected cycles at a fixed `d,K`, the objective can be decomposed block-wise.
This version checks whether **the same global weight is simultaneously effective across different lengths**; it should not be interpreted as one cycle stealing the other cycle's gradient.
`test_disconnected_block_gradients_equal_isolated_at_same_d` performs a numerical check of this point.
Increasing `d` changes both the denominator of the diagonal mean and possibly the final scale, so the default d=64 numbers should not be directly treated as
a reproduction of d=32 in Table 4 of the paper.

The code is based on the reviewed repository version `b71a14fb79a5a45cfb9d89c9cff009ea4a18ec5a`,
with the authoritative solver's Git blob at that time being `8ce878e1fb5fe36bec0464fa4449d3151436f458`.
Local numerical verification in the development environment used an extracted copy of the closure method called by that version, not a full repository checkout;
it was not run in the SOL/CUDA environment, and that extracted copy was not modified or copied into the repository.
The test command above is for re-running the interface and numerical verification in the full repository.
