# Running Two Ablation Jobs in Parallel: Plain Mode / MPS

Adds `run_parallel_ablation.py`, which is only responsible for launching, verifying, waiting for, and cleaning up independent processes.
The original four solver/runner files are unchanged: the model, initialization, loss, precision, number of training steps, and evaluation method are not changed.
One process runs one variant, each iterating over the selected datasets on its own; this is not combining multiple datasets into a single model.

## What this round adds

For linear, `bounded_wg` and `closure_raw` run together by default, without rerunning DAGMA or normalized SMNC.
The former is bounded-WG with no closure; the latter is the same bounded-WG plus a gamma=0 closure.
Both include boundedness — do not mistakenly call `bounded_wg` the free-weight `wg`.
Before comparing against an existing SMNC, the actual original hyperparameters and data still need to be checked; the parallel launcher does not automatically infer parameters from old results.

Run from the root of the CausalClosure repository, **inside a compute job/terminal that already has a GPU allocated**:

```bash
python experiments/component_ablation/run_parallel_ablation.py \
  --family linear \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear \
  --out-dir results/component_ablation/linear_missing_mps \
  --variants bounded_wg closure_raw \
  --mps on --exclusive-gpu \
  -- --all-data
```

Everything before `--` is the launcher's own arguments; everything after is the original runner's arguments, **shared by both groups**.
For example `-- --all-data --lr 3e-4 --lambda1 0.03` is passed through verbatim to both groups; these are just syntax examples,
not a claim that they match your existing SMNC configuration. By default it inherits the original ablation runner's parameters without any separate tuning.
`--data-dir`, `--out-dir`, `--variants`, `--device`, `--threads`, etc. are controlled by the launcher
and cannot be placed after `--` to override them; this launcher also does not sneak in the official CPU baseline.

Adding `--dry-run` **before** `--` only prints the two planned commands, without creating directories or starting CUDA/MPS,
and without verifying hardware, permissions, or data content. To test only a subset, use after `--`:
`--dims 60 90 --ers 2 8 --seeds 1`, without `--all-data`.

## MPS options

| Option | Behavior |
|---|---|
| `--mps off` (default) | A plain pair of independent processes, MPS not started. GPU mode uses a private empty pipe, to avoid accidentally connecting to the default MPS service. |
| `--mps on --exclusive-gpu` | After confirming an exclusive whole-card allocation and that the site allows users to start MPS, starts its own controller on a private local pipe. |
| `--mps existing` | Connects to the site's already-configured service, preserving its CUDA_VISIBLE_DEVICES and resource limits, and never shuts that service down. |

**`--exclusive-gpu` is only a user confirmation; it does not request a GPU for you, change the compute mode, or turn a shared card into an exclusive one.**
The managed `on` mode should not be used on a login node, someone else's GPU, a MIG slice, or an unauthorized shared GPU.
When a site forbids self-started services, use the administrator-configured service instead; do not use sudo to bypass the policy.

Existing mode prefers `--mps-pipe-dir`, then falls back to the inherited `CUDA_MPS_PIPE_DIRECTORY`,
and if neither is set, queries NVIDIA's traditional default `/tmp/nvidia-mps`. It can only connect to a site-approved pipe.
If that environment variable or `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is already set, on/off mode refuses to start
and suggests using existing; it will not cancel the site's MPS quota. It also fails explicitly when there is no permission to query the service.

```bash
# Plain two-process run: use a different output directory, separate from the MPS results/timing.
python experiments/component_ablation/run_parallel_ablation.py \
  --family linear \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear \
  --out-dir results/component_ablation/linear_missing_plain \
  --variants bounded_wg closure_raw --mps off \
  -- --all-data
```

This implementation uses `nvidia-cuda-mps-control -d` and the traditional interactive commands (the Legacy MPS v2 interface,
intended for deployment on Linux / A100 / CUDA 12.x). The newer v3-only management interface is out of scope for this adaptation;
if the command is unavailable it errors out and does not pretend MPS is enabled. The program does not automatically install drivers, change the MIG configuration, or reset the GPU.

## How to tell MPS is actually enabled

The on mode first uses the CUDA driver, in a short process that respects Slurm's device restriction, to resolve the actual visible GPU UUID,
and only passes that UUID to its own controller and clients, avoiding treating a Slurm logical index as a physical index.
It requires exactly one visible GPU; if the card already has a compute process, MIG is enabled, or compute is disabled, it refuses to start.
Do not manually change a job's CUDA_VISIBLE_DEVICES to the whole node's GPU list.

Each training worker creates a CUDA context **under its own PID**, and then checks:

```text
get_server_list
get_client_list <server_pid>
```

It must find its own PID before writing `mps_verified: true`. Only after all workers pass verification is the shared
startup barrier released, and the original runner is then executed within the same PID — this is not verifying just one unrelated small probe.
If the server failed to start, the connection fails, permission is denied for the query, or the container's PID namespace cannot be matched,
it fails explicitly and stops this round's workers, rather than silently falling back to plain CUDA.

By default **no 50/50 cap is set**; MPS schedules the shared compute itself.
The optional `--active-thread-percentage 50` is a per-client cap on available threads;
it neither splits memory in half nor guarantees each task gets 50% of the compute; it may also reduce throughput.
Existing mode takes the smaller of this value and the inherited cap; it cannot raise the site's quota.
No automatic memory partitioning is provided; OOM can still occur, so test on a representative dataset first.

## Nonlinear

The same launcher supports `--family nonlinear`. Since a normalized result already exists, nonlinear by default only adds
`closure_raw`; to specifically test plain/MPS parallel throughput, both groups can be selected explicitly:

```bash
python experiments/component_ablation/run_parallel_ablation.py \
  --family nonlinear \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_nonlinear \
  --out-dir results/component_ablation/nonlinear_parallel_mps \
  --variants closure_raw smnc --mps on --exclusive-gpu \
  -- --all-data
```

The command above **will rerun smnc**; to only add the missing result, write `--variants closure_raw`.
Nonlinear has no independent decomposition-only version; the launcher does not fabricate that experiment.

## Output, resuming, errors, and timing

```text
results/component_ablation/linear_missing_mps/
├── bounded_wg/             # The original runner's independent output, manifest, summary, and results
├── closure_raw/            # The original runner's independent output
├── parallel_manifest.json  # Launch parameters, source code hashes, and mode
├── parallel_status.json    # Each process's exit code, MPS verification, overall elapsed time, cleanup status
└── launches/<this launch's ID>/
    ├── bounded_wg.log
    ├── closure_raw.log
    ├── *.ready.json        # Worker PID and the verified MPS server PID
    ├── status.json
    └── mps_logs/           # Only in on mode; keeps controller/server diagnostic logs
```

Currently this only aggregates process status, **it does not automatically merge scientific results across worker directories**; when each directory has only one method,
it is normal for the original runner's paired_summary to have no cross-method pairing — this should not be interpreted as "no improvement."
Results are aligned afterward by matching d/s0/m; an existing benchmark can only serve as a controlled comparison when its configuration/data/evaluation match.

The same command with `--resume` added before `--` leaves verification and skipping of successful results to each runner.
When changing the MPS mode, thread cap, shared parameters, or source code, use a new out-dir rather than mixing in new timing conditions.
An old independent process's output directory cannot be directly disguised as this launcher's manifest.

By default 1 CPU thread per process; make sure the job allocation can at least support two workers.
The launcher waits for both groups to finish, which makes it suitable for placing directly inside an sbatch script, with no need for nohup or a shell background `&`.
If either task fails, the final exit code is nonzero; by default the other task is allowed to finish, and `--fail-fast` can stop the remaining worker early.
SIGINT/SIGTERM first ask its own workers to exit, syncing any pending GPU work, before shutting down **the controller it created itself**;
an existing service is never sent quit. All cleanup commands use this run's private pipe, with no global pkill performed.
If it still hasn't exited after 30 seconds, this run's worker is force-terminated and a warning is logged: force-killing an MPS client may affect a shared server.
SIGKILL, a node crash, etc. cannot be guaranteed to clean up automatically; handle leftovers according to the logs and site guidance, and do not blindly stop other services.

`training_wall_seconds` is the total time from the startup barrier being released to all workers exiting;
`wall_seconds` includes startup and MPS cleanup. Neither is the exclusive-GPU single-method runtime reported in a paper.
Whether there is a speedup should be judged by comparing the total completion time of plain vs. MPS runs under the same data, parameters, and budget; no fixed speedup factor is promised.
Parallel mode only increases the opportunity to use idle GPU resources; it does not guarantee being faster than plain two-process mode or reaching 100% GPU utilization.

## Validation scope for this round

Launcher regression tests: 38 passed. Covers that plain CPU two-process runs actually overlap, exit codes, SIGTERM,
resume/config guard, invalid arguments, client PID verification, MPS resource cap, UUID selection, private pipe,
controller ownership, and cleanup. **The MPS/hardware interaction portions use mocks; this is not a real MPS test.**

Combined with the two existing linear regression test files, this round totals 68 passed / 8 skipped; the 8 skips are
5 for the comparison where the historical reference module is not provided, and 3 for the comparison where the official dagma package is not installed.
The full nonlinear solver regression tests were not rerun this time.

A CPU parallel smoke test was also actually run through the original linear runner: `bounded_wg` and `closure_raw`,
20 steps each, two independent processes, both succeeded. This small-scale check should not be taken as evidence of scientific accuracy or GPU speedup.
This round's environment: Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5, no CUDA.
Not yet tested on an A100, the ASU cluster, or a real NVIDIA MPS daemon, and the user's full data has not been run.

```bash
python -m pytest -q experiments/component_ablation/tests/test_parallel_ablation.py
python experiments/component_ablation/run_parallel_ablation.py \
  --family linear --variants bounded_wg closure_raw --smoke --device cpu --mps off \
  --out-dir results/component_ablation/parallel_cpu_smoke
```

## Official interface references

- NVIDIA MPS environment variables, UUID mapping, and thread cap:
  https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html
- NVIDIA MPS start/stop and private pipe:
  https://docs.nvidia.com/deploy/mps/common-tasks.html
- Traditional control/client PID query interface:
  https://docs.nvidia.com/deploy/mps/mpsv2-interface.html
- Slurm MPS configuration and device numbering convention:
  https://slurm.schedmd.com/gres.html
