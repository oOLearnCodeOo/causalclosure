# Sachs CPU/GPU reproduction

All four methods reproduced the archived F1, directed SHD, and thresholded graph on both CPU and GPU. This is a seed-0 reproduction at output threshold 0.3, not a robustness study across seeds.

| Method | Reference F1 / SHD | CPU F1 / SHD | GPU F1 / SHD |
| --- | --- | --- | --- |
| Baseline | 0.5333 / 14 | 0.5333 / 14 | 0.5333 / 14 |
| Hard-only | 0.5000 / 14 | 0.5000 / 14 | 0.5000 / 14 |
| Soft-positive-only | 0.7222 / 10 | 0.7222 / 10 | 0.7222 / 10 |
| Hard+Soft | 0.8333 / 6 | 0.8333 / 6 | 0.8333 / 6 |

SHD here is directed **FP + FN**. Structural SHD, which counts a reversal once, is also retained in the JSON/CSV files and has different values. All eight reruns have zero changed directed edges relative to their respective references.

## Configuration and interpretation

- Sachs: 14 pooled conditions, 11,672 observations, 11 variables; pooled column standardization; 17-edge reference graph; seed 0.
- All methods: initial `mu_init=0.1`, `mu_factor=0.1`, `T=4`, initial `mu_cycle=0.3`, `mu_cycle_factor=0.1`, output threshold `0.3`.
- Baseline: no order cues, `mu_order=0`, no hard mask.
- Hard-only: reverse direct-edge exclusions from the 12 positive ancestry cues, `mu_order=0`.
- Soft-positive-only: 12 positive closure targets only, no reverse-zero soft targets and no hard mask; initial `mu_order=0.5`, `mu_order_factor=0.99`, `order_balance=False`.
- Hard+Soft: the same 12 positive targets plus 12 reverse-zero targets and the hard mask; initial `mu_order=0.5`, `mu_order_factor=0.99`, `order_balance=True`.
- Model/data precision remains float64; the order/SMNC head uses float32, as in the saved configurations. All other configuration fields were checked against the reference metrics.

Continuous weights are not identical across devices. The largest Hard+Soft weight difference from its archived reference is approximately 0.49768 on CPU and 0.33108 on GPU; these differences do not change any edge at threshold 0.3. CPU versus GPU Hard+Soft weights differ by at most 0.16660. The cues are curated and reference-informed, and positive-only and two-sided supervision have different loss normalization. These results establish reproduction of the stated setup rather than a general performance claim.

## Results and provenance

- [CPU comparison](20261106_010412/comparison.md), [CSV](20261106_010412/comparison.csv), [manifest](20261106_010412/manifest.json), [completion status](20261106_010412/status.json).
- [GPU comparison](gpu_20261106_011226/comparison.md), [CSV](gpu_20261106_011226/comparison.csv), [manifest](gpu_20261106_011226/manifest.json), [completion status](gpu_20261106_011226/status.json).
- [Independent matrix verification](verification.json) recomputes metrics and verifies thresholded supports from the saved matrices.
- [Slurm accounting](gpu_20261106_011226/slurm_job.json): job **564429**, **COMPLETED**, exit code **0:0**, A100 MIG 20GB on `sg049`, four concurrent fits, one-hour limit, actual job duration **13m57s**. CPU four-fit wall time was approximately **35m10s** on `sc063`. GPU timing excludes the approximately 27-minute queue wait.
- Each method directory contains `metrics.json` and `result.pt`; logs and per-method completion status are preserved. `result.pt` contains the saved adjacency/readout artifacts, not a resumable optimizer checkpoint.
- References: [Baseline](../sachs_out_rep/no_order/dataset=all_seed=0/), [Hard-only](../sachs_out_rep/hard_only/dataset=all_seed=0/), [Soft-positive-only](../sachs_out_rep/soft_positive_only/dataset=all_seed=0/), [Hard+Soft](../sachs_out_rep/data_order_bal12/dataset=all_seed=0/). The original positive-only reference used CPU; the other three used CUDA.
- [Earlier Sachs audit](../order_modes/sachs_archive.json) and [copy provenance](../sachs_out_rep/copied_runs.json) retain original source paths and hashes. Paths/PIDs in saved manifests and logs are historical cluster records. Timestamped directory names use UTC; these runs took place on November 5, 2026 in America/Phoenix.

## Running in the project workspace

Training calls the unchanged [Sachs runner](../../runners/sachs/run_sachs_nonlinear_new.py) and [algorithm](../../src/differentiable_nonlinear_newv2.py). The [CPU launcher](../../experiments/sachs_reproduce/run.py) and [GPU launcher](../../experiments/sachs_reproduce/gpu.py) load the archived configuration, launch training and generate comparisons. They refuse to overwrite output directories. The preflight audit retains the original `/scratch/sfeng51/SMNC_proj` input paths.

From the project root, using the existing `uncertainty` environment:

```bash
python experiments/sachs_reproduce/run.py --out results/sachs_reproduce/new_cpu --workers 4
sbatch --output=results/sachs_reproduce/new_gpu_%j.log experiments/sachs_reproduce/gpu.sh /scratch/sfeng51/SMNC_proj/results/sachs_reproduce/new_gpu
```

The [Slurm script](../../experiments/sachs_reproduce/gpu.sh) requests one A100 20GB GPU, four CPU cores and one hour for all four fits.
