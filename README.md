# Structurally Separated DAG Learning with Multi-Scale Normalized Closure

**Shuai Feng and Hao Yan** · NeurIPS 2026

This repository contains the implementation and experimental code for **SMNC (Scale-Normalized Multi-Scale Closure)** and its linear and nonlinear models for learning directed acyclic graphs (DAGs).

[Paper source and build instructions](papers/neurips2026/README.md)

## Method Overview

SMNC constructs a matrix of differentiable reachability logits. The diagonal provides node-level cycle evidence, while off-diagonal entries support pairwise reachability and precedence supervision.

The framework combines:

- **Structural separation:** a bounded structure–magnitude factorization separates the structural gate from edge magnitudes in the linear model.
- **Multi-scale normalized closure:** repeated squaring in log space and normalization by the path-length budget provide multi-scale reachability information and address the attenuation of cycle gradients for long directed cycles.
- **Pairwise precedence supervision:** the closure matrix supports optional reachability and ordering cues, alongside cue-free structure learning.

In the linear model, data fitting, sparsity, and the DAGMA acyclicity barrier act on the weighted adjacency, while SMNC cycle and relation losses use closure logits computed from the structural gate. The nonlinear model derives its gate from first-layer weight norms.

![SMNC computation and integration in the linear model](docs/figures/smnc/smnc_02_full_model_integration_600dpi.png)

[Vector PDF](docs/figures/smnc/smnc_02_full_model_integration.pdf) · [TikZ source](docs/figures/smnc/smnc_02_full_model_integration.tex) · [Figure documentation](docs/figures/smnc/README.md)

## Installation

Python 3.10 or later is required. The main implementations use PyTorch.

```bash
git clone https://github.com/oOLearnCodeOo/causalclosure.git
cd causalclosure
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU experiments, use a PyTorch installation compatible with your hardware and CUDA environment. Additional baseline implementations may require their own dependencies.

## Experiments

Run the following commands from the repository root. These are example entry points rather than a specification of every hyperparameter used in the paper. Use the corresponding runner's `--help` for available options.

### Synthetic data

The Gaussian data generator supports linear and nonlinear structural equation models on Erdős–Rényi graphs. The following example generates one dataset per model family with 10 variables, exactly 20 edges, 10,000 samples, and Gaussian noise with standard deviation 0.2:

```bash
python data_generation/run_gaussian_data.py \
  --family both --out data/synthetic \
  --dims 10 --ers 2 --mids 1 --n 10000 --noise-scale 0.2
```

The generated datasets are stored under `data/synthetic/gauss_linear/` and `data/synthetic/gauss_nonlinear/`. The generator uses the `gaussian_sem_v1` protocol for new datasets; this usage example does not recreate the paper's historical datasets. Reproducing reported results requires the corresponding data and experiment configurations. Adjust the dimension, density, sample size, and seed options for other synthetic settings.

### Linear DAG learning

```bash
PYTHONPATH=src python runners/synthetic/run_differentiable_order_wg_newv2_debug.py \
  --data-dir data/synthetic/gauss_linear \
  --out-dir results/linear \
  --only-mode no_order --order-mode none --dataset-order-mode none
```

### Nonlinear DAG learning

```bash
PYTHONPATH=src python runners/synthetic/run_differentiable_nonlinear_newv2_inter.py \
  --data-dir data/synthetic/gauss_nonlinear \
  --out-dir results/nonlinear \
  --order-mode none --dataset-order-mode none
```

### Sachs protein-signaling data

The repository includes the Sachs condition datasets, reference graphs, and generated order cues in [data/sachs/](data/sachs/README.md).

Both examples pool all 14 conditions without optional order supervision. The linear example uses the original 20-edge reference graph, `data/sachs/Ground_Truth.csv`; the nonlinear example explicitly selects the 17-edge reference graph.

```bash
python runners/sachs/run_sachs_linear.py \
  --sachs-root data/sachs --algo-dir src --dataset all \
  --out-dir results/sachs_linear

python runners/sachs/run_sachs_nonlinear_new.py \
  --sachs-root data/sachs --algo-dir src --dataset all \
  --order-cue-source none \
  --gt-path "data/sachs/Data Files/Ground_Truth_17edge.csv" \
  --out-dir results/sachs_nonlinear
```

See the [Sachs data documentation](data/sachs/README.md) for reference graphs and optional order supervision.

### Runtime evaluation

```bash
python runners/runtime/run_runtime_smnc_linear.py \
  --code-dir src --data-dir data/synthetic/gauss_linear \
  --out-dir results/runtime_linear --only-d 10 --ers 2 --only-m 1
```

### Component ablations and mechanism studies

- [Component ablations](experiments/component_ablation/README.md): controlled linear and nonlinear comparisons of structural decomposition, boundedness, closure, and normalization.
- [Long-cycle studies](experiments/long_cycle_study/): cycle-gradient and decycling experiments.
- [Mechanism probes](experiments/probes/): diagnostic studies of cycle pressure and reachability supervision.

The component-ablation implementation is a standalone experiment snapshot, separate from the main solvers in `src/`. Its documentation provides full-run commands, optional official DAGMA comparisons, and resume instructions.

A CPU smoke test for the ablation pipeline can be run without the full benchmark datasets:

```bash
python experiments/component_ablation/run_smnc_linear_ablation.py \
  --smoke --device cpu --out-dir results/component_ablation/smoke_linear

python experiments/component_ablation/run_smnc_nonlinear_ablation.py \
  --smoke --device cpu --out-dir results/component_ablation/smoke_nonlinear
```

To run the component-ablation tests:

```bash
python -m pip install pytest
python -m pytest -q experiments/component_ablation/tests
```

## Repository Structure

```text
causalclosure/
├── src/                # Core linear and nonlinear implementations
├── runners/            # Synthetic, Sachs, and runtime experiment entry points
├── data_generation/    # Synthetic SEM and graph generation
├── data/               # Sachs datasets and order cues
├── baselines/          # Baseline implementations and experiment variants
├── benchmark/          # Additional benchmark methods
├── experiments/        # Ablations and mechanism studies
├── analysis/           # Result analysis, tables, and plotting
├── results/            # Selected experiment records and output directory
├── notebooks/          # Research notebooks
├── docs/               # Method figures and technical documentation
├── papers/             # Manuscript source and figure assets
└── legacy/             # Earlier implementations retained for reference
```

## Citation

If you use SMNC in your research, please cite:

```bibtex
@inproceedings{feng2026smnc,
  title     = {Structurally Separated {DAG} Learning with Multi-Scale Normalized Closure},
  author    = {Feng, Shuai and Yan, Hao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
