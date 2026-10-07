# SMNC Project

这是从 `/scratch/sfeng51/uncertainty_proj/differentiable_framework` 安全整理出的代码项目。

- 整理日期：2026-08-05
- 原目录中的代码、结果和 Git 状态均未被移动或删除。
- 新目录只复制代码与 Notebook，没有复制约 4.8 GB 的历史实验结果。
- `src/` 中的实现和 `runners/` 中的入口是当前优先维护对象。
- 代码需要 Python 3.10+；训练和 CLI 导入还需要安装 PyTorch 的实验环境。

## Method overview

![SMNC computation pipeline and full-model integration](docs/figures/smnc/smnc_02_full_model_integration_600dpi.png)

[View vector PDF](docs/figures/smnc/smnc_02_full_model_integration.pdf) · [Editable TikZ source](docs/figures/smnc/smnc_02_full_model_integration.tex) · [Figure documentation](docs/figures/smnc/README.md)

## 目录

```text
SMNC_proj/
├── src/                    # 当前线性/非线性 SMNC 核心实现和图工具
├── runners/
│   ├── synthetic/          # Gaussian synthetic 主实验
│   ├── sachs/              # Sachs 实验
│   └── runtime/            # runtime 与 rebuttal 汇总
├── baselines/              # classical、K-cycle、order-v2、shared-latent
├── experiments/probes/     # 长环、多环、back-push、cue 梯度探针
├── analysis/               # 绘图、表格和结果重建
├── data_generation/        # synthetic 数据生成
├── legacy/                 # 被新版覆盖或依赖旧接口的代码
├── notebooks/              # 研究 Notebook
├── results/                # 新实验统一输出位置
└── docs/                   # 代码清单与整理说明
```

## 当前主入口

### 线性 synthetic

```bash
cd /scratch/sfeng51/SMNC_proj
PYTHONPATH=src python runners/synthetic/run_differentiable_order_wg_newv2_debug.py \
  --data-dir /path/to/gauss_linear \
  --out-dir results/linear
```

### 非线性 synthetic

```bash
cd /scratch/sfeng51/SMNC_proj
PYTHONPATH=src python runners/synthetic/run_differentiable_nonlinear_newv2_inter.py \
  --data-dir /path/to/gauss_nonlinear \
  --out-dir results/nonlinear
```

### Sachs

```bash
python runners/sachs/run_sachs_linear.py --algo-dir src --out-dir results/sachs_linear
python runners/sachs/run_sachs_nonlinear_new.py --algo-dir src --out-dir results/sachs_nonlinear
```

### Runtime

```bash
python runners/runtime/run_runtime_smnc_linear.py \
  --code-dir src \
  --data-dir /path/to/gauss_linear \
  --out-dir results/runtime_linear
```

## 当前约定

1. 新实验必须显式写入 `results/`，不再把输出放进源码目录。
2. `src/differentiable_order_wg_newv2_debug.py` 是当前线性权威版本。
3. `src/differentiable_nonlinear_newv2.py` 是当前非线性权威版本。
4. `legacy/` 只用于旧结果复现，不作为新实验入口。
5. 在测试补齐之前，不删除 baseline 或 legacy 算法文件。

## 后续整理重点

- 合并 `utils.py` 与 `utils_inter.py`，消除 runner 中重复的 metrics/order 工具。
- 将 `src/` 改为正式 Python package，去除 `PYTHONPATH` 依赖。
- 为 stable-GEMM、order 标签方向、hard mask 和 Top-K 添加测试。
- 修正主 runner 中对阈值后矩阵做 Top-K 的问题。

## Linear / Nonlinear 组件消融实验

新增的 [experiments/component_ablation/](experiments/component_ablation/README.md)
集中放置 decomposition、boundedness、closure 和 normalization 的受控消融。
源版本为 `differentiable_framework` 的 `a786423`（linear）与 `e35468e`（nonlinear），
七个代码/测试文件保持原样，来源哈希和迁移校验记录均在该目录。

该目录是独立实验快照，不替换上面的 `src/` 权威实现或主实验入口。
从本仓库根目录运行，不需要 `PYTHONPATH=src`；数据仍使用外部数据目录，
结果显式写入 `results/component_ablation/linear/` 和 `results/component_ablation/nonlinear/`。
完整命令、官方 DAGMA 选项、全量数据运行及续跑说明见目录 README。

```bash
python -m pytest -q experiments/component_ablation/tests
```
