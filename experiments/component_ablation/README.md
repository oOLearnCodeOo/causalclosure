# Linear / Nonlinear 组件消融实验

这里集中放置 decomposition、boundedness、closure 和 normalization 的受控消融代码。
本目录从 `oOLearnCodeOo/differentiable_framework` 的
`smnc-linear-component-ablation-20260918` 分支迁入：linear 来自 `a786423`，
nonlinear 来自 `e35468e`。四个 solver/runner 和三份测试按原文件完整复制，
没有改动算法、默认超参数、数值 backend 或评估规则；逐文件 Git blob SHA 见
[SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。这是指定版本的实验快照，不会自动跟随 `src/` 更新。

## 为什么放在这里

`experiments/component_ablation/` 直观表示“组件消融实验”，与 `experiments/probes/`
中的机制探针区分。这里是一套独立、可复现的实验，不覆盖 `src/` 的权威实现，
也不混入 `baselines/` 或原有 `runners/synthetic/` 主实验。

四个 Python 文件保留在同一层：nonlinear 复用 linear 文件中的 stable-GEMM、
指标、数据校验和文件写入函数。这样无需为了目录拆分修改 import，原有源码哈希也保持一致。

```text
experiments/component_ablation/
├── README.md
├── SOURCE_MANIFEST.json
├── MIGRATION_VALIDATION.md
├── smnc_linear_ablation.py
├── run_smnc_linear_ablation.py
├── smnc_nonlinear_ablation.py
├── run_smnc_nonlinear_ablation.py
└── tests/
    ├── test_smnc_linear_ablation.py
    ├── test_smnc_linear_ablation_audit.py
    └── test_smnc_nonlinear_ablation.py
```

**以下命令均从 `CausalClosure` 仓库根目录运行，不需要设置 `PYTHONPATH=src`。**
实验数据不复制进仓库；结果统一显式写入 `results/component_ablation/`。
不要省略 `--out-dir`：为保持迁移前后代码完全一致，runner 内部仍保留旧的相对路径默认值。

## 比较哪些组件

| 数据/入口 | 默认比较 | 解释 |
|---|---|---|
| Linear | `dagma` → `wg` → `bounded_wg` → `closure_raw` → `smnc` | 相邻比较分别对应 decomposition、boundedness、closure、normalization |
| Nonlinear | `dagma` → `closure_raw` → `smnc` | 固定同一个 nonlinear MLP，比较 closure 和 normalization |

两个入口都支持 `--include-official-dagma`，另加 `dagma_official`，实际调用安装的官方包。
`dagma` 是匹配优化器/网络的基准实现，不冒充调用了官方包。Linear 官方 NumPy 版本在 CPU
运行，不能把耗时与 CUDA 版本直接比较；nonlinear 官方 PyTorch 版本使用所选设备。

Nonlinear 结构量由第一层权重诱导：`A[i,j]=||fc1[j,:,i]||_2`，`G=A/(A+c)`，
不是独立可训练的 W/Z decomposition，因此不虚构一行重复的“decomposition-only”。
两套实验中 `closure_raw` 与 `smnc` 的配置都只有 gamma 不同。组件差异是条件性的增量，
不意味着彼此独立、必然提升或能简单相加。全部关闭外部 order cues 和 hard reverse masks。

## 环境与测试

使用已有的 Python >=3.10、NumPy、PyTorch 环境；不要为这次迁移重装集群 CUDA/PyTorch。
测试需要 pytest；官方对照需要 dagma 包。缺少官方包时不会用其他实现替代。

```bash
python -m pytest -q experiments/component_ablation/tests

python experiments/component_ablation/run_smnc_linear_ablation.py \
  --smoke --device cpu --out-dir results/component_ablation/smoke_linear

python experiments/component_ablation/run_smnc_nonlinear_ablation.py \
  --smoke --device cpu --out-dir results/component_ablation/smoke_nonlinear
```

Smoke 是小规模流程检查，不是方法精度实验。重复 smoke 时使用新的输出目录或按原设置加
`--resume`。测试中的历史源码对照需要显式提供 `SMNC_REFERENCE_MODULE` 和
`SMNC_NONLINEAR_REFERENCE_MODULE`；未提供时分别跳过 5 项和 6 项。官方包未安装时
另外跳过 5 项。不要把 skipped 当成 passed，也不要把源提交中的旧测试记录当成本次重跑结果。

## 全量 linear

```bash
python experiments/component_ablation/run_smnc_linear_ablation.py \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear \
  --out-dir results/component_ablation/linear \
  --all-data --include-official-dagma --device cuda --dry-run
```

确认数量后删除 `--dry-run` 开始训练。找到 N 个数据集时，默认五组为 5N 次，
加官方基准为 6N 次。Linear 的扫描器读取匹配命名的 `.pt`，并不自动判断数据生成机制；
务必只指向 linear 数据目录，不能指向混有 nonlinear/旧结果的上级目录。

## 全量 nonlinear

```bash
python experiments/component_ablation/run_smnc_nonlinear_ablation.py \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_nonlinear \
  --out-dir results/component_ablation/nonlinear \
  --all-data --include-official-dagma --device cuda --dry-run
```

确认清单后删除 `--dry-run`。默认三组为 3N 次，加官方基准为 4N 次。
默认扫描 `*nonlinear*.pt`；非标准命名时可显式设置 `--file-glob '*.pt'`，但数据目录
必须确实只包含目标 nonlinear 数据。Nonlinear 使用真实 MLP，全样本前向/反向，非 minibatch。

两种入口的 `--all-data` 都忽略 dims/ers/seeds 筛选。先做子集可替换为：

```text
--dims 60 90 --ers 2 8 --seeds 1 2 3 4 5
```

文件名需要 d=、s0=、m=，当前要求 s0/d 为整数；内容需要 X/W_true，边数与 s0 一致。
Dry-run 只检查文件发现和配置，不表示数据 tensor 内容已全部验证。
仅对自己可信的旧式 NumPy/pickle `.pt` 数据使用 `--trust-pickle`。

## 默认设置与解释边界

| 设置 | Linear | Nonlinear |
|---|---|---|
| T / 名义更新数 | 5 / 90,000 | 5 / 50,000 |
| 学习率 | 0.005 | 0.0002 |
| mu_init | 10 | 0.3 |
| lambda1 | 0.01，作用于 A | 0.0001，作用于 fc1 |
| 额外 L2 | 无 | Adam coupled weight decay：mu × 0.005 |
| mu_cycle | 1 | 0.1 |
| readout | smnc_final | smnc_all |
| RAW 阈值 | 0.1 | 0.2 |
| nonlinear hidden / depth | 不适用 | 20 / 1 |

两套 backbone 都为 float64，head 默认 float32，TF32 关闭，默认禁用提前停止。
域失败重试可能改变实际更新数、s、学习率，详见 audit。这是固定配置消融，
不是各方法分别调参后的最优比较。Normalization 的公平系数敏感性实验应当另外成对运行，
不要按测试图 ground truth 恢复分数选择系数。

两组 closure 默认共用 stable_gemm 且关闭 logit hard clip；exact/float64 可用于数值诊断。
Stable GEMM 在极端分数差异下仍可能下溢。Nonlinear 另保留 `legacy_clipped` 作为历史数值
实现对照；不要让 raw/normalized 使用不同 backend。默认 nonlinear 允许训练时自输入，
由 barrier 惩罚，导出时清零对角线；audit 保存清零前的 diagonal_max。它不是显式的
zero-self-input 模型；`--no-allow-self-loops` 应共同使用且不能与当前官方适配器并跑。

## 输出与续跑

```text
results/component_ablation/
├── linear/       # linear 数据各方法、summary、paired_summary 等
├── nonlinear/    # nonlinear 数据各方法、summary、paired_summary 等
├── smoke_linear/ # 可选，小规模流程检查
└── smoke_nonlinear/
```

这些目录由运行命令创建，迁移不会上传数据集、模型权重或历史结果。
每次运行保存连续 A、阈值 A、由连续 A 计算的 TOPK，以及配置、审计和模型状态。
`summary.csv` 看各方法指标，`paired_summary.csv` 看同一个 m 上的组件增量；同时检查
`counts.csv` 和 `run_status.json` 的失败/待运行数。配对成功集合仍可能存在选择偏差。
TOPK 使用 oracle s0，只是排序诊断，不替代 RAW；没有事后删边投影成 DAG。

原命令加 `--resume` 才会跳过已校验的成功结果。数据路径、环境或配置变化后不要强行
复用旧 manifest；采用新的输出目录。每个输出目录只能有一个写入任务；nonlinear 的
.writer.lock 必须在确认无活跃写入进程后才可清理。

本次迁移的实际校验范围见 [MIGRATION_VALIDATION.md](MIGRATION_VALIDATION.md)。
