# 按原始逐样本配置回放 nonlinear 消融

入口：`run_nonlinear_reference_ablation.py`。直接调用
`src/differentiable_nonlinear_newv2.py`，不调用简化的 `smnc_nonlinear_ablation.py`，
不修改已有 linear 入口、solver 或 nonlinear solver。

## 参考目录与干预

必须提供 **normalized nonlinear 结果**目录，里面有
`d*_s0*_er*_result/m=*/metrics.json`、完整 `cfg_used`、`dataset_path` 和 `seed`。
`smnc_rep_0807_per_m_lambda` 是前面 linear 的参考，不能用来初始化 nonlinear。
配置 schema 不一致、重复数据集对应多个配置、存在实际 order cues 时都会报错，不会猜测。

| variant | 相对于该样本原 cfg_used 的唯一改变 |
|---|---|
| `no_cycle` | `mu_cycle=0`，同一 nonlinear backbone 去掉 cycle loss |
| `closure_raw` | `smnc_gamma=0`，保留原 cycle 系数及 schedule |
| `smnc` | 不改配置，用于原结果回放核对 |

默认同时运行 `no_cycle closure_raw`，不重跑 normalized。只补 unnormalized 则用
`--variants closure_raw`（只有一个进程）。`no_cycle` 不是独立 WG 分解，也不冒充官方
DAGMA；它保留原模型其他所有项，包括参考配置中可能存在的额外正则项。

每个样本自己的 hidden/depth、lambda_A_l1、lambda_dec_l2、mu_init、cycle_every、
cycle_scales、head dtype、gamma 之外的温度、sqrt epsilon、logit clip、A-to-p 映射、
阈值、初始化种子、训练步数和提前停止设置都不变。原 solver 中的 closure 数值 backend
也不换成另一种实现。不支持 CLI 的固定训练超参数覆盖。

参考的 `hard_forbid_direct_from_order=True` 可以保留：在明确 `used_order=false`、
`order_mode=none` 且不传 cues 时，该开关不产生 hard mask。历史结果的
`dataset_order_mode=legacy` 也可接受，但必须同时记录 `order_source=none`、
空 `order_value` 与空 `ord_stats`；原 runner 在 `order_mode=none` 时不读取 legacy cues。
程序不为了让目录名好看而改这个字段，也不会把数据内的 cues 传入 fit。

旧结果中部分样本的 `cfg_used.mu_order=1`，但没有实际 order cues；回放保留此
逐样本系数。原 solver 收到空监督时 order loss 为 0，不需改写配置。

## 更新与检查

从 CausalClosure 仓库根目录（你的服务器目录可能名为 SMNC_proj）执行：

```bash
git pull --ff-only
python -m pytest -q experiments/component_ablation/tests/test_nonlinear_reference_ablation.py
```

下面变量来自当前 `analysis/plots_gaussian_nonlinear_benchmark_withsmnc_top3abbr.py`
引用的 normalized nonlinear 路径。**本次未访问服务器 scratch，不能保证路径仍存在。**
如果本地已移动实验目录，把变量改成实际 nonlinear 参考目录，不要改成 linear 目录。

```bash
REF_NONLINEAR='/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_newv2_inter_output/no_order__mode=none__incmp=0__barrier=A__mu=0.3__muord=0__mucyc=0.1__lr=0.0002__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=20'

python experiments/component_ablation/run_nonlinear_reference_ablation.py \
  --reference-root "$REF_NONLINEAR" \
  --out-dir results/component_ablation/nonlinear_reference_matched_mps \
  --variants no_cycle closure_raw \
  --device cuda --threads 1 --mps on --exclusive-gpu \
  --dry-run
```

Dry-run 读取并验证逐样本 JSON/schema、打印实际参数，不启动 MPS/训练；tensor 内容和
数据哈希在正式阶段检查。不传筛选参数会回放全部参考样本，不需要 `--all-data`、
`--data-dir` 或末尾 `--`。子集支持 `--dims ... --ers ... --seeds ...`；`--limit 1` 可试跑。

确认后删除 `--dry-run` 同时开始两组。只有已获批的整卡独占分配，且站点允许用户 MPS
时才用 `--mps on --exclusive-gpu`；已有获批服务用 `--mps existing`，按需指定 pipe。
不要在 linear 正占用的 GPU 上另建 controller，也不要接入即将被旧 launcher 清理的服务。
MPS 生命周期和真实 worker PID 校验复用 `run_parallel_ablation.py`；不改变它的策略。

先核对一个原 normalized 样本可在**新 out-dir**下使用 `--variants smnc --limit 1`。
这比直接假设旧结果与当前源码/硬件逐位一致更可靠。需要加载自己的旧 pickle/NumPy .pt
时加 `--trust-pickle`，不要对不可信文件使用此选项。

## 初始化精度（不属于 cfg_used 的环境设置）

当前原 nonlinear runner 没有调用 set_default_dtype；原 decoder 的 fc2 使用全局默认
精度分配和随机初始化，然后转换为 float64。因此不能直接照搬 linear 的全局 float64
设置，否则即使 seed 相同也会改变初始网络。

新入口默认 `--initialization-dtype float32`，匹配该原 runner 在全新进程中的行为。
**backbone 训练仍为 float64**，head 使用每个样本 cfg_used 中的 dtype。若你当时的本地
runner 另行设置了全局 float64，所有组共同加 `--initialization-dtype float64`；该设置
写入 manifest。程序保存每个初始 state_dict 和 SHA256，检查新组之间初值相同。
仅凭旧 cfg_used 不能恢复未记录的历史全局 dtype，必要时做原 normalized 小样本回放。
PyTorch 默认 dtype 说明：https://docs.pytorch.org/docs/2.7/generated/torch.set_default_dtype.html

## 输出与续跑

每个 variant 独立保存到 `<out>/<variant>/d*_s0*_er*_result/m=*/`，包含 metrics.json、
result.pt 和 train.log。初始/最终网络参数、原始连续邻接、原 solver 的阈值邻接分别保存。
`topk` 从连续邻接排名；`topk_after_threshold` 从已阈值邻接排名。后者用于核对历史
口径，但 ties 的排序规则不宣称跨不同实现完全一致。二者均是 oracle-sparsity 诊断。

根目录有 summary.csv、per_run.csv、paired_differences.csv、paired_summary.csv、
counts.csv、run_status.json、parallel_status.json、manifest.json 和每次启动的 logs。
原 normalized 的 raw 指标对比单列在 reference_comparison.csv，并标注
`historical_normalized_not_rerun`，不会把旧结果伪装成这次成功训练。
配对只用相同数据集上双方成功的结果；paired_summary 单列失败/未完成配对数量。
并发耗时不是独占 GPU 方法 runtime；文件存在也不代表任务成功。

使用全新输出目录，不复用之前固定配置的 nonlinear 目录。相同命令加 `--resume`
只跳过验证通过的成功结果。参考 JSON、数据、源代码、初始 dtype、MPS 模式或参数改变
会拒绝续跑；不应通过删掉 manifest 强行混合结果。参考和输出必须是互不包含的目录。

## 本次验证范围

新增测试 **29 passed**：逐样本参数保留、仅单字段改变、NaN 辅助指标处理、线性配置拒绝、
实际 cues/重复配置拒绝、两种初始化 dtype 下三种干预与原 solver 的全参数一致性、
三个真实 CPU worker（两个合成数据集，共六次 fit）、续跑、损坏结果和失败审计。
MPS 相关测试仅 mock 验证 worker PID 检查及生命周期委托，不是真实 CUDA/MPS 实测。
另运行现有两份 linear 测试；合计 **59 passed / 8 skipped**，不是整个仓库的完整测试套件。
8 项跳过为 5 项历史 linear 参考未指定、3 项官方 DAGMA 包未安装。
环境 Python 3.13.5、PyTorch 2.10.0+cpu、NumPy 2.3.5、pytest 9.0.2。
未读取服务器真实 nonlinear 结果、未在 A100/MPS 上运行或提交 Slurm 作业。
