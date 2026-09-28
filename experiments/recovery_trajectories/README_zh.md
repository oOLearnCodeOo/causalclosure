# 连续数据恢复轨迹：Decomp / unnormalized / normalized

## 新增分析 v2

见 [METRICS_zh.md](METRICS_zh.md)：AP/骨架/方向、连续模型与导出图差异、可选 Jacobian、原外阶段边界的一步对照。训练不变；诊断可在另一个进程只读取已完成fit。后续工作说明见 [WORK_HANDOFF_zh.md](WORK_HANDOFF_zh.md)。

## 研究问题

**输入原有连续观测数据 X，三组从相同的正常初始化开始，完整调用原 solver.fit。**
本实验解释 recovery 的组件差异：候选关系何时出现、真/假边强度如何分化、FP/FN 和方向错误
在哪些阶段改变，这些变化与数据拟合及幅值/结构参数的联合更新有什么关系。
这不是新的主 benchmark，也不是人工环去环探针。

本目录不生成新数据、不植入回边、不使用真参数/真图初始化、不冻结 W、不规定删边代价、
不替换拟合目标、不加入 Order 信息、主训练不做中间 checkpoint 分叉（可选离线阶段边界一步诊断见 METRICS_zh.md）。真实图只用于输入完整性
检查和 fit 返回后的离线评价，不进入 optimizer。生产 `src/` 和已有实验/MPS 入口不修改。

## 三组严格匹配

每份已有 normalized 结果的 `metrics.json` 提供完整 `cfg_used`、`dataset_path`、训练 `seed`、
`d/s0/er/m`。只从 JSON 读取设置和位置，不使用参考模型的权重。

| 运行名 | 相对于该样本原 normalized cfg_used 的唯一改变 |
|---|---|
| `decomp` | `mu_cycle=0` |
| `unnormalized` | `smnc_gamma=0` |
| `normalized` | 不改配置，重新完整运行 |

三组的 decoder、lambda、mu/s schedule、学习率、初始化、温度、数值 backend、head dtype、
clipping、readout 范围、阈值、warm/max_iter 与提前停止设置都相同。Raw 不切换另一种
readout：保留参考的 final/all-scale 设置，只改 gamma。实际初始化参数哈希必须一致。

Linear 的 `decomp` 是显式 bounded W/G，W/G 全部联合学习。Nonlinear 使用相同名字以统一
命令，但其准确含义是原 induced-structure backbone 的 `no_cycle`，**不是独立 W/G 分解，
也不是官方 DAGMA**；所有 decoder 参数仍训练。不要把两类 family 的绝对损失值混合比较。
主比较是 decomp 与 normalized；raw 用于归因，不要求三者的性能逐级提升。

这是原参考配置下的组件干预，不是每种方法各自调参后的最优比较。每份数据原来的配置可能
不同，不能声称整个实验用了唯一一套超参数。保留原提前停止后，三组训练上限相同，但实际
步数可能不同，均会记录。历史 normalized 分数单列核对，绝不填进新配对里冒充已完成训练。

## 第一轮范围

默认每个 family：d=60，ER=4/8，m=1..5，10份已有数据、30次训练；两个family共60次。
ER=s0/d，因此 s0=240/480；m 是数据重复编号，不是训练seed。默认核对 n=10000，既不切片，
也不自动调整训练预算。Linear/nonlinear 使用各自原数据，不将它们当作同一份 X。

先检查原结果的配置回放与一个样本的完整三组轨迹，再运行全部选择。不根据哪种方法获胜
选择种子或 checkpoint，不预先保证 normalized 一定改善恢复。

## 代码与观测方式

- `common.py`：输入与配置校验、指标计算。
- `record_training.py`：只读观察子类，继续调用原 fit/minimize/optimizer，不拆分训练。
- `run_recovery.py`：完整配对训练、原始参数快照、失败与续跑记录。
- `analyze_recovery.py`：训练结束后独立重算恢复指标、边增删与环诊断。
- `run_server.sh`：CPU/CUDA快捷入口；不管理 Slurm/MPS。
- `tests/test_recovery.py`：与未包装原solver的全参数一致性及IO/指标测试。

默认每1000次更新前、每个外阶段尝试开始与结束时保存快照。失败/回退尝试单列，不拼接成
一条成功轨迹。local_updates 计数是该 attempt 已提出的更新；linear 的域回退可能撤回或
缩小之前的 proposal，因此不是所有编号都代表最终接受的一步。耗时包含记录开销，不用来
声称独占GPU方法runtime。

快照内容：linear 的 A/Wf/G/M/Z；nonlinear 的 A、诱导G、完整decoder state_dict；阶段、
attempt、mu、mu_cycle、s、学习率、fit_score、部分常规正则统计。保存实际训练协方差及
缩放因子。Linear fit_score 是原solver所用的缩放后score，fit_scale另列。

**快照不是可续训optimizer checkpoint**：未保存Adam动量，不提供中途恢复/分叉。
`--resume`只跳过完整且哈希验证通过的fit；中断的单次fit需要明确选择从原seed重跑。

## 服务器运行

在已有GPU分配的计算节点、你原来能运行两个solver的Python环境中，从仓库根目录执行。
本目录只依赖Python标准库、NumPy和PyTorch；无需新增绘图库或NetworkX。

```bash
cd /scratch/sfeng51/SMNC_proj
R=experiments/recovery_trajectories
python -m unittest discover -s "$R/tests" -v
```

下面是此前仓库回放说明中的reference位置，**本次没有访问服务器scratch确认它们是否仍在**。
目录移动后只改这两个变量，不要把linear参考当作nonlinear参考：

```bash
export REF_LINEAR="$PWD/results/smnc_rep_0807_per_m_lambda"
export REF_NONLINEAR='/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_newv2_inter_output/no_order__mode=none__incmp=0__barrier=A__mu=0.3__muord=0__mucyc=0.1__lr=0.0002__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=20'
```

如果一个根目录含多个相同 d/er/m 的配置，必须缩窄到唯一实验目录；程序不会按成绩或时间
替你选。旧数据移动时可额外传 `--data-dir /绝对路径`，按原basename定位，并记录新的数据哈希。

### 1. 全部预检，不启动训练

```bash
TRUST_PICKLE=1 bash "$R/run_server.sh" linear --dry-run
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --dry-run
```

`TRUST_PICKLE=1`只用于你自己的可信历史NumPy/pickle `.pt`；纯tensor文件可省略。
Dry-run读取全部选中JSON和.pt内容，核对形状、n、真图边数、缺失/重复样本、完整schema和
无cues状态，打印实际步数/lambda/head等，不创建输出。兼容旧的dataset_order_mode=legacy，
但必须同时显式记录used_order=false、order_mode=none、order_source=none；不修改旧记录，
也不把.pt里的Order张量传给fit。

### 2. 单样本三组完整预算检查

```bash
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/linear/single_case \
  bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/nonlinear/single_case \
  bash "$R/run_server.sh" nonlinear --resume
```

查看historical_reference_check.csv，核对本次normalized是否接近历史结果。历史全局dtype、
源版本、硬件可能未记录，不能保证旧分数逐位复现；真实配对只使用本轮新执行的三组。
默认linear初始化dtype=float64，nonlinear=float32；backbone训练均float64，head保留cfg_used，
TF32关闭。若历史nonlinear明确使用全局float64，应三组共同设置INIT_DTYPE=float64并用新OUT。
不要对其中一组单独改设置。

### 3. 正式 d60、ER4/8、m1..5

```bash
TRUST_PICKLE=1 bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --resume
```

每条命令自动顺序运行所有数据与三组方法。脚本不创建后台进程、不申请Slurm、不启动/关闭MPS、
不修改CUDA_VISIBLE_DEVICES；使用当前获批的可见GPU。MPS管道/可见设备按session记录，但变化
不会单独阻止在相同数值环境的新分配上resume。

筛选示例（不同选择使用不同OUT）：

```bash
TRUST_PICKLE=1 DIMS=60 ERS=8 MIDS='1 2 3 4 5' \
  OUT=results/recovery_trajectories/linear/er8 \
  bash "$R/run_server.sh" linear --resume
```

改变数据选择、variants、记录频率、参考配置、源代码或数值环境，需要新OUT。同协议的失败/
中断fit用原命令加`--resume --retry-failed`：旧目录归档到previous_attempts/，从原seed重跑。
不会覆盖已成功但损坏的文件。一个OUT有排他锁，不要并发写入。

## 输出及解读

默认输出：`results/recovery_trajectories/{linear,nonlinear}/d60_er4_8/`。
成功结束自动分析，也可对未完整结束但有成功fit的目录单独执行：

```bash
python "$R/analyze_recovery.py" --out results/recovery_trajectories/linear/d60_er4_8
python "$R/analyze_recovery.py" --out results/recovery_trajectories/nonlinear/d60_er4_8
```

| 文件 | 用途 |
|---|---|
| paired.csv / paired_summary.csv | 同数据同实际初值的恢复差值，delta=后者减前者；只使用双方成功的配对 |
| per_run.csv / run_status.json / run_status.csv | 完成、失败、未运行分开，不给失败补空图分数 |
| trajectory_success.csv | 各阶段fit score、SHD/F1/TP/FP/FN、反向错边、预测边数、AP、TOPK、真/假边分数分位数、Wf/G分组均值、相邻快照增删真/假边 |
| trajectory_all_attempts.csv | 额外保留失败重试的原始记录，不作为一条成功曲线 |
| cycle_diagnostics.csv | A在0.01/0.1/0.3、G在0.1/0.5的含环边、最短含边环长度和SCC诊断 |
| historical_reference_check.csv | normalized新结果对旧记录，仅作为回放核对 |

每个`d*_s0*_er*_result/m=*/{decomp,unnormalized,normalized}/`还有cfg_used、train.log、
trace_index.json、snapshots/*.npz、final.npz。保留文件以便之后检查具体边的轨迹。

SHD=FP+FN，反向边算两项，signed linear使用abs(A)，排除对角。AP正确合并ties，TOPK从
未阈值邻接的非零候选排名，使用真实s0，只是oracle稀疏度诊断。分析从保存参数重建A并核对
指标/所有文件哈希。Cycle列按每条边参与的最短环分类，不是枚举所有环，更不能取代恢复指标。

第一轮发回paired.csv、trajectory_success.csv、cycle_diagnostics.csv、run_status.csv和
manifest.json即可。不能只选有利seed，也不要用不同定义的总objective比较方法优劣。
源码的原数值实现保留，包括clipping/下溢的可能行为；本实验的恢复差异不能自动外推为与
所有数值后端无关的性质。完整测试范围见VALIDATION.md；没有本目录对应的服务器性能结果。
