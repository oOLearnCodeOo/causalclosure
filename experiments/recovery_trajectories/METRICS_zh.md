# Recovery 中 normalization 的作用：新增指标、边界与运行说明

## 1. 本次研究什么，改了什么

输入相同的连续观测 X，正常初始化，完整调用原 solver.fit，比对三组：

| 名称 | 相对于该样本原 normalized cfg_used 的唯一改变 |
|---|---|
| decomp | mu_cycle=0 |
| unnormalized | smnc_gamma=0 |
| normalized | 不改配置，重新完整训练 |

全部参数联合训练，不生成特殊图，不植入环，不冻结 W，不加入 Order，不使用真图初始化。
新增指标不进入训练目标，不替换数据拟合损失，不改变 optimizer 和原预算。
Linear 是显式 bounded WG；nonlinear 的 decomp 名称仅统一命令，实际是原 no_cycle backbone，
不是独立 W/G decomposition。原数值 backend、精度、clipping、自环处理全部保留。

本次分析 **预测依赖 → 连续边分数 → 导出图** 的连接，不预设 normalized 有优势。
详细数据/配置配对协议见 [README_zh.md](README_zh.md)。完整测试见 [VALIDATION.md](VALIDATION.md)。

## 2. 拟合与结构区分

已有 analyze_recovery.py 的恢复轨迹中，新增：

- skeleton_ap：无序节点对连接的 AP，分数 max(|A_ij|, |A_ji|)。
- direction_margin_mean：真边上的平均 (|A_ij|-|A_ji|)/(|A_ij|+|A_ji|)。
- direction_correct_fraction：严格满足 |A_ij|>|A_ji| 的真边比例。
- direction_tie_fraction / direction_zero_evidence_fraction：打平与双方为零分别报告。

零/零记 margin=0，不记为方向正确。原 nonlinear estimator 存在 sqrt epsilon 底噪，
因此零输入权重组也可能呈现非零打平；不为指标修改其邻接定义。小权重的方向分数为正，
不代表边已经恢复，仍须报告 recall、边数和真边绝对分数。

AP 合并相同分数 ties。共同正比例缩放不会改变 AP，因此它帮助区分排序变化与阈值标定。
真图只在离线评价使用，不用于选择训练更新或 checkpoint。
fit_structure.csv 把结构指标与同一评价矩阵的原拟合损失对应起来。
应看预定 checkpoint 的完整轨迹，不各自挑最有利点；不跨不同 family 比较总 objective。

## 3. 连续模型与导出图的差异：实际关闭输入，不只画图

在保存模型的副本上，真正移除导出图不包含的关系：linear 把对应 A 置零；
nonlinear 把对应的整个 fc1 输入权重组关闭，同时保留原有 mask。
不重新拟合，不回写训练状态，不添加额外 DAG 投影。

| 字段 | 定义 |
|---|---|
| extraction_mse | ||f_theta(X_eval)-f_theta^B(X_eval)||_F^2 / (n_eval*d) |
| fit_delta | 原拟合 score(导出图副本) − score(连续模型)，可为负 |
| continuous_mse / exported_mse | 逐元素 MSE |
| continuous_fit_score / exported_fit_score | 同一定义的原始数据拟合 score，不含正则 |

Linear 用**训练均值**中心化评价 X，保留训练协方差的缩放因子。Nonlinear 保留原 mse 或
log_mse 公式，不把每个 batch 的 log loss 平均值当成整个评价集的 loss。

### 自输入必须单列

Nonlinear 原 forward 可能使用对角输入，导出图则去掉对角边。因此另外报告：
self_removal_prediction_mse、self_removal_fit_delta，以及 offdiag_extraction_mse。
后者只比较“去掉自输入的模型”与最终导出支持模型，避免把对角项全算到边阈值的影响。
这些平方误差不是可相加分解。

### 控制图大小，避免更密的图自然占优

默认同时报告原 cfg.w_threshold，以及预定 k=2d、4d、8d 的非零最高分候选。
requested_edges 与 selected_edges 分开；候选不足 k 不补零；ties 固定稳定排序并标记。
--oracle-topk 可以额外按真 s0 导出，只标为 oracle 稀疏度诊断，不进入拟合。
每条记录都报告输出支持的 is_dag 与 SHD/F1。存在环就称“支持图”，不冒称 DAG。

小 extraction gap 本身不证明因果结构正确：空模型、错误模型或过密模型也可能自洽。
需要与拟合、AP/方向、恢复指标及相近保留边数一起判断。

## 4. Nonlinear 可选函数依赖诊断

--jacobian 对实际模型计算样本 RMS 局部偏导：
J_ij=sqrt(mean_r[(partial f_j(x_r)/partial x_i)^2])，矩阵轴为 [source,target]。
把 J 的 AP/骨架 AP/方向分数与参数邻接分数对应，以检查参数中的边是否对应实际函数依赖。
它不是总因果效应或干预效应，不替代原 estimator，也不参与训练。
默认固定随机抽取最多128个评价行，保存其原始行索引。小 batch 计算，不混合样本。

## 5. 同状态的一步更新：只在原外阶段边界

可选 --one-step 从 decomp 的第2/4个成功阶段的**开始状态**复制三组模型，
分别调用原 minimize 执行一次更新。原 solver 在每次 minimize 开始本来就重新建立 Adam，
所以这里沿用原行为；不是随意丢弃阶段中间的动量后冒称忠实回放。

全部原参数及完整训练 X 参与这一步更新，不使用真图或评价矩阵计算训练梯度。
mu、s、lr 和 lr_decay 来自真实 attempt；cycle 系数使用该阶段原 schedule，不重置为初始值。
cycle_every>1 时第一个更新可能没有 cycle，cycle_applied 明确说明，不能把相同结果解释成无效。

stage_boundary_one_step.csv 记录拟合/AP/方向前后变化、真/假边分数变化及实际系数。
对应完整参数也保存。它是局部归因诊断，不是新的独立数据重复，不保证长期恢复收益。
没有实现任意阶段内 Adam checkpoint 续训。原训练快照和结果不被修改。

## 6. 评价数据来源与泄漏边界

--eval-mode auto 优先用原 .pt 中没有传给 fit 的 X_test；没有时用固定训练样本子集，
每条记录明确标为 train_diagnostic_NOT_heldout。**不会事后切出已训练过的行再称 held-out。**
--max-rows 1024 仅限制评价开销，不减少原训练数据；0 表示全部评价行。
--eval-mode test 在缺少 X_test 时直接报错。

可选 --diagnostic-map eval_map.json：

```json
{
  "d=60/er=4/m=1": {
    "path": "/absolute/path/test_d60_er4_m1.npz",
    "key": "X",
    "training_x_sha256": "manifest.json 对应 task 的 x_sha256"
  }
}
```

映射需覆盖本次选中的所有数据。外部矩阵须同变量顺序、同单位；是否真正独立由生成过程保证，
代码不能统计证明独立性，只检查绑定身份、形状、有限值和文件/样本/索引哈希。
外部文件不得与训练文件相同。不要为这个诊断重设训练预处理。

## 7. 服务器上先训练

在已有计算节点/GPU分配及原 Python 环境执行；不申请 Slurm、不管理 MPS，
不更改 CUDA_VISIBLE_DEVICES。读写源码仅使用实验目录；生产 src 完全不变。

```bash
cd /scratch/sfeng51/SMNC_proj
R=experiments/recovery_trajectories
python -m unittest discover -s "$R/tests" -v

export REF_LINEAR="$PWD/results/smnc_rep_0807_per_m_lambda"
export REF_NONLINEAR='/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_newv2_inter_output/no_order__mode=none__incmp=0__barrier=A__mu=0.3__muord=0__mucyc=0.1__lr=0.0002__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=20'

TRUST_PICKLE=1 bash "$R/run_server.sh" linear --dry-run
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --dry-run

# 单例：原始完整 cfg_used，非测试用短预算
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/linear/single_case \
  bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/nonlinear/single_case \
  bash "$R/run_server.sh" nonlinear --resume

# 核对 normalized 回放后，d60 / ER4,8 / m1..5：每类30次fit
TRUST_PICKLE=1 bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --resume
```

参考目录若移动，只改 REF_LINEAR / REF_NONLINEAR。本次未访问服务器确认其存在。
TRUST_PICKLE=1 只对自己的可信历史 .pt 使用；纯 tensor 文件可不加。
--resume 跳过完整成功并验证的 fit；中断后 --resume --retry-failed 归档旧记录并从原 seed 重跑，
不是阶段内断点续训。不要用新配置混入旧输出。

## 8. 在另一终端或工作会话计算，不抢训练 GPU

默认 CPU，仅分析 status=success 的完整 fit，跳过进行中的 fit，不读部分写入的快照。
两个进程必须使用不同写入目录。下面先用单例结果：

```bash
R=experiments/recovery_trajectories
python "$R/diagnose_recovery.py" \
  --out results/recovery_trajectories/linear/single_case \
  --analysis-out results/recovery_diagnostics/linear_single_v2 \
  --device cpu --threads 4 --snapshots stage_end --eval-mode auto \
  --max-rows 1024 --one-step --one-step-stages 2 4 --trust-pickle --resume

python "$R/diagnose_recovery.py" \
  --out results/recovery_trajectories/nonlinear/single_case \
  --analysis-out results/recovery_diagnostics/nonlinear_single_v2 \
  --device cpu --threads 4 --snapshots stage_end --eval-mode auto \
  --max-rows 1024 --jacobian --jacobian-rows 128 \
  --one-step --one-step-stages 2 4 --trust-pickle --resume
```

整批运行时，把 --out 改为对应 family 的 d60_er4_8，并用新的 --analysis-out。
--snapshots all 分析每个快照；首轮建议 stage_end。已有一个完成 fit 就能先分析，不必等整批。
相同命令重复执行 --resume 会验证缓存并计算新完成的 fit；没有自动轮询或常驻后台服务。
改变分析设置、评价数据、分析代码/数值环境时使用新的 analysis-out；不因此重训。
若工作会话无法访问服务器文件，需上传结果；仅有聊天上下文不能读取服务器 scratch。

## 9. 回传哪些结果，如何解释

| 文件 | 看什么 |
|---|---|
| 训练 paired.csv / trajectory_success.csv | 最终差异与真实恢复轨迹 |
| fit_structure.csv | 同一评价数据上，拟合与参数/Jacobian结构指标的对应 |
| extraction_gap.csv | 连续模型与实际移除输入后的输出支持的差异，比较相同边数 |
| stage_boundary_one_step.csv | 实际阶段初态下，三种原目标的一步局部作用 |
| cycle_diagnostics.csv | 环的辅助诊断，不取代 recovery 结果 |
| manifest.json / analysis_manifest.json / STATUS.json | 数据、源码、配置、完成情况和评价来源 |

详细模型、导出掩码及 Jacobian 在 records/ 下。保留以便具体边追踪，不只保留有利样本。
顺序：先确认原配置回放；看相近拟合水平的 AP/方向；再看同边预算的导出拟合差；最后
用同状态局部更新及完整轨迹核对机制。不把 loss 更低、gap 更小、环更少单独当成因果正确性。

## 10. 本轮交付状态

代码和测试已经在本地完成。GitHub读取正常，但本轮代码写入被平台拦截，未推送新提交；
当次核验 main 仍为 f175e134dc90e957e1d483b2ef79dbd121a3d26b。不要仅 git pull 就假定拿到本代码。
完整包与 full/upgrade 补丁用于用户审查后手动应用；没有自动覆盖或自动提交脚本。
本说明是交付时的状态，不声称仓库以后仍停在这个 commit。
