# 小维度：普通 ER 恢复与候选长环实验

这份入口替代“先用 20 层数据、直接扩大到 200/400 维”的实验优先顺序。
它新增实验，不修改 `src` solver、既有参考回放入口、历史结果或 MPS 控制器。
主比较始终是相同 backbone 关闭/开启 SMNC；不要求 unnormalized 逐级改善。
Linear 使用 bounded WG，nonlinear 使用 induced-structure/no_cycle backbone，后者不是独立 WG 分解。

## 两个模式，不能混报

**`--mode er`：普通恢复实验。** 生成普通固定边数 ER 型随机 DAG，随机打乱节点编号；
`--er 2` 表示 `s0=2d`，不是连边概率。使用原 solver 的正常初始化和 `fit` 外循环。
真值不传给优化器，不提供顺序或父节点 mask。记录训练中的有效邻接环诊断，而非仅看最终 SHD。

**`--mode controlled`：人为构造候选状态的机制实验。** 数据始终由 DAG 生成。
候选初始化从真实参数/机制出发，额外加入错误回边 q。因此初始化使用了真值，
是特权初始化，不是端到端 benchmark，也不是从已有训练 checkpoint 恢复。
其目的在于同时检查回边下降和真边损伤，不能把接近零的 SHD 当作正常恢复成绩。

- `single`：一条 L-1 边的真路径，加一条错误回边，形成 L 环。
- `overlap`：两条相同长度的真路径共享前缀和终点；加入共同回边后形成两个重叠 L 环。
- `disjoint`：两条不相交的真路径，各加入一条相同强度的回边。需要 `d>=2L`。
- 不强制全图分层。非 motif 节点上另生成随机 DAG 背景，背景不连回 motif。
  不同 L/motif 的真边数及背景会变化，跨 L 不是固定所有统计性质的纯因果消融；
  同一 case 内的数据与初始参数严格相同，`edge_ratio` 在结果中记录，不将它笼统称为 ER2。
- 启动前验证每条 q 的最短环长度恰好为 L；计算使用有效邻接的 `cycle-threshold`。
  训练可产生新边，因此每个 checkpoint 再检查 q 是否进入更短的环。
  出现短环的轨迹不能称为纯长环动态。
- 所有非对角边可训练，不冻结真路径，也不传父节点/顺序 mask。Controlled 中仅禁止自输入。
  Linear 非活动边使用 G=1e-6、W=0 的小 gate 初始化，这本身是很强的初始化先验；
  nonlinear 非活动第一层组为零。两种参数化不同，不跨 family 比较梯度单位。

## 数据和训练协议

默认 d=32、L=4/8/16、q=0.4、n=2000、Gaussian 噪声标准差0.5。
真实线性边系数为随机正负0.7；nonlinear 使用与当前 decoder 宽度匹配的 sigmoid teacher，
其每个真实第一层组的范数为0.7。这不是旧的随机 MLP100 生成器或用户历史数据复现。
独立测试数据保存但不用于选系数/阈值。没有按测试数据标准化。

Controlled 调用原 solver 的单个 `minimize` 阶段：默认 mu=0.1、s=1、mu_cycle=0.1，
默认1500步、lr=3e-4。它检验局部优化动态，不冒充完整 DAGMA continuation。
ER 使用原 `fit` 外循环，默认5阶段，`--steps` 是**每阶段**步数。
Linear mu_init=10、lambda1=0.03；nonlinear mu_init=0.3、lambda_A_l1=1e-4、decoder L2=0.005。
外循环中 mu 和 mu_cycle 均乘0.1。所有配置写入逐次 `result.json`。

两组只有 `mu_cycle` 不同；数据哈希、实际初值哈希、其余配置全部检查。
不按测试 SHD 选 mu/阈值。`mu`/`mu-cycle` 可作预先规定的敏感性实验，需使用新输出目录。

## 数值后端

`--head source` 是主比较：调用当前 `src` 的实际 closure 后端。
在本次核对的源码中，linear 使用 stable_gemm，nonlinear 使用历史 clipped GEMM。
默认 backbone 和 head 都为float64，初始化默认全局float32，以保留原 nonlinear 初始化方式。
`--head-dtype float32` 是另一个需单独命名输出的精度条件。

`--head reference` 是显式的小维度 logsumexp 数值对照，只在实验子类中替换矩阵乘法。
它不是 unnormalized；gamma=1、最终 dyadic 尺度、其余配置不变。不修改生产文件。
该参考实现对不存在的路径屏蔽梯度，避免空路径 logsumexp 的 NaN；限制 d<=96。
source/reference 两组不能混在一起声称只改变 cycle 是否启用。

## 服务器命令

在仓库根目录及已申请的 GPU 计算节点运行。只依赖 NumPy、PyTorch 和标准库。
CUDA 不可用时会报错，不自动退到 CPU；不设置 GPU UUID、不启动 MPS、不提交 Slurm。

```bash
cd /scratch/sfeng51/SMNC_proj
git pull --ff-only

python -m unittest discover \
  -s experiments/long_cycle_study -p 'test_*.py' -v

# 受控实验：两种 family，单环+重叠环，各长度两个种子，共48次优化。
python experiments/long_cycle_study/run_study.py \
  --mode controlled --families linear nonlinear \
  --d 32 --lengths 4 8 16 --motifs single overlap \
  --q-strengths 0.4 --seeds 1 2 --n 2000 \
  --steps 1200 --log-every 100 \
  --head source --head-dtype float64 --device cuda \
  --out results/long_cycle_d32_source --resume

# 独立长环对照：12次优化，不把两条环当作两个独立数据重复。
python experiments/long_cycle_study/run_study.py \
  --mode controlled --d 32 --lengths 4 8 16 --motifs disjoint \
  --seeds 1 --n 2000 --steps 1200 --log-every 100 \
  --head source --device cuda \
  --out results/long_cycle_d32_disjoint --resume

# 普通 ER2：4份数据、8次 fit；5阶段，每阶段2000步。
python experiments/long_cycle_study/run_study.py \
  --mode er --families linear nonlinear --d 32 --er 2 \
  --seeds 1 2 --n 2000 --stages 5 --steps 2000 --log-every 500 \
  --head source --device cuda \
  --out results/er_d32_source --resume

# 显式数值对照：同一数据和初值，两种 family，共8次优化。
python experiments/long_cycle_study/run_study.py \
  --mode controlled --d 32 --lengths 8 16 --motifs single \
  --seeds 1 --n 2000 --steps 1200 --log-every 100 \
  --head reference --device cuda \
  --out results/long_cycle_d32_reference --resume
```

加 `--dry-run` 只核对配置/图规模并报告计划数量，不训练、不创建输出目录。
更长预算或更多种子必须用新的 `--out`。例如先固定 d=32/L，再用独立种子4/5/6；
之后才用 d=64/L=4/8/16/32 扩展。不需要重新执行旧的20层数据生成命令。

续跑只跳过当前协议下已完成且哈希/指标通过检查的结果；未完成 fit 从共同初值重跑，
不是 optimizer checkpoint 接续。不覆盖已完成的其他协议；改变代码、环境或参数会拒绝复用目录。
同一输出目录用文件锁避免并发写入。程序失败会保存 failure.json 并返回非零退出码。

## 输出如何解释

- `paired.csv`：同一 case 的 Backbone/SMNC 最终分数、q值、真路径保留率。
- `trace.json`：实际 source minimize 的各次尝试，保存采样时刻的SHD、q值、最短环、拟合损失。
  没有为了采样把训练切成许多重新初始化 Adam 的小段。Step0为更新前状态。
- `q_first_below_10pct`：首次**观测到**abs(q)<=初值10%的 checkpoint，精度受log-every限制；
  null表示在本预算的采样点没有达到，不是无限时间下不会达到。
- `shorter_cycle_seen`：q在0.01阈值的有效邻接中是否曾进入比指定L更短的环。
  不是SMNC软G的精确支持图。极小非零soft gates仍可能形成形式上的短路径。
- `cyclic_edge_shortest_lengths`：按每条边所在最短环长度统计的**边数**，不是独立环数，
  也不枚举所有长环；一条边同时处于短环/长环时会归入短环。
- `initial_gradients`：fit含显式L1、barrier、启用SMNC时的cycle项的初始方向导数。
  即使记录在backbone目录，cycle字段也是同一初值下**假设启用SMNC**的诊断，
  不是backbone真的用了cycle；实际系数见config.mu_cycle。该表不包含Adam的缩放和
  nonlinear优化器weight_decay，不能把三个数直接当成最终参数更新。
- `data.npz`、`initial_state.npz`、`final.npz`：真实数据、实际初值、最终完整参数和连续邻接。
  NPZ不依赖pickle。ER的teacher_for_data_only不是学习初始化。
- 固定恢复阈值默认0.3；SHD=FP+FN，方向翻转计两次；signed linear用abs(A)评价。
  q降到0.3以下不等于在更低阈值下消环，更不等于数学上的精确零。

独立重算（不训练）：

```bash
python experiments/long_cycle_study/audit_results.py \
  --root results/long_cycle_d32_source \
  --out results/long_cycle_d32_source/verification.csv
```

## 已验证范围

本次14项CPU单元/集成测试通过，含directed SHD、AP ties、初始最短环、短捷径识别、
空路径梯度、gradcheck、source observer与原fit输出逐位一致、resume及损坏/失败处理。
不是整个仓库的完整测试套件。实际CPU小实验结果单列在 PILOT_RESULTS_zh.md；CUDA未实测。
这些新实验是诊断工具，既不保证SMNC获胜，也不替代真实数据和完整预算评估。
