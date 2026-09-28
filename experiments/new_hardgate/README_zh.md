# new_hardgate：实际二值结构开关的 linear recovery 新变体

## 1. 这是什么，不是什么

这是独立的 **linear 实验变体**，命名为 `new_hardgate`，不覆盖现有方法。
新增 `src/new_hardgate_linear.py` 和本目录入口、测试、说明；原 linear/nonlinear solver、
历史回放、MPS 入口均不修改。输入原有连续观测数据 X，从正常初始化联合学习 M/Z；
不使用真图初始化、Order、人工回边、固定 W 修图或人为删边价格。

本版仅实现显式 bounded W/G 的 linear 情况，**不是 nonlinear 改造**，也不是旧 solver
的逐位等价优化器。二值门控的实现保证不等于恢复准确率保证，尚无完整预算性能结论。

## 2. 具体改动

旧 soft gate 前向：`A = W_f * P`。
新 hard gate 前向：

```
P = sigmoid(Z)
W_f = beta * tanh(M)
H_e ~ Bernoulli(P_e)
A_sample = W_f * H
```

对角严格屏蔽。每个 mask 是完整图的一次采样，共享于全部数据行；默认每次更新平均4份图。
默认使用 straight-through Binary-Concrete 梯度：

```
noise = log(u) - log(1-u)
soft = sigmoid((Z + noise) / relaxation_tau)
hard = 1[Z + noise >= 0]
H_ST = hard + (soft - stop_gradient(soft))
```

forward实际是0/1；backward用soft导数，**这是有偏估计**。
`relaxation_tau`改变梯度代理，不改变 Bernoulli 概率 `P=sigmoid(Z)`。
P仍输入SMNC，**不是对采样的H计算SMNC**。

### 精确保证与边界

- 在给定 `H_e=0` 的前向状态下，`W_f,e*H_e=0`；单独增大该边幅值不能恢复直接连接。
- P随后可以更新并重新打开连接；不是不可逆剪枝，也不是每次P变化都使二值图变化。
- 其他节点/路径仍可替代预测功能；不消除所有统计冗余或参数等价性。
- `H_e=1`不保证W非零或超过输出阈值。本版不加幅值下界，不强迫开启边必须很强。
- 旧式逐采样推论 `|W H|>=alpha => P>=alpha/beta`不成立：小概率也可能采到1。
- 最终结构开关 `H_hat=1[P>=kappa]`保证开启的导出边P>=kappa。
- 有限正则**不保证**所有采样图、H_hat或有效输出图都是DAG。程序报告is_dag，
  不静默执行去环后处理，不把完成训练标为收敛。

## 3. 数据项、barrier与closure作用在哪里

以训练样本均值中心化，Sigma=X.T@X/n，R(A)=0.5*tr((I-A).T Sigma (I-A))。
新目标为：

```
mu * [ E_H R(W_f*H) + lambda1 sum |W_f|*P
       + lambda_weight ||W_f||^2 + lambda_prob sum P ]
+ h_s(W_f*P) + mu_cycle*C_gamma(P)
```

ST使用真正二值样本的R均值。L1使用精确期望 `E|WH|=|W|P`。
额外幅值正则和概率稀疏正则默认都为0，不偷偷增加新惩罚。
**log-det barrier保留在确定性均值邻接W_f*P上，不在随机A_sample上**，避免混入随机定义域拒绝。
这是本新协议的明确选择，不能据此保证每个随机图都无环。

SMNC复用原代码的soft max-plus递推，K=ceil(log2 d)、final-scale、tau=.1：

| variant | 区别 |
|---|---|
| no_cycle | 关闭mu_cycle，保留数据项和barrier |
| raw | 对同一个raw closure使用gamma=0 |
| normalized | 使用gamma=1，最终尺度除以2^K |

raw/normalized使用同一温度、mask、backend和readout。默认head=float64、无logit clipping，
backend=stable_gemm。exact是小维度对照，新实验子类仅为无路径的logsumexp backward使用安全
sentinel，数学递推不变；生产源码不修改。任何数值或性能结论仍需要实际检查。

### 可选：精确Bernoulli期望

对独立edgewise Bernoulli、线性平方损失，有：

```
E_H R(W H) = R(W P) + 0.5 sum_ij Sigma_ii W_ij^2 P_ij(1-P_ij)
```

`--fit-estimator exact_bernoulli`计算这个完整期望及其梯度，无MC方差和ST偏差。
**不能省略第二项**：这不是旧soft-product目标。已在2节点上与全部mask加权枚举和梯度核对。
默认仍用st_bernoulli。两种估计器必须使用不同输出目录，不能混入同一比较。

## 4. 新训练协议与对照

默认T=5，每阶段10000次接受的更新，lr=3e-4，Adam=(.99,.999)，beta=5，P初始=.1，M初始=0；
mu=10每阶段乘.1，mu_cycle=.1每阶段乘.1；s=(1,.9,.8,.7,.6)；L1=.03；
概率阈值.5，权重阈值.3，mc_samples=4。训练用全部X，不切片、不标准化。

每阶段重建Adam，不用噪声objective作提前停止。拟议更新离开均值邻接的logdet定义域时，
恢复参数与Adam状态、保留相同mask、减小lr后重试，不通过重采样mask避开拒绝。
新阶段必要时上调s并记录requested/actual；非有限数值或回退耗尽会明确失败。

`--gate-modes soft hard`运行同一新优化器下的 **soft/hard × no_cycle/raw/normalized** 六组。
soft control只把数据项改回R(WP)，适合分离门控设计与normalization的作用，
但**不冒称与旧solver配置、初始化、提前停止及结果逐位相同**。
`--config`可设置NewHardGateConfig字段；不接受旧cfg_used未知字段或隐含回放。

## 5. Server运行

在已申请GPU的计算节点、原Python环境、仓库根目录执行。依赖Python>=3.10、NumPy、PyTorch。
下面DATA沿用之前的线性数据位置，本次未访问服务器确认；目录移动只改DATA。

```bash
cd /scratch/sfeng51/SMNC_proj
git pull --ff-only
python -m unittest discover -s experiments/new_hardgate/tests -v

DATA='/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear'
R='experiments/new_hardgate/run_new_hardgate.py'
```

先预检一个已有d30/ER4/m1，读取数据但不训练、不创建输出：

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes hard \
  --device cuda --threads 4 --trust-pickle --dry-run
```

新hard门控三组完整运行：

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes hard \
  --device cuda --threads 4 --trust-pickle --resume
```

六组门控对照，使用单独目录：

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/soft_hard_d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes soft hard \
  --device cuda --threads 4 --trust-pickle --resume
```

精确Bernoulli期望对照，不是soft目标：

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/exact_d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes hard --fit-estimator exact_bernoulli \
  --device cuda --threads 4 --trust-pickle --resume
```

--seeds是数据m编号；训练seed由base+10000*d+100*ER+m确定并写入manifest。
--trust-pickle只用于自有可信的旧NumPy/pickle .pt；纯tensor可省略。
所有请求组合必须存在，重复、缺失、实际边数或图不符均报错。
文件名沿用d=..._s0=..._m=....pt，内容必须X/W_true，可选X_test。Order字段不传入模型。

程序不申请Slurm、不建立MPS、不改变CUDA_VISIBLE_DEVICES，不创建后台worker。
使用当前GPU分配或显式--device cpu。不要把gauss_nonlinear传入本入口称为nonlinear改造。

## 6. 输出与续跑

- summary.csv：各组gate图和effective图各自的SHD/F1/TP/FP/FN/edges/is_dag；概率AP、
  均值幅值AP及耗时。不同图定义不混成一个SHD列。
- H=1[P>=.5]是结构开关；A_hard=Wf*H是确定性硬导出；A_mean=Wf*P是均值图。
- A_model：hard模式使用A_hard，soft使用A_mean；A_effective是再按|A_model|>=.3筛选。
  软硬导出规则不同，比较时结合H、A_mean及AP，不只看一个阈值。
- trace.json和snapshots/：各阶段起终点与每1000步保存M/Z/Wf/P/H/A及均值拟合、精确
  期望拟合、硬导出拟合、s/lr。阶段内变化不会被最终分数替代。
- initial.npz、final.npz、metrics.json、manifest.json：实际初值、最终状态、配置及哈希。
- 汇总会重新由W/P构造导出图和有效图，核对指标、文件哈希、配对初值。
- --resume仅跳过完整验证的fit，不恢复中间Adam。失败/中断时用原命令加
  --resume --retry-failed，归档旧目录并从原seed重新训练。
- 改数据选择/配置/估计器/记录频率/设备/源文件要新目录，拒绝混合协议或覆盖损坏成功结果。

**当前只有代码与数学单元测试，不宣称SHD提高、比旧模型更快或完整消除所有补偿。**
二值采样/有偏梯度/概率阈值会引入新问题，先跑单例再扩大，保留所有种子和负结果。

## 7. 参考与验证

ST技术参见PyTorch官方说明：
https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gumbel_softmax.html
本代码为二元logistic形式，用独立generator避免改变全局随机状态。
Bernoulli mask与连续mask补偿背景可参考DCDI（arXiv:2007.01754）；
本实现的logdet+SMNC组合是新的实验，不是DCDI复现。验证详情见VALIDATION.md。
