# Short + long cycle: same-weight optimization probe

入口：`experiments/probes/two_cycle_joint_smnc_probe.py`。

这个实验检查一套固定损失系数能否把同一张图中的两个环都断开，同时保留其余边。
它是 `experiments/probes/long_cycle_joint_smnc_probe.py` 中固定 `s` 优化实验的双环扩展，
不是参考梯度匹配实验，也不是从观测数据恢复结构的 benchmark。

## 默认设置

- 固定总维度 `d=64`，两个环互不相连，其他节点孤立。
- 短环长度 `4`；第二个环的长度依次为 `4,16,24,32`。`(4,4)` 是等长对照。
- 每个环的路径边初始 gate 为 `rho=0.8`，各自一条闭合回边为 `q=0.2`。
- 所有候选边的 logit 都独立参与优化；非候选边永久 mask 为零。
- 固定候选边 `W_f=1`，因此 `A=G`，没有幅值分支更新、数据拟合项、稀疏项或 order cues。
- `s=1`，fidelity 权重 `5`；raw 和 SMNC 的 cycle 权重**都为 `10`**。
- 默认 `SGD(lr=0.2)`，500 次更新；CPU、单线程、float64、exact soft max-plus。
- 只在评估时将 gate **严格小于** `0.1` 的边视为删除，等于阈值仍保留。

对每个长度组合分别跑三个目标，每次均重新从同一初始图开始：

```text
fidelity = 5/2 * sum_over_candidate_edges((G_e - G0_e)^2)
logdet   = -logdet(s*I - A*A) + d*log(s)

logdet_only: fidelity + logdet
raw:         fidelity + logdet + mu_cycle * mean_i softplus(U_final[i,i])
smnc:        fidelity + logdet + mu_cycle * mean_i softplus(U_final[i,i]/2^K)
```

其中 `*` 是元素乘积，`K=ceil(log2(d))`。默认 `K=6`、归一化分母 `64`。
外部对角 mean 的分母始终是总维度 `d`，包括孤立节点；fidelity 则是求和，不除以边数。
两种 head 调用 `src/differentiable_order_wg_newv2_debug.py` 的原有 closure、readout 和 cycle BCE，
不在新脚本中另写一套 closure。head logit clipping 关闭，避免饱和截断影响该诊断。

**没有**梯度配平、参考系数、`a * mu`、按环单独调权重、自动调参、continuation、
阈值后冻结/硬删边或去环成功后的提前停止。初始梯度只是附加诊断，不用于改变损失。
不预设 SMNC 一定成功；只去掉一个环就是没有完成整个去环任务。

## 运行

在仓库根目录：

```bash
python experiments/probes/two_cycle_joint_smnc_probe.py --dry-run

python experiments/probes/two_cycle_joint_smnc_probe.py \
  --out-dir results/two_cycle_joint_smnc
```

第一条检查全部初始目标与梯度、列出任务，但不训练、不写结果；第二条执行默认的 12 次优化并绘图。
不需要设置 `PYTHONPATH`，solver 默认从脚本相对位置查找，也可以显式指定 `--solver-file`。

只跑一个长短环组合：

```bash
python experiments/probes/two_cycle_joint_smnc_probe.py \
  --long-lengths 32 \
  --mu-cycle 10 \
  --out-dir results/two_cycle_L4_L32_mu10
```

`--mu-cycle 100` 会让 raw 和 SMNC **一起改为 100**，不会给它们设置不同系数。
`--device cuda` 启用 CUDA；本实验固定 float64，因此不支持 MPS。
`--no-plots` 可以在没有 matplotlib 的环境只输出数值结果。
可选 `--optimizer adam` 使用 `(beta1,beta2)=(0.99,0.999), eps=1e-8`；
这与默认 SGD 是不同协议，须单独报告，学习率仍由 `--lr` 显式控制。
`--smnc-matmul-backend stable_gemm` 也是可选诊断设置，不是默认 exact 协议。

输出目录非空时默认拒绝覆盖；重新运行应换一个 `--out-dir`，或明确指定 `--overwrite`。
覆盖会移除旧的完成标记及本脚本已知数值表，不删除其他用户文件；旧 plots 中其他长度的图可能仍保留，
因此不同配置建议使用不同目录。只有 `COMPLETED.json` 存在时，本次配置的所有运行才已完成。

## 结果字段

| 文件 | 内容 |
| --- | --- |
| `config.json` | 完整协议、K/分母、solver 和 runner 哈希、PyTorch 版本、可读取时的 Git HEAD |
| `optimization_summary.csv` | 每个长度组合/方法的最终结果与首次/持续去环步数 |
| `trajectories.csv` | step 0、每 `record_every` 步和最终步的损失、回边 gate、路径保留和剩余环数 |
| `initial_gradients.csv` | 两条 q-edge 对 logit 的 fidelity、log-det、closure 和完整目标初始梯度；不配平 |
| `final_edges.csv` | 每条候选边的零基节点编号、所属环、初始/最终 gate 和删除状态 |
| `plots/` | 每个组合分别输出短/长回边轨迹、剩余环数、短/长路径保留率，共 5 张 PNG |
| `COMPLETED.json` | 所有运行完成后写入的标记 |

主要判断：

- `remaining_cycles=0` / `dag_success=True`：两个环都已断开，不要求删的是 q-edge。
  脚本还对完整阈值图运行独立的拓扑排序检查，结果应与已知环计数一致。
- `selective_success=True`：两条 q-edge 都删除，其他路径边一条也没有额外删除。
- `short_path_retention`、`long_path_retention`：各环路径 gate 总量/初始总量；
  `0.97` 表示保留 97% 的 gate 强度，不是 97% 的边数。两环分开报告，防止长环掩盖短环损伤。
- `first_dag_success_step`：首次两个环都断开的步数。`stable_dag_success_from_step`：
  从该步到最终步一直无环；最终仍有环时为空。`selective_success` 和各环也有对应字段。
  这些事件每一步检查，与保存轨迹的采样间隔无关。

500 步结束仍有环只表示此固定预算和权重下未成功，不能等同于任何权重/预算下都无法去环。
不同目标的 loss 数值尺度不同，不应用最终 objective 的大小直接排列方法优劣。

## 测试与解释范围

```bash
python -m unittest discover -s experiments/probes/tests \
  -p 'test_two_cycle_joint_smnc_probe.py' -v
```

测试覆盖精确 mask、原始 gate/零 fidelity 梯度、固定总维度的尺度、同系数目标、
log-det 解析公式及梯度、双块域检查、两个后端一致性、有限差分、断环/选择性断环区别、
阈值边界、按环保留率、无提前停止/硬删除、最终步记录和 CLI 输出保护。
`SMNC_PROBE_SOLVER_FILE` 环境变量仅用于指定测试时的 solver 文件；默认测试直接读取仓库权威 solver。

注意：两个不相连的环在固定 `d,K` 下，目标可以分块分解。
这个版本检验**同一全局权重对不同长度是否同时有效**，不能解释为一个环抢走了另一个环的梯度。
`test_disconnected_block_gradients_equal_isolated_at_same_d` 对这一点作数值检查。
增加 `d` 会同时改变对角平均的分母和可能的最终尺度，因此默认 d=64 的数值不应直接当作
论文 Table 4 中 d=32 的重现。

代码基于审阅的仓库版本 `b71a14fb79a5a45cfb9d89c9cff009ea4a18ec5a`，
权威 solver 当时的 Git blob 为 `8ce878e1fb5fe36bec0464fa4449d3151436f458`。
开发环境的本地数值验证使用该版本被调用的 closure 方法的提取副本，并非完整仓库 checkout；
没有在 SOL/CUDA 环境执行，也没有改动或复制该提取副本到仓库。
上面的测试命令用于在完整仓库中再次进行接口与数值验证。
