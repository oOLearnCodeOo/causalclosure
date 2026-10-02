# 连续数据 Normalization：下一轮实验运行说明

已实现方案 1（共同预热后开启结构项）和方案 2（长短候选环与梯度匹配对照）。正式实验由你启动；无需助手持续监控。所有新代码在本目录，所有结果在 /scratch/sfeng51/SMNC_proj/CausalClosure/results 下。没有改动原核心求解器。

## 1. 在 server 上启动后台实验

在你已申请计算资源的 VS Code server 终端中执行：

~~~bash
cd /scratch/sfeng51/SMNC_proj/CausalClosure
conda activate uncertainty
bash experiments/normalization_followup/launch.sh 8
~~~

8 是并行进程数，每个进程使用一个计算线程。启动命令会立即返回，并打印 PID、结果目录和检查命令。每次启动都会创建一个新的结果目录，不覆盖旧实验。不要重复执行启动命令来检查进度，否则会启动另一轮实验。

nohup 允许进程在关闭终端连接后继续运行；如果当前计算节点属于 SLURM 作业，作业资源到期或被取消时实验仍会终止，nohup 不会延长 SLURM 时限。

## 2. 想检查时执行一次

~~~bash
cd /scratch/sfeng51/SMNC_proj/CausalClosure
bash experiments/normalization_followup/check.sh
~~~

默认检查最近一次由启动脚本创建的目录。若同时运行了多轮，请使用启动时打印的完整命令，显式指定那一轮目录：

~~~bash
bash experiments/normalization_followup/check.sh /scratch/sfeng51/SMNC_proj/CausalClosure/results/你的那轮目录
~~~

状态含义：

- RUNNING：状态文件记录的当前阶段；检查脚本也会在同一主机核对进程是否仍存在，避免误把中断后遗留的状态当成运行中。
- COMPLETE：全部步骤成功，且汇总和结果包已经生成后才写 DONE。
- COMPLETE_WITH_FAILURES：有验证候选失败，已有合格候选及完整的选定测试结果；失败信息也需一起分析。
- FAILED / INTERRUPTED：不能视为成功。状态中保留错误原因；不会对失败的选定测试进行不完整平均。

如果想看日志末尾：

~~~bash
run_dir=$(cat results/normalization_followup_latest.txt)
tail -n 80 "$run_dir/run.log"
~~~

不需要一直打开 tail，也没有自动监控或通知任务。

## 3. 完成后发给助手什么

检查脚本明确显示“已结束”后，发送该目录内的 send_to_assistant.tar.gz 即可。它包含配置、选参、汇总、逐种子结果、长短环恢复、梯度诊断、失败记录及代码快照；大型原始数据和拟合参数仍保留在 server 上，不放进小结果包。

如果不方便发送压缩包，先贴 REPORT.md、summary.csv 和 paired_intervals.csv。若失败，发送 STATUS.json 与 run.log 最后 80 行。

## 实验设置

正式配置：验证 3 个新种子，测试 8 个新种子；测试数据在验证配置锁定后才生成。允许闭包权重为 0，记录选参是否触及网格上界。第一组测试 8 个变量的链图/稀疏 DAG 与 0.4/0.1 两档强度；第二组为 28 个变量、4/8/16 节点链块的受限候选环机制诊断。第二组使用真实结构构造候选集合，不能直接解释为一般因果发现结果。

主要指标为独立测试有向 F1，辅以 AP、SHD、DAG 比例、塌缩率。保留基线、raw、normalized 和相应对照。延迟与渐进开启在本轮作为一个组合策略；动态范数匹配是梯度控制而非固定目标函数，所有对照均关闭基于目标值的提前停止。

详见 PROTOCOL.md。

## 可选：自己检查代码流程

以下为短自检，不是正式实验：

~~~bash
python -B experiments/normalization_followup/run.py --self-test
bash experiments/normalization_followup/launch.sh 2 --smoke
~~~

smoke 每次拟合只有 18 次名义更新，结果显式标记为流程测试，不用于科学结论。它也会更新“最近一次运行”指针；正式实验请保留启动时打印的目录。

结果目录还保留 data/、validation_warm/、validation/、test_warm/、test/、source/。每次拟合保存 fit.npz、trace.json 和 metrics.json，便于后续定位数值问题。脚本拒绝覆盖已有 manifest 的结果目录；中断后需要新目录重新运行，不会把旧的部分结果混入新实验。
