# 工作会话交接：连续数据 recovery 的 normalization 机制

目标：同一观测 X、同一正常初始化、原完整拟合目标，联合训练全部参数，比对 decomp / unnormalized / normalized。
不要再做人工环、植入回边、冻结W、手工修改代价，也不要把实验改成新的回归函数竞赛。
主比较 decomp-normalized，raw仅归因，不要求三者递进。Nonlinear no_cycle不是独立WG。Order不在本轮。

代码目录 experiments/recovery_trajectories。训练按原逐样本 cfg_used，不用本地单测的小预算。
源与测试边界见 VALIDATION.md；指标定义及运行命令见 METRICS_zh.md。
本轮未成功 push（平台写入拦截）；用户需先应用交付补丁。不要说只 git pull 即可拿到代码。

先核对 normalized 回放与旧结果；旧linear历史比较有配置混杂，不能冒充严格配对。
三组新fit的数据、cfg干预及实际初值必须匹配；失败/缺失不得给空图分数。

分析顺序：
1. trajectory_success.csv / fit_structure.csv：相近拟合水平的 directed/skeleton AP、方向分数、TP/FP/FN。
2. extraction_gap.csv：实际关闭输入后的 extraction_mse/fit_delta；同边预算比较，自输入影响单列。
3. stage_boundary_one_step.csv：从decomp实际阶段2/4开始状态，各调用原minimize一步（原来就新建Adam）。
   不声称是阶段内动量重放，不是新的独立恢复重复；原X和全部参数参与更新，图标签仅离线评价。
4. Nonlinear Jacobian是局部函数依赖，不是干预/总效应。环指标只是解释recovery变化。

评价：auto无X_test时明确标为train_diagnostic_NOT_heldout，不把训练子样本称测试集。
外部evaluation map绑定训练X哈希，同变量顺序/单位；不改变原训练预处理。

并行：另一CPU终端运行diagnose_recovery.py --resume，只读成功fit，写独立analysis-out，
重复执行处理新完成任务。不是自动后台服务。无服务器文件访问时请求上传结果，不凭空声称已计算。

需要结果：训练manifest/paired/trajectory/cycle/status；分析fit_structure/extraction_gap/
stage_boundary_one_step/STATUS和analysis_manifest。正、负、零差异都保留，不只挑有利seed。
更少环/更小gap/更低拟合误差均不能单独证明正确结构，需与AP/方向/SHD和参数轨迹一起解释。
