# 连续数据 Normalization 实验复现

工作目录：/scratch/sfeng51/SMNC_proj/CausalClosure；Python 环境：uncertainty。现有核心求解器保持不变，新增脚本在 experiments/normalization_continuous/。

已有结果重新分析（按顺序运行）：


default result root: results/normalization_continuous_20260928_v1

~~~bash
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/analyze_study.py --output results/normalization_continuous_20260928_v1
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/analyze_boundary.py
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/finish_report.py
~~~

主实验重新拟合时必须使用新的结果目录。以下入口按 PROTOCOL.md 固定的设计生成数据、锁定验证选择、进行独立测试和长训练检查；不会复用已有结果目录：

~~~bash
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/run_study.py --self-test
PYTHONDONTWRITEBYTECODE=1 python experiments/normalization_continuous/run_study.py --output results/normalization_continuous_replication --workers 24
~~~

边界扩展 check_boundary.py 和四次追加长训练 run_boundary_budget.py 绑定本次主结果路径，且拒绝覆盖已有结果目录；它们记录了本次验证驱动的补充流程，不是可任意重复写入现有输出的入口。请在新的实验设计中使用新的路径，并保持验证/测试隔离。

主分析：test_summary.csv、overall_paired_summary.csv、test_all_thresholds.csv、weak_signal_trend.csv、budget_comparison.csv、verification.json。
边界分析：同级 normalization_continuous_20260928_boundary 下的 extended_test_summary.csv、extended_overall_summary.csv、extended_budget_comparison.csv、边界检查.md。
最终解读：分析报告.md、研究解读.md；最终拟合计数与报告哈希：report_finalization.json。

主实验源代码快照和哈希、配置、种子、输入哈希、每次拟合的 A/W/G、迭代记录及运行状态均已保存。AP 同时受近零边权的相对排序影响，必须结合阈值 F1 和塌缩检查解读。
