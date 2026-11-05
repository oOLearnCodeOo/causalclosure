# μ_order=0.01：共同阈值0.3的保留结果

Baseline、Hard-only、Soft-only、Hard+Soft的最终矩阵分别共同使用0.3阈值。Raw和标准化分开；61个d/ER设置，每个5次重复。
Baseline和Hard-only不使用soft惩罚；Soft-only与Hard+Soft的μ_order=0.01。所有方法μ_init=0.3。

[合并Excel](comparison.xlsx) · [122行逐设置总表](summary.csv) · [2440条逐重复结果](runs.csv)

| 数据 | 输出阈值 | 明细表 | CSV |
|---|---:|---|---|
| raw | 0.3 | [全部d/ER](raw/t0p3/report.md) | [完整指标](raw/t0p3/results.csv) |
| standardize | 0.3 | [全部d/ER](standardize/t0p3/report.md) | [完整指标](standardize/t0p3/results.csv) |

## F1提高且SHD降低的设置数

| 数据 | 阈值 | Soft vs Baseline | Hard+Soft vs Hard | Soft vs Hard |
|---|---:|---:|---:|---:|
| raw | 0.3 | 17/61 | 19/61 | 5/61 |
| standardize | 0.3 | 42/61 | 36/61 | 10/61 |

表格保留全部变好、持平和变差的设置。阈值之间的相对优势变化不等于绝对恢复效果改善。
这是使用真实图的探索性阈值比较，胜出数量不代表统计显著性或独立验证。

SHD采用FP+FN（反向边计两次）；F1和SHD在每次重复中计算，再按d/ER汇总。

本地保留的0.3参考：`results/order_weight_full/threshold_all/20261105_054757/fixed_0p3/`。
本地源矩阵核验：`results/order_weight_full/threshold_compare/20261105_105717/validation.json`。
