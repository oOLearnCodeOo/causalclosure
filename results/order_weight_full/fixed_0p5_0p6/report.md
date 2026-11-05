# μ_order=0.01：共同阈值0.5与0.6的保留结果

Baseline、Hard-only、Soft-only、Hard+Soft的最终矩阵分别共同使用0.5或0.6阈值。Raw和标准化分开；61个d/ER设置，每个5次重复。
Baseline和Hard-only不使用soft惩罚；Soft-only与Hard+Soft的μ_order=0.01。所有方法μ_init=0.3。

[合并Excel](comparison.xlsx) · [244行逐设置总表](summary.csv) · [4880条逐重复结果](runs.csv)

| 数据 | 输出阈值 | 明细表 | CSV |
|---|---:|---|---|
| raw | 0.5 | [全部d/ER](raw/t0p5/report.md) | [完整指标](raw/t0p5/results.csv) |
| raw | 0.6 | [全部d/ER](raw/t0p6/report.md) | [完整指标](raw/t0p6/results.csv) |
| standardize | 0.5 | [全部d/ER](standardize/t0p5/report.md) | [完整指标](standardize/t0p5/results.csv) |
| standardize | 0.6 | [全部d/ER](standardize/t0p6/report.md) | [完整指标](standardize/t0p6/results.csv) |

## F1提高且SHD降低的设置数

| 数据 | 阈值 | Soft vs Baseline | Hard+Soft vs Hard | Soft vs Hard |
|---|---:|---:|---:|---:|
| raw | 0.5 | 47/61 | 43/61 | 27/61 |
| raw | 0.6 | 53/61 | 50/61 | 32/61 |
| standardize | 0.5 | 49/61 | 47/61 | 11/61 |
| standardize | 0.6 | 53/61 | 56/61 | 16/61 |

0.6下加入soft的相对优势更普遍，但不意味着绝对恢复效果优于0.5。表格保留全部变好、持平和变差的设置。
这是使用真实图的探索性阈值比较，胜出数量不代表统计显著性或独立验证。

SHD采用FP+FN（反向边计两次）；F1和SHD在每次重复中计算，再按d/ER汇总。

本地保留的0.3参考：`results/order_weight_full/threshold_all/20261105_054757/fixed_0p3/`。
[矩阵重算核验](source_validation.json)
