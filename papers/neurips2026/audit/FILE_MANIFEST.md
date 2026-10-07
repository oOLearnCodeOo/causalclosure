# revised 论文的完整编译依赖清单

唯一入口：`nips2026_merge_revised.tex`，在精简工程根目录编译。

本工程以本次 ZIP 内的 `NIPS2026/nips2026_merge_revised.tex` 为唯一正文来源。
原根目录 `main.tex` 只有示例标题和空 Introduction，不是当前论文，已删除。

## 数量

- 原 ZIP：434 个文件，19,890,517 bytes。
- 实际原工程依赖：42 个文件，1,284,095 bytes。
- 其中：主 TeX 1 个、附录/checklist TeX 5 个、结果表 TeX 2 个、样式 1 个、BibTeX 数据库 1 个、PDF 图 32 个。
- 未引用的原工程文件：392 个，18,605,899 bytes；逐项列于 `removed_files.txt`。
- 根目录 README/build.sh/.gitignore 和 audit/ 为本次新增的编译及审核辅助文件，不计入上述 42 个原工程依赖。

## 每个文件夹的全部依赖文件

```text
neurips2026_clean/
├── appendices/
│   ├── checklist.tex
│   ├── nips2026_appendix_dominant_cycle_snippet.tex
│   ├── nips2026_appendix_normalizer_class.tex
│   ├── nips_2026_appendix_cycle_probe.tex
│   └── nips_2026_appendix_cycle_weight_bounds.tex
├── images/
│   ├── c1a_exp/
│   │   └── c1a_long_cycle_prob_total.pdf
│   ├── c1a_multicycle_exp/
│   │   └── c1a_multilength_weak_total.pdf
│   ├── gradient_prob/
│   │   ├── dagma_field.pdf
│   │   └── newv2_multihop_noisyor_z_route_field.pdf
│   ├── linear_order/
│   │   └── by_er_across_d_mean_std/
│   │       ├── ER4_barrierA_main_shd_directed_edgewise_across_d.pdf
│   │       ├── ER5_barrierA_main_shd_directed_edgewise_across_d.pdf
│   │       ├── ER7_barrierA_main_shd_directed_edgewise_across_d.pdf
│   │       └── ER8_barrierA_main_shd_directed_edgewise_across_d.pdf
│   ├── plots_benchmark_linear/
│   │   ├── mean_std/
│   │   │   ├── ER2_main_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER2_topk_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER4_main_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER4_topk_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER5_main_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER5_topk_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER6_main_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER6_topk_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER7_main_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER7_topk_shd_directed_edgewise_mean_std.pdf
│   │   │   ├── ER8_main_shd_directed_edgewise_mean_std.pdf
│   │   │   └── ER8_topk_shd_directed_edgewise_mean_std.pdf
│   │   └── tables/
│   │       └── linear_table_compact_main_topk_bold.tex
│   └── plots_benchmark_nonlinear/
│       ├── mean_std/
│       │   ├── ER2_main_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER2_topk_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER4_main_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER4_topk_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER5_main_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER5_topk_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER6_main_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER6_topk_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER7_main_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER7_topk_shd_directed_edgewise_mean_std.pdf
│       │   ├── ER8_main_shd_directed_edgewise_mean_std.pdf
│       │   └── ER8_topk_shd_directed_edgewise_mean_std.pdf
│       └── tables/
│           └── nonlinear_table_compact_main_topk_bold.tex
├── example_paper.bib
├── neurips_2026.sty
└── nips2026_merge_revised.tex
```

## 文件与论文内容的对应

| 路径 | 用途 |
|---|---|
| `nips2026_merge_revised.tex` | 唯一主入口；正文、部分附录及对外引用 |
| `neurips_2026.sty` | 用户上传的 NeurIPS 2026 样式（原样保留） |
| `example_paper.bib` | 原完整参考文献数据库（原样保留） |
| `appendices/checklist.tex` | 末尾 checklist |
| `appendices/nips2026_appendix_dominant_cycle_snippet.tex` | Appendix B.3：dominant-cycle masking |
| `appendices/nips2026_appendix_normalizer_class.tex` | Appendix A：normalizer-class 形式化 |
| `appendices/nips_2026_appendix_cycle_probe.tex` | Appendix B.2：参考校准、单环、双环、continuation |
| `appendices/nips_2026_appendix_cycle_weight_bounds.tex` | Appendix C.7：充分 cycle-weight bounds 与证明 |

`images/plots_benchmark_linear/mean_std/` 和 nonlinear 的对应目录各含 12 个 PDF：
ER∈{2,4,5,6,7,8} × {main,topk} × `shd_directed_edgewise_mean_std`。
不保留同名 PNG、其他指标的 PDF 或绘图用 CSV；这些不是当前 TeX 的编译依赖。
CSV/旧图仍可从原始上传 ZIP 恢复，本清理包不作为完整实验复现仓库的替代。

32 个保留的 PDF、两个结果表 TeX、参考文献库和会议样式均与本次上传文件逐字节一致。
`used_files.csv` 给出全部原路径→新路径映射、字节数、SHA-256 和一致性状态。

## 新增的辅助文件

```text
README.md                  工程入口、编译说明和审核结论
build.sh                   在项目根目录执行 latexmk，自动处理 BibTeX 和重复编译
.gitignore                 排除编译产物和操作系统临时文件
audit/FILE_MANIFEST.md      本清单
audit/used_files.csv        逐文件映射与哈希
audit/removed_files.txt     未引用文件的原路径清单
audit/source_changes.patch 文本改动差异
audit/compile_report.md     实际编译结果、剩余排版提示与内容核对项
```
