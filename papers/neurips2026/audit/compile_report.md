# 完整工程编译与清理报告

## 基准和范围

仅以本次上传的 `Causal_with_Differential_Ordering.zip` 中
`NIPS2026/nips2026_merge_revised.tex` 为论文入口。
本次整理是文件依赖及编译清理，不替换为此前主文件，不改写实验数据、公式结论或图中文字。
未使用 GitHub 写入工具，尚未推送远端。

## 目录变化

将原 NIPS2026/ 内主入口、样式和参考文献库移到项目根目录；
5 个被调用的 TeX 子文件统一放到 appendices/；
图片及生成表格在 images/ 下保留原子目录和文件名。
本次以静态引用遍历和实际 pdfTeX `-recorder` 的 .fls 记录交叉核对，
BibTeX 数据库另外通过 .blg 日志核实。
42 个保留原文件全部在编译中实际使用，没有依赖被删除的原工程文件。

## 已解决的技术问题（不改变论文数值或理论）

1. 原上传包从 NIPS2026/ 编译时会在
   `\input{NIPS2026/nips_2026_appendix_cycle_probe.tex}` 处报找不到文件；
   同样的重复目录前缀也出现在 bounds 的 input 中。
   现统一以新工程根目录为工作目录，引用 appendices/ 和 images/。
2. 两个完整 benchmark 表已经提供，将 `\IfFileExists` 的 sandbox placeholder 分支
   改为直接 `\input`。今后缺表会明确报错，不会生成一份静默省略结果表的 PDF。
3. 一个含 A、M,Z 数学记号的 subsection 增加 `\texorpdfstring` 书签文字，
   消除两条 hyperref PDF-string 警告；可见标题内容未改。
4. Sachs 的 E17 边列表中一行的 5 处 `\;` 改为 `\,`，消除 1.95pt 公式超宽。
   边集合、公式含义、行数均未改变。
5. cycle-probe 子文件中仅将一条注释里的 bounds 路径改到 appendices/。

除主入口和上述一条注释所属文件外，其余 40 个保留文件逐字节与上传文件一致。
两项版式修正前后的 55 页 PDF，忽略空白后逐页提取文字相同。

## 完整编译结果

- 工具：pdfLaTeX / pdfTeX 1.40.26（TeX Live 2025/dev/Debian）、BibTeX 0.99d、latexmk 4.86。
- 使用上传包内的 neurips_2026.sty 和 example_paper.bib；未下载或替换模板、图片或参考文献条目。
- 使用 plainnat.bst 系统样式；实际生成参考文献 50 条。
- 完整 latexmk 构建返回码 0，生成 55 页 PDF。
- 另将交付 ZIP 解压到全新的隔离目录，从零运行 `bash build.sh` 再次成功；
  记录验证只读取 42 个保留的原工程依赖和系统 TeX 文件，没有依赖旧工作目录。
- 致命 TeX/BibTeX 错误：0。
- 文件缺失：0。
- 未解析引用/参考文献：0。
- 重复 label：0。
- Overfull 排版超宽：0。
- hyperref PDF-string 警告：0。
- 仍有 Underfull 提示：21 条（hbox 5 条、vbox 16 条），主要为原有英文/URL 断行和图表页留白；
  它们不是编译错误，不表示文字被截断。没有用 hbadness/vbadness 等设置隐藏这些提示。
- 已渲染全篇页缩略图，并放大检查正文图、B.2 四个表、B.3 图、C.7 命题证明和 Sachs 边列表；
  关键页面另用 Poppler/pdftoppm 复核渲染。
- 本次检查是构建完整性和可见版式检查，不等于全文数学/实验结论已全部审定。

## 不属于编译错误、需要作者核对的原有问题（本次未擅自修改）

1. 第 20 页 Figure 4：图内标题的第二个环为 L2=7,8,9，
   但 B.3 正文和 caption 写 L2∈{4,8,12}。需要回查原始实验/作图设置后确定修订哪一侧。
2. 第 48 页 Figure 9：4 个图内标题依次为 ER=4,5,7,8，
   TeX 子图 caption 依次写 ER=2,4,6,7；图例展示 p-node=0.3、0.9，
   而 caption 写 p_node∈{0.3,0.6,0.9}。保留了上传图和文字，未推断新的实验设置。
3. 参考文献从第 11 页开始；Sachs 表及正文说明仍在第 10 页。
   本次没有重新压缩正文页数，也没有调整章节范围来改变页数统计。

## 位置核对

- Appendix B.2 从第 16 页开始，主要实验表在第 18--19 页。
- Table 3 / 4 / 5：参考梯度 / 单环 / 新双环；均在第 18 页。
- Table 6：原 continuation 表，自动后移到第 19 页。
- Appendix C.7：充分权重界，位于第 25--26 页。
- 线性/非线性完整数值表已实际载入，没有 sandbox Placeholder 段落。

## 编译方法

在包含 `nips2026_merge_revised.tex` 的工程根目录执行：

```bash
bash build.sh
```

结果输出：`build/nips2026_merge_revised.pdf`。
Overleaf 中以根目录 `nips2026_merge_revised.tex` 为 Main document，编译器选择 pdfLaTeX。
源文件压缩包不包含 aux/bbl/log/fdb_latexmk 等临时编译产物；编译 PDF 单独交付。

## 数据保留范围

392 个未被该入口使用的原文件从解压工作目录中删除；原始上传 ZIP 保留。
这里删除的 CSV、旧图和旧稿不是论文编译依赖，但可能有实验溯源价值；
不能将本精简包当作完整实验结果/代码归档。远端仓库和其他已有项目数据未删除。
