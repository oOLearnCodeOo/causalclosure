# SMNC：两版可编辑 TikZ 总览图

## 文件与版本

- `smnc_01_motivation_pipeline.tex` / `.pdf`：对应较早的完整图。保留动机 A、五步计算链 B、指数域解释 C、raw 旁路及简短模型背景 D。
- `smnc_02_full_model_integration.tex` / `.pdf`：对应后一张完整图。A–C 保持相同内容，D 展开为共享 G 的两条分支，分别连接有效邻接上的数据拟合/稀疏/log-det 与 closure 侧的 cycle/可选 relation 监督。
- `*_600dpi.png`：600 DPI 的栅格导出，用于 GitHub、预览或海报排版。
- `build.sh`：编译两份 TeX；不依赖 Python。
- `figure_insertion.tex`：引用编译后 PDF 的示例及两份 caption 草稿。没有自动插入你的论文。
- `verify_example.py`：只用 Python 标准库，检查四节点环的支撑和标注数值。
- `compile_report.md`：交付前的编译与内容检查记录。

两个 TeX **各自独立、完整**，不需要第三个公共样式文件，也不依赖任何 PNG/JPG。文字、公式、箭头、节点、矩阵和背景全部由 TeX/TikZ 生成。没有打包字体文件；字体宏包由 TeX 发行版提供。

## 编译

TeX Live 或 MiKTeX 需要安装常见包：`standalone`, `tikz`/PGF, `newtxtext`, `newtxmath`, `amsmath`, `amssymb`, `anyfontsize`。

```bash
bash build.sh
```

或者单独编译：

```bash
pdflatex -interaction=nonstopmode -halt-on-error smnc_01_motivation_pipeline.tex
pdflatex -interaction=nonstopmode -halt-on-error smnc_02_full_model_integration.tex
```

在 Overleaf 中分别把所需 `.tex` 设为主文件，用 pdfLaTeX 编译。
不要把含 `\documentclass` 的 standalone 源文件直接 `\input` 到已有论文中；正常做法是独立编译，再用 `\includegraphics` 引用生成的矢量 PDF。

可重新导出 PNG（需 Poppler）：

```bash
pdftoppm -png -r 600 -singlefile smnc_01_motivation_pipeline.pdf smnc_01_motivation_pipeline_600dpi
pdftoppm -png -r 600 -singlefile smnc_02_full_model_integration.pdf smnc_02_full_model_integration_600dpi
```

## 编辑方法

源码按 A / B / C / D 四个区段注释。色彩在 `\definecolor` 中集中定义；位置用 cm 坐标表示，y 朝下；字号由 `\ff{字号}{行距}` 设置。
`\Panel` 控制面板；`\ClosureGrid` 根据四节点有向环的长度预算画支撑示意。

修改了环的节点数、方向或 gate 后，需要同步修改矩阵、支撑 glyph、预算和数值标注。不能只改图上的边权而保留旧矩阵。

## 与生成图相比，明确进行了以下修正

这些文件保留原图的分区、颜色层次与内容组织，但不是逐像素复制：

1. **修正矩阵支撑。** 四节点环的 U^(0)、U^(1) 不含有限对角项；到 U^(2)（长度预算 4）才有自可达。分别有 4、8、16 个有限元素。所有矩阵始终为 4×4。
2. **不把颜色当数值热图。** 图中灰色表示缺失路径、蓝色表示有限非对角分数、红色表示有限自可达。归一化前后支撑相同；颜色不表示大小，避免读者从示意配色推断不存在的数值。
3. **区分 Boolean 与 soft 运算。** A 中的 OR/AND 公式明确标成 Boolean；B 才是连续 soft max-plus 的实际递推。有限温度下保留重复展开贡献，不声称 soft 递推完全消除计数。
4. **保留温度幂。** 指数域初态是 H^(0)=G-hat=G^{∘(1/tau_c)}，不是无条件等于 G。指数和对数均逐元素进行；H 的平方是普通矩阵乘法。
5. **明确 raw 是替代方案。** raw 旁路从 U^(K) 引出，绕过 normalization；不与 SMNC 的 cycle loss 叠加。
6. **修正全模型连接（版本 02）。** Z 经 sigmoid 得到同一个共享 G，再分别形成 A 和 closure。原生成图由 Data X 同时分叉的画法可能误导为 X→G encoder；此处改为与当前显式 gate 参数化一致的参数依赖图。X 只接入数据拟合项。
7. **保留可选关系监督的限定。** cycle 使用 final-scale readout；可选 relation cues 可选用各自的尺度集合，因此 D 写成复数 readouts，而不暗示所有 relation 项一定使用相同的 S^cyc。
8. 不内嵌 Figure 2 编号或长 caption。正式编号由论文 LaTeX 自动生成。

矩阵里的 log 值仅按三位小数显示。四节点例子满足 Q_C=0.8^3×0.2=0.1024，U^(2)_vv=log Q_C≈−2.279，S^cyc_vv=U^(2)_vv/4≈−0.570。该例子用于说明计算，不表示该四边环一定能在某个固定优化协议下断开。

## 用于论文还是 GitHub / poster？

这是**两个完整讲解版本**，而不是建议同时放进论文的两张方法图。

- **GitHub 项目总览 / 网页 / 报告：** 优先用版本 02。它能独立交代问题、计算以及与数据拟合的连接。
- **Poster：** 优先用版本 02，并按 poster 的展示宽度放大；可将 A、B、C、D 分拆为模块，以保持现场可读性。
- **论文附录：** 版本 01 可作为独立的计算示例。即使是矢量 PDF，缩到普通正文宽度后字仍可能过小；按最终印刷尺寸检查。
- **论文正文：** 建议另做一个短版本，以 B 的计算主线和简短 D 连接为主。A 压缩成一句说明，C 的 H 展开留在证明附近，避免正文方法图重复推导。

两张图都基于对话中的原图及论文定义重新排版。没有对用户现有论文工程进行修改，没有替换原有图片，也没有推送 GitHub。
