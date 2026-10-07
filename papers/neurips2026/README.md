# NeurIPS 2026 — revised manuscript (clean source project)

唯一主入口：**`nips2026_merge_revised.tex`**，已移至项目根目录。
以本次上传 ZIP 内的 revised 版本为准，已包含双环消融与独立 bound。

## 编译

```bash
bash build.sh
```

需要包含常见 LaTeX 宏包、BibTeX、latexmk 的 TeX Live/MacTeX 环境。
输出为 `build/nips2026_merge_revised.pdf`。Overleaf 选择根目录的 revised 文件和 pdfLaTeX。
不要再编译旧的 main.tex；旧 main.tex 只是空模板，已移除。

## 内容

- 主文件 + 5 个附录/checklist 子文件；
- 用户提供的会议样式和原参考文献库；
- 32 个实际被 includegraphics 读取的 PDF 图；
- 2 个实际被 input 读取的完整 benchmark 表 TeX。

原工程共 434 个文件；保留 42 个编译依赖，清除 392 个未引用文件。
文件名和每个文件夹的完整清单见 [`audit/FILE_MANIFEST.md`](audit/FILE_MANIFEST.md)。
原路径与新路径、哈希见 [`audit/used_files.csv`](audit/used_files.csv)。
删去的文件名见 [`audit/removed_files.txt`](audit/removed_files.txt)。
文本改动见 [`audit/source_changes.patch`](audit/source_changes.patch)。

## 审核状态

完整编译生成 55 页 PDF，未定义引用/文献、缺文件和 Overfull 均为零；仍有非致命 Underfull 留白/断行提示。
详细结果以及 Figure 4/9 原有图文不一致、正文仍延至第 10 页等待作者核对项，
见 [`audit/compile_report.md`](audit/compile_report.md)。这些内容性问题没有被擅自改写。

本包仅为论文编译工程，不代替完整实验复现仓库。原 ZIP 未修改；尚未推送 GitHub。
