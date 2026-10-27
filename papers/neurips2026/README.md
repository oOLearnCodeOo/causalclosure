# NeurIPS 2026 — revised manuscript (clean source project)

Sole main entry point: **`nips2026_merge_revised.tex`**, moved to the project root.
This follows the revised version in this upload's ZIP, which already includes the two-cycle ablation and the independent bound.

## Compiling

```bash
bash build.sh
```

Requires a TeX Live/MacTeX environment with the common LaTeX packages, BibTeX, and latexmk.
Output is `build/nips2026_merge_revised.pdf`. In Overleaf, select the revised file at the project root and pdfLaTeX.
Do not compile the old main.tex anymore; the old main.tex was just an empty template and has been removed.

## Contents

- The main file + 5 appendix/checklist subfiles;
- The user-provided conference style file and the original bibliography database;
- 32 PDF figures actually read via includegraphics;
- 2 full benchmark table TeX files actually read via input.

The original project had 434 files in total; 42 compile dependencies are kept, and 392 unreferenced files were removed.
The file names and the full per-folder listing are in [`audit/FILE_MANIFEST.md`](audit/FILE_MANIFEST.md).
The original paths, new paths, and hashes are in [`audit/used_files.csv`](audit/used_files.csv).
The names of the removed files are in [`audit/removed_files.txt`](audit/removed_files.txt).
The text changes are in [`audit/source_changes.patch`](audit/source_changes.patch).

## Audit status

The full compile produces a 55-page PDF, with zero undefined references/citations, zero missing files, and zero Overfull warnings; some non-fatal Underfull whitespace/line-break warnings remain.
Full results, along with items needing author verification — such as the pre-existing figure/text mismatch in Figures 4/9 and the body text still running to page 10 —
are in [`audit/compile_report.md`](audit/compile_report.md). These content issues were not rewritten on our own initiative.

This package is only the paper's compilation project; it is not a substitute for a complete experiment-reproduction repository. The original ZIP was not modified; it has not yet been pushed to GitHub.
