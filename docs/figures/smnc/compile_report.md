# Compilation Check

Both standalone TikZ source files were each successfully compiled with pdfLaTeX. The generated PDFs were rendered via Poppler and reviewed page by page; the matrix and annotation examples were additionally checked with a standard-library script.

| Item | Version 01 | Version 02 |
|---|---:|---:|
| PDF page count | 1 | 1 |
| Embedded raster images | 0 | 0 |
| Overfull warnings | 0 | 0 |
| Underfull warnings | 0 | 0 |
| LaTeX Warnings | 0 | 0 |
| LaTeX errors | 0 | 0 |
| PNG (600 DPI) | 7643 × 4789 | 7643 × 5311 |

The text, math formulas, and geometric elements in the figures are all editable in TeX. The math fonts in the PDF are embedded normally by the local TeX package manager; no font files are bundled.

## Math example check

- Number of finite elements at budgets 1, 2, 4: 4, 8, 16.
- The four-node cycle has no finite diagonal terms at budgets 1 and 2; at budget 4, all four diagonal terms are finite.
- Q_C = 0.1024; U^(2)_vv = −2.278868566; S^cyc_vv = −0.569717142.
- verify_example.py checked this specific example at tau_c=0.1, 0.5, 1.0 respectively.

This is an independent compilation check of the figure files, not a check of page length or float placement after inserting them into the full paper.
