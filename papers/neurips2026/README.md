# NeurIPS 2026 revised manuscript

The main entry point is **`nips2026_merge_revised.tex`** at this directory's root.
This directory contains the complete revised source project, including the
appendices, figure assets, table inputs, and the supplied figure-generation
scripts and supporting data.

## Build

```bash
bash build.sh
```

Use a TeX Live/MacTeX installation with pdfLaTeX, BibTeX, latexmk, and the
packages requested in the main preamble. The output is
`build/nips2026_merge_revised.pdf`. In Overleaf, select
`nips2026_merge_revised.tex` as the main document and use pdfLaTeX.

## Current revision

- Table 11 restores the nonlinear soft-supervision ablation (originally
  Table 12, before removal of the Sachs supplementary table). It compares
  No cues, Hard-only, Soft-only, and Hard+Soft at shared output thresholds
  `0.3` and `0.5`, under unstandardized and standardized inputs.
- Appendix D.4 retains three short paragraphs covering the four variants,
  essential settings, and main recovery trends. The main text and checklist
  explicitly reference the restored table. Table 11 follows these paragraphs
  on the same page, using local fixed placement without changing its font size.
- The ablation covers `d=100`, six ER densities, and five matched datasets
  per setting. The thresholds are applied to the same trained matrices.
  Its No cues control uses the shared ablation protocol; the main cue-free
  benchmark uses a separate protocol. Repeated metric definitions,
  implementation parameter names, and improvement-count aggregation are omitted.
- Oracle cue provenance and ground-truth-guided exploratory selection remain
  explicit. The restored table's numerical cells and bold markings are
  unchanged from commit `722412aa`.
- The Sachs 22-cue supplementary comparison and the table counting improving
  settings remain omitted. The Sachs ablation table retains the 12-cue
  comparison, and archived experimental records remain unchanged.
- The unused `images/tables_nonlinear_soft_full_results.tex` retains the
  archived 61-setting results; it is not included in the manuscript.

The experiment records used for these revisions are pinned to
[`9edcde1`](https://github.com/oOLearnCodeOo/causalclosure/commit/9edcde1babedd990c4cd66cbe11d3a9f465c21b9).
The nonlinear threshold records are under
[`results/order_weight_full`](../../results/order_weight_full).

## Project layout

- `nips2026_merge_revised.tex`: manuscript entry point.
- `appendices/`: appendix and checklist source files.
- `images/`: figure PDFs and LaTeX table inputs.
- `figure_src/`: supplied plotting/probe scripts and supporting data.
- `example_paper.bib` and `neurips_2026.sty`: bibliography and conference style.
- `build.sh`: compilation command.

The synchronized project contains 117 tracked files. Local compilation produced
a 40-page PDF with 11 tables: Appendix D.4 and Table 11 share page 32,
and the checklist starts on page 33. There are no undefined
references or citations, duplicate labels, or overfull-box warnings. The
affected main-text, appendix, table, and checklist pages were visually checked.
All 192 metric cells and 49 bold markings in the restored table are unchanged.

The existing `audit/` files document an earlier cleanup and compilation
snapshot. Their file counts and page counts are historical, not a manifest of
the current revision.
