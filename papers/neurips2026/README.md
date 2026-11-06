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

- The nonlinear cue-ablation table (originally Table 12, renumbered Table 11
  in the preceding revision) is removed. Appendix D.4 retains a concise
  explanation of No cues, Hard-only, Soft-only, and Hard+Soft, the essential
  settings, and the main recovery trends.
- The nonlinear ablation summary covers `d=100`, six ER densities, five matched
  datasets per setting, and unstandardized and standardized inputs. Shared
  output thresholds `0.3` and `0.5` are applied to the same trained matrices.
  The earlier 61-setting summary and `d=60` weight-selection pilot are not
  part of this manuscript summary. Repeated metric definitions, implementation
  parameter names, and improvement-count aggregation are omitted.
- Oracle cue provenance and ground-truth-guided exploratory selection remain
  explicit. Cross-references in the checklist and the unused full-results
  table source are updated; the underlying experimental values are unchanged.
- The supplementary Sachs 22-cue oracle comparison is removed from the manuscript.
  The Sachs ablation table retains the 12-cue comparison; archived experiment
  records remain unchanged.
- The unused `images/tables_nonlinear_soft_full_results.tex` remains an archived
  61-setting table source; it is not included in the manuscript.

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

The synchronized project contains 116 tracked files. Local compilation produced
a 40-page PDF with 10 tables, Appendix D.4 on page 32, and the checklist starting
on page 33. There are no undefined references or citations, duplicate labels,
or overfull-box warnings. The affected main-text, appendix, and checklist pages
were visually checked. Neither nonlinear table source is included in the
compiled manuscript; the archived full-results values remain unchanged.

The existing `audit/` files document an earlier cleanup and compilation
snapshot. Their file counts and page counts are historical, not a manifest of
the current revision.
