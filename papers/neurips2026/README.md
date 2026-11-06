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

- Table 11 reports the nonlinear soft-supervision ablation at `d=100` for
  shared output thresholds `0.3` and `0.5`, separately for unstandardized and
  standardized inputs. It compares No cues, Hard-only, Soft-only, and Hard+Soft.
  Entries are means and sample standard deviations over five matched datasets.
- The `0.6` threshold is omitted from the paper's table. The former Table 13
  that counted improving settings, together with its discussion, is removed.
- The main text, Appendix D.4, Limitations, and checklist use the same
  two-threshold scope. The two thresholds are applied to the same trained
  matrices; they are not separate training runs.
- Appendix D.4 is condensed around the hard/soft distinction, the shared
  evaluation protocol, and the main recovery trends. Oracle cue provenance and
  ground-truth-guided exploratory selection remain explicit.
- The supplementary Sachs 22-cue oracle comparison is removed from the manuscript.
  The Sachs ablation table retains the 12-cue comparison; archived experiment
  records remain unchanged.
- Standalone table inputs are stored in `images/`, including
  `tables_nonlinear_soft_ablation.tex` and `tables_sachs_ablation.tex`.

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

The synchronized project contains 117 tracked files. Local compilation of this
revision produced a 41-page PDF, with Appendix D.4 on page 32 and Table 11 on
page 33, no undefined references or citations, no duplicate labels, and no
overfull-box warnings. The affected pages were visually checked. The
two-threshold table's 24 rows, 192 metric cells, and bold markings are unchanged
from the preceding revision; the condensed result summaries were checked
against the reported means.

The existing `audit/` files document an earlier cleanup and compilation
snapshot. Their file counts and page counts are historical, not a manifest of
the current revision.
