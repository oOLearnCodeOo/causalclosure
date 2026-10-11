# Full Project Compile and Cleanup Report

## Baseline and scope

Only `NIPS2026/nips2026_merge_revised.tex` from this upload's `Causal_with_Differential_Ordering.zip`
is treated as the paper's entry point.
This pass is file-dependency and compile cleanup; it does not swap in a different main file from before, and it does not rewrite experimental data, formula conclusions, or text in the figures.
No GitHub write tool was used, and nothing has been pushed remotely yet.

## Directory changes

The main entry point, style, and bibliography database originally under NIPS2026/ were moved to the project root;
the 5 called TeX subfiles were consolidated under appendices/;
images and generated tables under images/ keep their original subdirectory layout and file names.
This pass was cross-checked both via a static reference traversal and the actual .fls record from pdfTeX's `-recorder`,
with the BibTeX database separately verified via the .blg log.
All 42 retained original files are actually used during compilation; nothing depends on a deleted original project file.

## Technical issues resolved (without changing the paper's numbers or theoretical conclusions)

1. The original uploaded package, when compiled from NIPS2026/, reported a missing file at
   `\input{NIPS2026/nips_2026_appendix_cycle_probe.tex}`;
   the same duplicated directory prefix also appeared in the bounds input.
   It is now unified to use the new project root as the working directory, referencing appendices/ and images/.
2. Both full benchmark tables are already provided, so the `\IfFileExists` sandbox-placeholder branch was
   changed to a direct `\input`. From now on, a missing table will error out explicitly, rather than silently producing a PDF with an omitted results table.
3. One subsection containing the math notation A, M, Z had `\texorpdfstring` bookmark text added,
   eliminating two hyperref PDF-string warnings; the visible title content is unchanged.
4. In one line of Sachs's E17 edge list, 5 instances of `\;` were changed to `\,`, eliminating a 1.95pt formula overflow.
   The edge set, the formula's meaning, and the line count are all unchanged.
5. In the cycle-probe subfile, only the bounds path inside one comment was changed to appendices/.

Other than the main entry point and the one file containing the comment above, the remaining 40 retained files are byte-for-byte identical to the uploaded files.
Across the 55-page PDF, before and after the two typesetting fixes, the extracted text is identical page by page once whitespace is ignored.

## Full compilation result

- Tools: pdfLaTeX / pdfTeX 1.40.26 (TeX Live 2025/dev/Debian), BibTeX 0.99d, latexmk 4.86.
- Uses neurips_2026.sty and example_paper.bib from the uploaded package; no template, image, or bibliography entry was downloaded or replaced.
- Uses the plainnat.bst system style; 50 references are actually generated.
- The full latexmk build returned exit code 0, producing a 55-page PDF.
- The delivered ZIP was also extracted into a brand-new, isolated directory, and `bash build.sh` was run again from scratch successfully;
  the recorder log shows it reads only the 42 retained original-project dependencies and system TeX files, with no dependency on the old working directory.
- Fatal TeX/BibTeX errors: 0.
- Missing files: 0.
- Unresolved references/citations: 0.
- Duplicate labels: 0.
- Overfull typesetting: 0.
- hyperref PDF-string warnings: 0.
- Underfull warnings remain: 21 (5 hbox, 16 vbox), mainly pre-existing English/URL line breaks and whitespace on figure/table pages;
  these are not compile errors and do not indicate truncated text. No hbadness/vbadness settings were used to hide these warnings.
- Thumbnails of every page were rendered, with the body figures, the four tables in B.2, the figure in B.3, the proposition proof in C.7, and the Sachs edge list enlarged for inspection;
  key pages were additionally double-checked by rendering with Poppler/pdftoppm.
- This check is a build-integrity and visible-typesetting check; it does not mean the full text's math/experimental conclusions have all been finalized.

## Pre-existing issues that are not compile errors and need author verification (not modified on our own initiative this time)

1. Page 20, Figure 4: the second cycle in the in-figure title is L2=7,8,9,
   but the B.3 body text and caption say L2∈{4,8,12}. The original experiment/plotting settings need to be checked to decide which side to revise.
2. Page 48, Figure 9: the 4 in-figure titles are, in order, ER=4,5,7,8,
   while the TeX subfigure captions say, in order, ER=2,4,6,7; the legend shows p-node=0.3, 0.9,
   while the caption says p_node∈{0.3,0.6,0.9}. The uploaded figure and text were kept as-is; no new experimental setting was inferred.
3. The references start on page 11; the Sachs table and its body text explanation are still on page 10.
   The body text page count was not re-compressed this time, nor were section boundaries adjusted to change the page-count statistics.

## Location check

- Appendix B.2 starts on page 16, with the main experiment tables on pages 18–19.
- Tables 3 / 4 / 5: reference gradient / single cycle / new two-cycle; all on page 18.
- Table 6: the original continuation table, automatically pushed to page 19.
- Appendix C.7: the sufficient weight bound, on pages 25–26.
- The full linear/nonlinear numeric tables are actually loaded; there is no sandbox placeholder paragraph.

## Compilation method

Run from the project root containing `nips2026_merge_revised.tex`:

```bash
bash build.sh
```

Output: `build/nips2026_merge_revised.pdf`.
In Overleaf, set the root `nips2026_merge_revised.tex` as the Main document, with pdfLaTeX selected as the compiler.
The source archive does not include temporary build artifacts such as aux/bbl/log/fdb_latexmk; the compiled PDF is delivered separately.

## Scope of retained data

392 original files not used by this entry point were removed from the extraction working directory; the original uploaded ZIP is kept.
The CSVs, old figures, and old drafts removed here are not compile dependencies of the paper, but may have value for experiment provenance;
this slimmed-down package should not be treated as a complete experiment results/code archive. The remote repository and other existing project data were not deleted.
