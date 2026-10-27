# Full Compile Dependency Manifest for the Revised Paper

Sole entry point: `nips2026_merge_revised.tex`, compiled at the root of the slimmed-down project.

This project treats `NIPS2026/nips2026_merge_revised.tex` from this ZIP as the sole source of body text.
The original root-level `main.tex` only had a sample title and an empty Introduction, is not the current paper, and has been deleted.

## Counts

- Original ZIP: 434 files, 19,890,517 bytes.
- Actual original-project dependencies: 42 files, 1,284,095 bytes.
- Of these: 1 main TeX, 5 appendix/checklist TeX, 2 result-table TeX, 1 style file, 1 BibTeX database, 32 PDF figures.
- Unreferenced original-project files: 392 files, 18,605,899 bytes; listed individually in `removed_files.txt`.
- The root-level README/build.sh/.gitignore and audit/ are new compile and audit helper files added this time, and are not counted in the 42 original-project dependencies above.

## All dependency files per folder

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

## Correspondence between files and paper content

| Path | Purpose |
|---|---|
| `nips2026_merge_revised.tex` | The sole main entry point; the body text, part of the appendix, and external references |
| `neurips_2026.sty` | The user-uploaded NeurIPS 2026 style file (kept as-is) |
| `example_paper.bib` | The original full bibliography database (kept as-is) |
| `appendices/checklist.tex` | The checklist at the end |
| `appendices/nips2026_appendix_dominant_cycle_snippet.tex` | Appendix B.3: dominant-cycle masking |
| `appendices/nips2026_appendix_normalizer_class.tex` | Appendix A: formalization of the normalizer class |
| `appendices/nips_2026_appendix_cycle_probe.tex` | Appendix B.2: reference calibration, single cycle, two cycles, continuation |
| `appendices/nips_2026_appendix_cycle_weight_bounds.tex` | Appendix C.7: sufficient cycle-weight bounds and proof |

The corresponding directories `images/plots_benchmark_linear/mean_std/` and the nonlinear one each contain 12 PDFs:
ER∈{2,4,5,6,7,8} × {main,topk} × `shd_directed_edgewise_mean_std`.
No same-named PNG, PDFs for other metrics, or plotting CSVs are kept; these are not compile dependencies of the current TeX.
The CSVs/old figures can still be recovered from the original uploaded ZIP; this cleanup package is not meant as a substitute for a complete experiment-reproduction repository.

The 32 retained PDFs, the two result-table TeX files, the bibliography database, and the conference style file are all byte-for-byte identical to this upload's files.
`used_files.csv` gives the full original-path → new-path mapping, byte count, SHA-256, and consistency status.

## Newly added helper files

```text
README.md                  Project entry point, compile instructions, and audit conclusions
build.sh                   Runs latexmk at the project root, automatically handling BibTeX and repeated compilation
.gitignore                 Excludes build artifacts and OS temp files
audit/FILE_MANIFEST.md      This manifest
audit/used_files.csv        Per-file mapping and hashes
audit/removed_files.txt     List of original paths for unreferenced files
audit/source_changes.patch  Text-change diff
audit/compile_report.md     Actual compile results, remaining typesetting warnings, and content-check items
```
