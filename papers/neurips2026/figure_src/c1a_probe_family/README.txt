Provenance of images/c1a_exp/c1a_long_cycle_total_min.pdf (fig:c1a_total_main), regenerated 2026-10-28.
Command (serverold, system python3, torch 2.5.1, CPU, float64), from a directory holding the script:
  python3 c1a_long_cycle_prob_total.py --out-dir <dir> --device cpu --dtype float64
Script: figure_src/c1a_long_cycle_prob_total.py (adds the "poly" surrogate; no existing numeric line changed).
Files: c1a_long_cycle_prob.csv, c1a_long_cycle_slopes.csv, run.log.
Checks run on serverold: (1) the unmodified script was run first as a baseline; all 70 columns shared with the
extended CSV are identical in every row (0 differing cells); (2) figure_src/c1a_poly_check.py confirms the
polynomial q(L) equals 2 L^(2-L) rho^(2L-1) to relative error 1.7e-15 for L = 3..64 (L >= 128 underflows to 0).
Slopes (rho=0.6, log-log, q_total): DAGMA -76.28, NOTEARS -22.73, polynomial -88.03, SDCD-style 0.00, bounded WG+SMNC -0.78.

Second regeneration, 2026-10-28 (same session): the SDCD-style curve was removed from the PLOT by default (DEFAULT_PLOT_METHODS =
"dagma,notears,poly,wg_smnc", legend ncol = number of plotted methods). The computation is unchanged: the CSV of this second run is identical
to the first extended run in all 78 columns, including the sdcd_* columns, so the SDCD-style numbers remain archived but are not shown.
The slopes file now lists only the plotted methods. To plot it again: --plot-methods dagma,notears,poly,sdcd,wg_smnc.
