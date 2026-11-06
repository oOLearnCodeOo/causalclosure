NOTEARS column in Appendix C.1 (tables 7-9, figure 6) and the NOTEARS row of Table 10, added 2026-10-28.

Source runs (no new compute): code repo ~/workspace/research/causalclosure on serverold, commit 2d89c15, git-tracked:
  benchmark/dagrad/results/linear/dagrad_notears_adam__loss=l2__lambda1=0.1__thr=0.3__outer=5__steps=1000__lr=0.001__htol=1e-08__device=cuda__dtype=float64
  benchmark/dagrad/results/nonlinear/dagrad_notears_adam__loss=l2__lambda1=0.1__lambda2=0.01__hidden=40__activation=sigmoid__thr=0.3__outer=5__steps=1000__lr=0.001__htol=1e-08__device=cuda__dtype=float64
  305 metrics.json each = 61 feasible (d, ER) settings x 5 datasets. The 25 absent cells of the 66 x 5 grid are infeasible (edge budget s0 > d(d-1)/2).
DAGMA comparison source for the check: benchmark/dagma/results/noorder and benchmark/dagma/results_nonlinear/noorder (305 files each).

Steps (serverold, from a directory holding aggregate_from_metrics.py):
  python3 aggregate_from_metrics.py <root> <linear|nonlinear> <DAGMA|NOTEARS> <out.csv>      -> dagma_*.csv, notears_*.csv here
  python3 figure_src/appendix_overview/check_dagma_against_tables.py dagma_linear.csv dagma_nonlinear.csv   (from nips2026_final/)
     result: 488 of 488 DAGMA cells of the paper's compact tables reproduced to two decimals, 0 mismatching, 0 missing, 0 extra
  python3 figure_src/appendix_overview/make_overview_and_tables.py                            -> images/overview_raw_dshd.pdf, images/tables_compact_d100.tex
Convention (as in the paper's tables): dSHD = fp_dir + fn_dir; F1-dir = 2 tp_dir/(2 tp_dir + fp_dir + fn_dir); mean and sample sd (ddof 1) over 5 datasets.

Facts behind the numbers quoted in the paper text:
  NOTEARS mean dSHD is strictly higher than DAGMA's and than SMNC's in 61 of 61 settings for RAW and for TOPK, linear and nonlinear (0 ties).
  Linear d=100 RAW dSHD, ER 2/4/5/6/7/8: 42.6 / 188.6 / 247.6 / 411.0 / 637.4 / 1170.8.
  5 linear runs at (d, ER) = (40,2), (40,8), (50,5), (70,2), (90,2) end with |h| > 1e-8 and a RAW output that is not a DAG; scored as returned.

Provenance gaps (disclosed in Table 10, footnote e):
  - the metrics files record dagrad_commit = None and notears_commit = None (no code revision stamp);
  - the datasets were read from /scratch/sfeng51/... (not present on serverold); identity with the other baselines rests on the same
    file names and dataset_seed values, there is no dataset_sha256 in these runs (nor in the SMNC or DAGMA benchmark runs);
  - implementation is DAGrad's PyTorch Adam solver, not the original SciPy L-BFGS-B NOTEARS; budgets are the runner defaults, untuned.
