Provenance of the numbers in Appendix A.5 (clamped GEMM in the nonlinear head).
review_checks.py  : empty graph (d=100, K=7, tau=0.1) and single-cycle probes; mm_clamped is a verbatim copy of
                    _soft_maxplus_matmul in src/differentiable_nonlinear_newv2.py (lines 410-415, code repo commit 2d89c15).
review_checks2.py : single directed L-cycle in d=64, clamped head (float32) vs exact stable GEMM (float64).
smnc_fast.py      : provides mp_stable_gemm (copy of the linear solver's stable GEMM). CPU only, torch 2.5.1.
Numbers used in the paper: empty graph all-scale logit 0.00747, BCE 0.69689; gate 0.5, d=64: gradient ratio clamped/exact
1.00 for L<=8 and 0.08, 0.05, 0.03 for L=16, 32, 64 (ALL columns of output_single_cycle_clamped_vs_exact64.txt).
Run: cd to this folder, python3 review_checks.py ; python3 review_checks2.py
