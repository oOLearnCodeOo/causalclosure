Provenance of images/walk_accounting/walk_accounting.pdf (fig:walk_accounting, Appendix A.2), generated 2026-10-28.
Command (serverold, system python3 with torch 2.5.1 and matplotlib, CPU, float64), from a directory holding the script:
  python3 walk_accounting.py --out-dir <dir>        (script: figure_src/walk_accounting.py)
Files here: walk_accounting.csv (plotted repeat shares and mean traversal counts for the three penalties, L in {3, 12}, rho from 0.3 to 1.5), run.log.
No training and no random numbers: the quantities are closed forms in (L, rho, d, s).
Definitions: h = sum_p c_p tr(B^p), B = A*A; exponential c_p = 1/p!, DAG-GNN/NO-FEARS polynomial c_p = C(d,p)/d^p (p <= d), DAGMA c_p = 1/(p s^p), s = 1.
On a d-node graph holding one directed L-cycle (other nodes isolated) tr(B^p) = L rho^(2p) if L divides p, else 0, so traversal k contributes
  value v_k = c_{kL} L rho^(2kL), per-edge gradient g_k = 2 c_{kL} kL rho^(2kL-1); repeat share = 1 - first term / sum of terms.
Verification: the closed-form gradient sum equals autograd on the penalty itself (exp, polynomial, DAGMA; L in {3,5,12}; rho in {0.6,0.9}; d = 100),
max relative error 5.02e-14 (see run.log). Regenerating gave identical plotted values.
Numbers quoted in the appendix (d = 100): L=3, rho=1.0: exponential 0.83% of the value / 1.64% of the gradient, polynomial 0.73% / 1.46%;
rho=1.5: exponential 8.85% / 16.41%, polynomial 7.88% / 14.72%; L=12: below 3e-11 for rho in [0.3,1.5];
DAGMA (s=1) L=3, rho=0.9: 29.9% / 53.1%, reaching 72% / 97% at the end of its domain; L=12 up to 59% / 89%.
Closed walks counted by the polynomial penalty: L*floor(d/L) (33 lengths for L=3, 10 for L=10, 2 for L=50, 1 for L=100).
