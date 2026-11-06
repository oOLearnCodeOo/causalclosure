"""Check the polynomial-penalty probe values against the closed form on a d=L cycle.

On X = rho * B_L with d = L, only the p = L term of h = sum_p C(L,p) L^-p tr(B^p) survives, so
the per-edge gradient is 2 rho^(2L-1) / L^(L-1) and q(L) = 2 L^(2-L) rho^(2L-1).
Usage: python3 figure_src/c1a_poly_check.py <path to c1a_long_cycle_prob.csv>
"""
import csv, math, sys

rows = list(csv.DictReader(open(sys.argv[1])))
worst = 0.0
for r in rows:
    L, rho = int(float(r["L"])), float(r["rho"])
    q = float(r["poly_q_total"])
    exact = 2.0 * L ** (2 - L) * rho ** (2 * L - 1)
    if exact > 1e-250 and q > 0:
        rel = abs(q - exact) / exact
        worst = max(worst, rel)
        print(f"L={L:4d}  computed {q:.6e}  closed form {exact:.6e}  rel.err {rel:.1e}")
    else:
        print(f"L={L:4d}  computed {q:.6e}  closed form {exact:.3e} (below float64 range; not compared)")
print(f"max relative error over compared lengths: {worst:.2e}")
sys.exit(0 if worst < 1e-8 else 1)
