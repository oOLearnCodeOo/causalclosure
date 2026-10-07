#!/usr/bin/env python3
"""Check the mathematical example drawn in the editable figures; standard library only."""
import math

G = [[0.0, 0.8, 0.0, 0.0],
     [0.0, 0.0, 0.8, 0.0],
     [0.0, 0.0, 0.0, 0.8],
     [0.2, 0.0, 0.0, 0.0]]


def lse(values: list[float], tau: float) -> float:
    valid = [v for v in values if math.isfinite(v)]
    if not valid:
        return -math.inf
    m = max(valid)
    return m + tau * math.log(sum(math.exp((v-m)/tau) for v in valid))


def closure_round(u: list[list[float]], tau: float) -> list[list[float]]:
    d = len(u)
    return [[lse([u[i][j], *[u[i][m]+u[m][j] for m in range(d)]], tau)
             for j in range(d)] for i in range(d)]


def main() -> None:
    product = 0.8**3 * 0.2
    for tau in (0.1, 0.5, 1.0):
        u0 = [[math.log(g) if g else -math.inf for g in row] for row in G]
        states = [u0]
        for _ in range(2):
            states.append(closure_round(states[-1], tau))
        for k, u in enumerate(states):
            finite = sum(math.isfinite(x) for row in u for x in row)
            assert finite == (4, 8, 16)[k], (tau, k, finite)
            for i in range(4):
                assert math.isfinite(u[i][i]) == (k == 2)
        for i in range(4):
            assert math.isclose(states[2][i][i], math.log(product), abs_tol=1e-12)
    print('Verified: 4, 8, 16 finite cells at budgets 1, 2, 4.')
    print('Verified: no finite diagonal before budget 4.')
    print(f'Cycle product Q_C = {product:.8f}')
    print(f'Raw diagonal U^(2)_vv = {math.log(product):.9f}')
    print(f'SMNC diagonal S^cyc_vv = {math.log(product)/4:.9f}')


if __name__ == '__main__':
    main()
