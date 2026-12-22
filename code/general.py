"""Check of the formula for P(no particle leaves V) for general jump laws.

Until a particle leaves V every site is occupied, so a state is the set of active
sites, plus the position of a moving particle that has just reached an occupied
site. The linear system for the walk is solved directly and compared with the sum
over subsets of determinant ratios.
"""
import itertools

import numpy as np


def direct(P, lam):
    n = len(P)
    q = lam / (1 + lam)
    leave = 1 - P.sum(1)
    # state (active set, hole or None, particle position or None)
    ids, todo, rows = {}, [], {}

    def get(s):
        if s not in ids:
            ids[s] = len(ids)
            todo.append(s)
        return ids[s]

    start = get((frozenset(range(n)), None, None))
    while todo:
        s = todo.pop()
        active, hole, pos = s
        out = []
        if pos is None and active:
            x = min(active)
            out.append((q, get((active - {x}, None, None))))
            source, new_hole, base = x, x, active - {x}
            scale = 1 - q
        elif pos is not None:
            source, new_hole, base, scale = pos, hole, active, 1.0
        else:
            rows[ids[s]] = None
            continue
        for y in range(n):
            if P[source, y] == 0:
                continue
            if y == new_hole:
                out.append((scale * P[source, y], get((base | {y}, None, None))))
            else:
                out.append((scale * P[source, y], get((base | {y}, new_hole, y))))
        rows[ids[s]] = out  # the missing mass scale * leave[source] is an exit
    A, b = np.eye(len(ids)), np.zeros(len(ids))
    for i, out in rows.items():
        if out is None:
            b[i] = 1
        else:
            for p, j in out:
                A[i, j] -= p
    return np.linalg.solve(A, b)[start]


def formula(P, lam):
    n = len(P)

    def d(U):
        U = list(U)
        return np.linalg.det(np.eye(len(U)) - P[np.ix_(U, U)]) if U else 1.0

    total = 0
    for m in range(n + 1):
        for D in itertools.combinations(range(n), m):
            total += lam ** -m * d(range(n)) / d(x for x in range(n) if x not in D)
    return 1 / total


def line(n, p):
    P = np.zeros((n, n))
    for x in range(n - 1):
        P[x, x + 1], P[x + 1, x] = p, 1 - p
    return P


def grid(a, b):
    P = np.zeros((a * b, a * b))
    for i, j in itertools.product(range(a), range(b)):
        for u, v in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= u < a and 0 <= v < b:
                P[i * b + j, u * b + v] = 0.25
    return P


def random_kernel(n, seed):
    P = np.random.default_rng(seed).random((n, n))
    np.fill_diagonal(P, 0)
    return P / P.sum(1, keepdims=True) * np.random.default_rng(seed + 1).uniform(0.5, 1, (n, 1))


if __name__ == "__main__":
    cases = [("line, 5 sites, p=1/2", line(5, 0.5)), ("line, 5 sites, p=0.7", line(5, 0.7)),
             ("square lattice 2x3", grid(2, 3)), ("random, 4 sites", random_kernel(4, 1)),
             ("random, 5 sites", random_kernel(5, 3))]
    print("case, lambda, direct, formula, difference")
    for name, P in cases:
        for lam in (0.5, 1.0, 3.0):
            a, b = direct(P, lam), formula(P, lam)
            print("%-22s %.1f  %.12f  %.12f  %.1e" % (name, lam, a, b, abs(a - b)))
