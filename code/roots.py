"""Law of X_L (exits at 0) and of X (all exits) for a full interval with n sites.

For each case the script prints whether all zeros of the generating function are
real, E X_L, log W_N with N = n+1, and whether the increment
E X_L(n) - E X_L(n-1) is at most log(W_N / W_{N-1}).
Floating-point arithmetic; the linear system is solved by iteration to 1e-16.
"""
import math

import numpy as np

from intervals import moves


def law(n, lam, left):
    q = lam / (1 + lam)
    start = (2,) * n
    eqs, todo = {}, [start]
    while todo:
        s = todo.pop()
        if s in eqs:
            continue
        if 2 not in s:
            eqs[s] = None
            continue
        x = s.index(2)
        a = list(s)
        a[x] = 1
        out = [(q, tuple(a), 0)]
        out += [((1 - q) * p, r, l if left else l + k) for p, r, l, k in moves(s, x)]
        eqs[s] = out
        todo += [r for _, r, _ in out]
    order = sorted(eqs, key=lambda s: (sum(1 for v in s if v), s.count(2)))
    f = {s: np.zeros(n + 1) for s in eqs}
    for s in eqs:
        if eqs[s] is None:
            f[s][0] = 1
    while True:
        err = 0
        for s in order:
            if eqs[s] is None:
                continue
            v, stay = np.zeros(n + 1), 0
            for p, r, e in eqs[s]:
                if r == s and not e:
                    stay += p
                elif e:
                    v[1:] += p * f[r][:-1]
                else:
                    v += p * f[r]
            v /= 1 - stay
            err = max(err, abs(v - f[s]).max())
            f[s] = v
        if err < 1e-16:
            return f[start]


def real_rooted(c):
    return all(z.imag == 0 for z in np.roots(c[::-1]))


if __name__ == "__main__":
    print("lambda n  real zeros X_L, X   E X_L     log W_N   increment ok")
    for lam in (0.1, 0.3, 0.5, 1, 2, 3, 5, 10, 30):
        t = 1 / (2 * lam)
        u, W, before = [1.0], 1.0, 0.0
        for n in range(1, 7):
            u.append(t * sum(u[y] / (n - y) for y in range(n)))
            g, h = law(n, lam, True), law(n, lam, False)
            m = sum(k * v for k, v in enumerate(g))
            ok = m - before <= math.log(1 + u[n] / W)
            W += u[n]
            print("%-6s %d  %s %s  %.6f  %.6f  %s" % (lam, n, real_rooted(g), real_rooted(h), m, math.log(W), ok), flush=True)
            before = m
