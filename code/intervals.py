"""Activated random walk on {1,...,n}, symmetric jumps, sleep rate lam, killed at 0 and n+1.
Start: one active particle per site.  X_L, X_R count the particles leaving at 0 and at n+1.

Part 1 solves the exact linear equations for small n and compares
  P(X_L = 0) >= 1/W_N,   E X_L <= 1/P(X_L = 0) - 1,   P(X_L + X_R = 0) = 1/Z_N,   N = n + 1.
Part 2 samples (1 + E X)/N, an upper bound for 1 - rho_c for every N.
Standard library only."""
import math, random, sys

def weights(N, t):
    """W_N(t) and Z_N(t) from the renewal recursion u_k = [k=0] + t sum_j u_{k-j}/j."""
    u = [1.0] + [0.0]*N
    for k in range(1, N+1):
        u[k] = t*sum(u[k-j]/j for j in range(1, k+1))
    return sum(u[:N]), N*sum(u[N-j]/j for j in range(1, N+1))

def moves(state, x):
    """Jump out of the active site x (0-based), routed through occupied sites.
    Yields (probability, new state, left exits, right exits)."""
    n = len(state)
    for d in (-1, 1):
        g = 1
        while 0 <= x+d*g < n and state[x+d*g] != 0:
            g += 1
        def wake(m, keep):
            s = list(state)
            s[x] = 2 if keep else 0
            for i in range(1, m+1):
                s[x+d*i] = 2
            return s
        for m in range(1, g):                       # back at x, farthest point at distance m
            yield 0.5*(1/m-1/(m+1)), tuple(wake(m, True)), 0, 0
        s = wake(g-1, False)
        y = x+d*g
        if 0 <= y < n:
            s[y] = 2
            yield 0.5/g, tuple(s), 0, 0
        else:
            yield 0.5/g, tuple(s), int(y < 0), int(y >= n)

def exact(n, lam):
    """P(X_L=0), P(X=0), E X_L by Gauss-Seidel on the reachable states (0 empty, 1 asleep, 2 active)."""
    q = lam/(1+lam)
    start = (2,)*n
    eqs, todo = {}, [start]
    while todo:
        s = todo.pop()
        if s in eqs:
            continue
        if 2 not in s:
            eqs[s] = None
            continue
        x = s.index(2)
        a = list(s); a[x] = 1
        out = [(q, tuple(a), 0, 0)] + [((1-q)*p, r, l, k) for p, r, l, k in moves(s, x)]
        eqs[s] = out
        todo += [r for _, r, _, _ in out]
    order = sorted(eqs, key=lambda s: (sum(1 for v in s if v), s.count(2)))
    f = {s: [1.0, 1.0, 0.0] if eqs[s] is None else [0.0, 0.0, 0.0] for s in eqs}
    for _ in range(200000):
        err = 0.0
        for s in order:
            if eqs[s] is None:
                continue
            v, stay = [0.0]*3, 0.0
            for p, r, l, k in eqs[s]:
                if r == s and not (l or k):
                    stay += p
                    continue
                g = f[r]
                if not l:
                    v[0] += p*g[0]
                    if not k:
                        v[1] += p*g[1]
                v[2] += p*(l+g[2])
            v = [c/(1-stay) for c in v]
            err = max(err, max(abs(a-b) for a, b in zip(v, f[s])))
            f[s] = v
        if err < 1e-14:
            break
    return f[start]

def sample(n, lam, rng):
    """One stabilization of the full interval; returns the number of exits."""
    q = lam/(1+lam)
    s = [2]*n
    act = list(range(n)); pos = list(range(n)); exits = 0
    def add(i):
        if s[i] != 2:
            s[i] = 2; pos[i] = len(act); act.append(i)
    def drop(i):
        j = pos[i]; last = act[-1]
        act[j] = last; pos[last] = j; act.pop()
    while act:
        x = act[rng.randrange(len(act))]
        if rng.random() < q:
            s[x] = 1; drop(x); continue
        d = 1 if rng.random() < 0.5 else -1
        far = 1/(1.0-rng.random())                  # P(farthest >= m) = 1/m
        i = 1
        while True:
            y = x+d*i
            if not 0 <= y < n:
                s[x] = 0; drop(x); exits += 1; break
            if s[y] == 0:
                s[x] = 0; drop(x); add(y); break
            add(y)
            if far < i+1:
                break                               # returned to x
            i += 1
    return exits

if __name__ == '__main__':
    print('exact: n lam  P(XL=0) 1/W_N | E XL  1/P(XL=0)-1 | P(X=0) 1/Z_N')
    for lam in (0.5, 1.0, 2.0):
        for n in range(1, 8):
            p, pf, m = exact(n, lam)
            W, Z = weights(n+1, 1/(2*lam))
            ok = p >= 1/W-1e-10 and m <= 1/p-1+1e-10 and abs(pf-1/Z) < 1e-10
            print(n, lam, '%.8f %.8f | %.8f %.8f | %.10f %.10f' % (p, 1/W, m, 1/p-1, pf, 1/Z), 'ok' if ok else 'FAIL')
    print('sampled: lam N runs  E X (s.e.)  2W_N-2  e^{2 lam}(1+E X)/N')
    rng = random.Random(1)
    for lam, runs, cs in ((1.0, 20000, (0.5, 1, 2)), (1.5, 20000, (0.5, 1, 2)), (2.0, 8000, (0.5, 1, 2)),
                          (2.5, 3000, (0.5, 1, 2)), (3.0, 1000, (0.5, 1))):
        for c in cs:
            N = max(2, round(c*math.exp(2*lam)))
            v = [sample(N-1, lam, rng) for _ in range(runs)]
            mean = sum(v)/runs
            se = math.sqrt(sum((a-mean)**2 for a in v)/(runs-1)/runs)
            W, _ = weights(N, 1/(2*lam))
            print(lam, N, runs, '%.3f (%.3f)  %.3f  %.3f' % (mean, se, 2*W-2, math.exp(2*lam)*(1+mean)/N))
            sys.stdout.flush()
