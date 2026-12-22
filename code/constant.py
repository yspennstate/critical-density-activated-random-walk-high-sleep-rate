"""Minimum of 4 nu(x)/x, where nu(x) = int_0^infinity x^y / Gamma(1+y) dy.

Golden-section search; the integral is computed by Simpson's rule on [0, 40].
"""
import math


def nu(x, step=0.002, top=40.0):
    n = round(top / step)

    def f(y):
        return math.exp(y * math.log(x) - math.lgamma(1 + y))

    inner = sum((4 if i % 2 else 2) * f(i * step) for i in range(1, n))
    return step / 3 * (f(0) + f(top) + inner)


a, b = 0.3, 1.5
for _ in range(40):
    c = a + (b - a) * 0.382
    d = a + (b - a) * 0.618
    if nu(c, 0.01) / c < nu(d, 0.01) / d:
        b = d
    else:
        a = c
x = (a + b) / 2
print('x = %.6f  log x = %.6f  4 nu(x)/x = %.7f' % (x, math.log(x), 4 * nu(x) / x))
