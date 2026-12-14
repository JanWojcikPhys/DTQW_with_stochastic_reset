"""Perfect detector (eta = 1): the ring cut at the detector is the line |x| < d with absorbing ends.

moments(d, theta) -> (m1, m2) = (<T>, <T^2>) by time stepping the survival amplitude until S_t < tol.
thc(d) -> critical coin angle where s = CV^2 - 1 - 1/<T> changes sign.
usage: python line.py d1 d2 ...   (adds or replaces these d in ../data/thetac_line.dat, kept sorted)
Cost grows roughly as d^3: d = 1024 takes about half a minute, d = 4096 about 20-30 minutes.
Note: close to theta = pi/2 the survival decays very slowly and moments() can run for a very long time;
thc() never goes there.
"""
import sys, os
import numpy as np
import numba
from scipy.optimize import brentq


@numba.njit(cache=True)
def moments(d, th, tol=1e-15, tmax=2_000_000_000):
    M = 2 * d - 1; c = np.cos(th); s = np.sin(th)
    u = np.zeros(M); v = np.zeros(M); u2 = np.zeros(M); v2 = np.zeros(M)
    u[d - 1] = 1.0
    m1 = 0.0; mt = 0.0; S = 1.0; t = 0
    while t < tmax:
        m1 += S; mt += t * S
        for i in range(M):
            u2[i] = 0.0; v2[i] = 0.0
        for i in range(M):
            a = c * u[i] - s * v[i]; b = s * u[i] + c * v[i]
            if i + 1 < M: u2[i + 1] = a
            if i - 1 >= 0: v2[i - 1] = b
        u, u2 = u2, u; v, v2 = v2, v
        S = 0.0
        for i in range(M): S += u[i] * u[i] + v[i] * v[i]
        t += 1
        if S < tol: break
    return m1, 2 * mt + m1


def crit(d, th):
    m1, m2 = moments(d, th)
    return m2 / m1 ** 2 - 2 - 1 / m1


def thc(d):
    hi = 1.1 * (1.5 / d ** 3) ** 0.25
    while crit(d, hi) < 0: hi *= 1.15
    lo = hi / 1.15
    while crit(d, lo) > 0: lo /= 1.15
    return brentq(lambda t: crit(d, t), lo, hi, xtol=1e-11, rtol=1e-11)


if __name__ == '__main__':
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'thetac_line.dat')
    rows = {}
    if os.path.exists(out):
        for ln in open(out):
            if ln.strip():
                k, v = ln.split(); rows[int(k)] = v
    for d in map(int, sys.argv[1:]):
        t = thc(d)
        rows[d] = '%.10e' % t
        with open(out, 'w') as f:                      # rewrite after every d: no duplicates, sorted
            f.writelines('%d %s\n' % (k, rows[k]) for k in sorted(rows))
        print(d, '%.8e' % t, 'mu=%.5f' % (t * d), 'mu/(1.5d)^.25=%.5f' % (t * d / (1.5 * d) ** .25), flush=True)
