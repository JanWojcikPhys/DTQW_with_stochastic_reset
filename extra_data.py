"""Supporting exact data (root finding and limits). Writes ../data/extra.json.
Run with OMP_NUM_THREADS=1:  python extra_data.py [1 2 3 4]   (no argument: all blocks; other keys of an
existing extra.json are kept)
"""
import json, os, sys
import numpy as np
from scipy.optimize import brentq
from ring import Ring

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'extra.json')
b0 = lambda N: (N - 2) * (N - 4) / (6 * N)
deficit = lambda e, N: e ** 2 / (2 - e) ** 2 + 2 * e / (N * (2 - e))
s = lambda N, th, e: Ring(N, th, e).criterion()[2]
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
TODO = set(sys.argv[1:]) or {'1', '2', '3', '4'}
ETA_WEAK = 1e-6     # small enough for the eta -> 0 limit, large enough to avoid round-off in the solver


def thc(N, e):
    g = np.arcsin(min(0.999, np.sqrt(deficit(e, N) / b0(N))))
    lo, hi = 0.8 * g, 1.25 * g
    while s(N, lo, e) > 0: lo *= 0.8
    while s(N, hi, e) < 0: hi = min(hi * 1.25, 1.55)
    return brentq(lambda t: s(N, t, e), lo, hi, xtol=1e-13, rtol=1e-12)


# 1. small-angle boundary: exact theta_c against the closed form
if '1' in TODO:
    rows = []
    for N in (8, 12, 16, 32, 64, 128):
        for e in (0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3):
            t = thc(N, e); q = deficit(e, N) / b0(N)
            rows.append(dict(N=N, eta=e, thc=t, th_sin=float(np.arcsin(np.sqrt(q))), th_lin=float(np.sqrt(q))))
            print(rows[-1], flush=True)
    R['boundary'] = rows

# 2. collapse at fixed u = eta N
if '2' in TODO:
    rows = []
    for N in (16, 32, 64, 128):
        for u in (0.0625, 0.25, 1, 4, 16):
            e = u / N
            if e > 0.3: continue
            rows.append(dict(N=N, u=u, eta=e, thc=thc(N, e)))
            print(rows[-1], flush=True)
    R['collapse'] = rows

# 3. weak monitoring: CV^2 at eta = ETA_WEAK
if '3' in TODO:
    rows = []
    for N in (8, 12, 16, 32, 64):
        for x in np.linspace(0.02, 0.48, 12):
            m1, cv2, _ = Ring(N, x * np.pi, ETA_WEAK).criterion()
            rows.append(dict(N=N, theta=float(x * np.pi), cv2=float(cv2), etaT=float(ETA_WEAK * m1)))
    R['weak'] = rows

# 4. reflecting edge: s(zeta) at eps = pi/2 - theta = 1e-3
if '4' in TODO:
    rows = []; eps = 1e-3
    for N in (4, 6, 8, 12, 16):
        for z in np.logspace(-1.7, 1.7, 18):
            m1, cv2, sv = Ring(N, np.pi / 2 - eps, z * eps).criterion()
            rows.append(dict(N=N, zeta=float(z), s=float(sv), epsT=float(eps * m1)))
    R['corner'] = rows

json.dump(R, open(OUT, 'w'), indent=1)
print('written', OUT)
