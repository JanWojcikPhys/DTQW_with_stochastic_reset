"""Criterion maps s(theta, eta) for a ring of N = 2d sites.

Usage: python phase_map_d.py N [n_theta n_eta]
Writes ../data/phasemap_full_N{N}.npz  (theta/pi in (0, 0.5), eta in (0, 1], linear)
       ../data/phasemap_x_N{N}.npz     (x = N theta/pi in (0, min(4.5, 0.49 N)], eta log-spaced 1e-3..1)
Run with OMP_NUM_THREADS=1.
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool
from ring import Ring

N = int(sys.argv[1])
nth = int(sys.argv[2]) if len(sys.argv) > 2 else 60
neta = int(sys.argv[3]) if len(sys.argv) > 3 else 50
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def row(args):
    e, thetas = args
    out = np.full((3, len(thetas)), np.nan)
    for j, th in enumerate(thetas):
        try:
            out[:, j] = Ring(N, th, e).criterion()
        except RuntimeError:      # exactly dark point: <T> infinite
            pass
    return out


def grid(thetas, etas, tag, extra):
    t0 = time.time()
    with Pool(2) as p:
        R = np.array(p.map(row, [(e, thetas) for e in etas], chunksize=1))
    np.savez(os.path.join(OUT, f'phasemap_{tag}_N{N}.npz'), thetas=thetas, etas=etas,
             m1=R[:, 0], cv2=R[:, 1], s=R[:, 2], N=N, **extra)
    print(f'N={N} {tag} done {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    grid(np.linspace(0.003, 0.497, nth) * np.pi, np.linspace(0.005, 1.0, neta), 'full', {})
    xs = np.linspace(0.02, min(4.5, 0.49 * N), max(40, nth * 2 // 3))
    grid(xs * np.pi / N, np.logspace(-3, 0, max(40, neta * 2 // 3)), 'x', {'xs': xs})
