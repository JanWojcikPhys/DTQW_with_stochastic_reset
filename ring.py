"""Exact hitting-time moments for a coined walk on a ring with one imperfect detector.

Survival map Phi(rho) = [(1-eta) I + eta (W x W)] (Ubar x U) vec(rho)  (column-major vec).
Moments: S~(a) = Tr (I - a Phi)^{-1} rho0; higher factorial moments by repeated solves.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl


def walk_U(N, theta):
    D = 2 * N
    c, s = np.cos(theta), np.sin(theta)
    rows, cols, vals = [], [], []
    C = np.array([[c, -s], [s, c]])
    for x in range(N):
        for cin in range(2):
            for cout in range(2):
                amp = C[cout, cin]
                if amp == 0:
                    continue
                xn = (x + 1) % N if cout == 0 else (x - 1) % N
                rows.append(2 * xn + cout); cols.append(2 * x + cin); vals.append(amp)
    return sp.csr_matrix((vals, (rows, cols)), shape=(D, D))


class Ring:
    def __init__(self, N, theta, eta, x0=0, coin0=0):
        self.N, self.theta, self.eta = N, theta, eta
        D = 2 * N
        self.D = D
        U = walk_U(N, theta)
        w = np.ones(D); xd = N // 2
        w[2 * xd] = 0; w[2 * xd + 1] = 0
        ww = np.kron(w, w)
        self.Phi = (sp.diags((1 - eta) + eta * ww) @ sp.kron(U.conj(), U, format='csr')).tocsc()
        r0 = np.zeros((D, D), complex); r0[2 * x0 + coin0, 2 * x0 + coin0] = 1
        self.r0 = r0.reshape(-1, order='F')
        self.trv = np.eye(D).reshape(-1, order='F')
        self._lu = {}

    def lu(self, a):
        if a not in self._lu:
            M = sp.identity(self.D ** 2, format='csc', dtype=complex) - a * self.Phi
            self._lu[a] = spl.splu(M)
        return self._lu[a]

    def factorial_sums(self, a=1.0, kmax=2):
        lu = self.lu(a); v = self.r0; g = []
        for k in range(kmax + 1):
            v = lu.solve(v)
            g.append((self.trv @ v).real)
        return g

    def moments(self):
        g0, g1 = self.factorial_sums(1.0, 1)
        return g0, 2 * (g1 - g0) + g0

    def criterion(self):
        m1, m2 = self.moments()
        cv2 = (m2 - m1 ** 2) / m1 ** 2
        return m1, cv2, cv2 - 1 - 1 / m1

    def T_of_p(self, p):
        a = 1 - p
        lu = self.lu(a)
        S = (self.trv @ lu.solve(self.r0)).real
        F = (self.trv @ lu.solve(self.r0 - self.Phi @ self.r0)).real
        self._lu.pop(a)
        if a * F < 1e-10:
            return np.inf
        return S / (a * F)

    def landau(self):
        g0, g1, g2 = self.factorial_sums(1.0, 2)
        m1 = g0; A1 = g1 - g0; A2 = g2 - 2 * A1 - g0
        return m1, m1 ** 2 - A1, m1 ** 3 - 2 * m1 * A1 + A2
