"""Delay-aware, gain-scheduled LQR for lateral tracking.

Model: the simulator car's own single-track dynamics with load transfer (linear
in slip and yaw rate), the steering servo (first-order, k_s = 38.2 1/s) and an
input delay of `nd` control periods, written as path-error dynamics of the
centre of gravity:
    e_y'  = v (e_psi + beta)
    e_psi' = r - v kappa
    beta'  = a11 beta + a12 r + b1 delta
    r'     = a21 beta + a22 r + b2 delta
    delta' = k_s (u_delayed - delta)
Deviations from steady cornering on the reference curvature are regulated; the
steady-state steering for that curvature is the feedforward. Gains are solved
once (discrete Riccati equation) on a speed x acceleration grid.
"""
import math

import numpy as np

from . import vehicle as veh

try:
    from scipy.linalg import solve_discrete_are, expm
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False

K_SERVO = 10.0 * veh.MAX_STEER_RATE / (2 * veh.MAX_STEER)


def _plant(v, a):
    glr = veh._G * veh.LR - a * veh._H
    glf = veh._G * veh.LF + a * veh._H
    L = veh.WHEELBASE
    mu, csf, csr, m, I = veh._MU, veh._CSF, veh._CSR, veh._M, veh._I
    a11 = -(mu / (v * L)) * (csr * glf + csf * glr)
    a12 = (mu / (v * L)) * (csr * glf * veh.LR - csf * glr * veh.LF) / v - 1.0
    a21 = (mu * m / (I * L)) * (veh.LR * csr * glf - veh.LF * csf * glr)
    a22 = -(mu * m / (I * L)) * (veh.LF ** 2 * csf * glr + veh.LR ** 2 * csr * glf) / v
    b1 = (mu / (v * L)) * csf * glr
    b2 = (mu * m / (I * L)) * veh.LF * csf * glr
    A = np.array([[0, v, v, 0, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, a11, a12, b1],
                  [0, 0, a21, a22, b2],
                  [0, 0, 0, 0, -K_SERVO]], dtype=float)
    B = np.array([[0], [0], [0], [0], [K_SERVO]], dtype=float)
    return A, B


def _discretise(A, B, T):
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = expm(M * T)
    return E[:n, :n], E[:n, n:]


def _gain(v, a, T, nd, Q, R):
    A, B = _plant(v, a)
    Ad, Bd = _discretise(A, B, T)
    n = Ad.shape[0]
    N = n + nd
    Aa = np.zeros((N, N))
    Ba = np.zeros((N, 1))
    Aa[:n, :n] = Ad
    if nd == 0:
        Ba[:n] = Bd
    else:
        Aa[:n, N - 1:N] = Bd          # oldest queued command acts now
        for k in range(nd - 1, 0, -1):
            Aa[n + k, n + k - 1] = 1.0
        Ba[n, 0] = 1.0                # newest command enters the queue
    Qa = np.zeros((N, N))
    Qa[:n, :n] = Q
    P = solve_discrete_are(Aa, Ba, Qa, R)
    K = np.linalg.solve(R + Ba.T @ P @ Ba, Ba.T @ P @ Aa)
    return K[0]


class LateralLQR:
    V_GRID = np.arange(1.5, 20.51, 0.5)
    A_GRID = np.array([-9.5, -7.0, -5.0, -3.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.5, 5.0, 7.0, 9.5])

    def __init__(self, T=0.02, nd=2, q_y=60.0, q_psi=8.0, q_beta=0.0, q_r=0.05, r_u=1.0):
        self.T, self.nd = T, nd
        Q = np.diag([q_y, q_psi, q_beta, q_r, 0.0])
        R = np.array([[r_u]])
        self.K = np.zeros((self.V_GRID.size, self.A_GRID.size, 5 + nd))
        for i, v in enumerate(self.V_GRID):
            for j, a in enumerate(self.A_GRID):
                self.K[i, j] = _gain(v, a, T, nd, Q, R)
        self.buf = [0.0] * nd          # past deviation commands, newest first
        self.delta_est = 0.0

    def gain(self, v, a):
        v = min(max(v, self.V_GRID[0]), self.V_GRID[-1])
        a = min(max(a, self.A_GRID[0]), self.A_GRID[-1])
        fi = (v - self.V_GRID[0]) / 0.5
        i = min(int(fi), self.V_GRID.size - 2)
        u = fi - i
        j = int(np.searchsorted(self.A_GRID, a) - 1)
        j = min(max(j, 0), self.A_GRID.size - 2)
        w = (a - self.A_GRID[j]) / (self.A_GRID[j + 1] - self.A_GRID[j])
        K = ((1 - u) * (1 - w) * self.K[i, j] + u * (1 - w) * self.K[i + 1, j]
             + (1 - u) * w * self.K[i, j + 1] + u * w * self.K[i + 1, j + 1])
        return K

    def reset(self, delta=0.0):
        self.buf = [0.0] * self.nd
        self.delta_est = delta

    def servo_update(self, cmd, dt):
        """Track the (unmeasured) steering angle with the servo model."""
        rate = max(-veh.MAX_STEER_RATE, min(veh.MAX_STEER_RATE, K_SERVO * (cmd - self.delta_est)))
        self.delta_est = max(-veh.MAX_STEER, min(veh.MAX_STEER, self.delta_est + rate * dt))

    def control(self, v, a, e_y, e_psi, beta, r, kappa, delta_ff, beta_ss):
        """Steering command. Deviations are taken from steady cornering on kappa."""
        K = self.gain(v, a)
        x = np.array([e_y, e_psi + beta_ss, beta - beta_ss, r - v * kappa, self.delta_est - delta_ff]
                     + self.buf)
        du = float(-K @ x)
        du = max(-0.35, min(0.35, du))
        if self.nd:
            self.buf = [du] + self.buf[:-1]
        return delta_ff + du
