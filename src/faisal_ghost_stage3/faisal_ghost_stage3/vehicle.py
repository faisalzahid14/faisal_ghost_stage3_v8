"""Vehicle constants for the F1TENTH simulator car (public simulator defaults).

These are properties of the car, not of any track.
"""
import math

WHEELBASE = 0.33020          # lf + lr [m]
LF = 0.15875
LR = 0.17145
HALF_WIDTH = 0.155           # body half width [m]
REAR_OVERHANG = 0.125        # rear axle -> rear bumper [m]
FRONT_OVERHANG = 0.455       # rear axle -> front bumper [m]
LIDAR_X = 0.275              # rear axle -> LiDAR [m]
MAX_STEER = 0.4189           # [rad]
MAX_STEER_RATE = 3.2         # [rad/s]
A_MAX = 9.51                 # [m/s^2] acceleration / braking limit
V_SWITCH = 7.319             # above this, drive acceleration falls as A_MAX * V_SWITCH / v
V_MAX = 20.0
V_MIN = -5.0

# The simulator's speed loop is a P controller on the commanded speed:
#   a = KP_ACCEL * (v_cmd - v)   when accelerating forward
#   a = KP_BRAKE * (v_cmd - v)   when braking forward
KP_ACCEL = 10.0 * A_MAX / V_MAX
KP_BRAKE = 10.0 * A_MAX / (-V_MIN)

# Linear-tyre understeer gradient of the single-track model [rad / (m/s^2)].
_G = 9.81
_MU, _CSF, _CSR, _M = 1.0489, 4.718, 5.4562, 3.74
_FZF = _M * _G * LR / WHEELBASE
_FZR = _M * _G * LF / WHEELBASE
_CF = _MU * _CSF * _FZF
_CR = _MU * _CSR * _FZR
K_US = (_M * LR / WHEELBASE) / _CF - (_M * LF / WHEELBASE) / _CR
M_REAR = _M * LF / WHEELBASE     # mass carried by the rear axle [kg]
C_REAR = _CR                     # rear axle cornering stiffness [N/rad]

KAPPA_MAX = math.tan(MAX_STEER) / WHEELBASE


def drive_accel_limit(v):
    """Largest forward acceleration the drivetrain gives at speed v."""
    v = abs(v)
    return A_MAX if v <= V_SWITCH else A_MAX * V_SWITCH / v


def speed_command_for_accel(v, a_des, v_target, hold=0.04):
    """Invert the simulator speed loop so that the car's AVERAGE acceleration
    over the time the command is held (control period + latency) is a_des.
    The P loop converges exponentially: dv = (v_cmd - v)(1 - exp(-kp*T))."""
    kp = KP_ACCEL if a_des >= 0.0 else KP_BRAKE
    if hold <= 1e-3:
        return v + a_des / kp
    return v + a_des * hold / (1.0 - math.exp(-kp * hold))


# ---------------------------------------------------------------------------
# Braking stability. In the single-track model braking moves load to the front
# axle; above ~1.6 m/s^2 the car oversteers and, beyond a speed-dependent
# deceleration, its yaw mode is unstable. With yaw-rate feedback K_R the safe
# deceleration rises. The table gives, per speed, the largest deceleration whose
# closed-loop yaw pole stays at or below POLE_MAX.
import numpy as _np

_I = 0.04712
_H = 0.074


def yaw_pole(v, a, kr):
    """Largest real eigenvalue of the (beta, r) dynamics at speed v, longitudinal
    acceleration a (braking < 0) with steering = -kr * r."""
    v = max(v, 0.6)
    glr = _G * LR - a * _H
    glf = _G * LF + a * _H
    L = WHEELBASE
    j11 = -(_MU / (v * L)) * (_CSR * glf + _CSF * glr)
    j12 = (_MU / (v * L)) * (_CSR * glf * LR - _CSF * glr * LF) / v - 1.0
    j21 = (_MU * _M / (_I * L)) * (LR * _CSR * glf - LF * _CSF * glr)
    j22 = -(_MU * _M / (_I * L)) * (LF * LF * _CSF * glr + LR * LR * _CSR * glf) / v
    b1 = (_MU / (v * L)) * _CSF * glr
    b2 = (_MU * _M / (_I * L)) * LF * _CSF * glr
    J = _np.array([[j11, j12 - b1 * kr], [j21, j22 - b2 * kr]])
    return float(_np.max(_np.linalg.eigvals(J).real))


K_R = 0.08
POLE_MAX = -1.0
_V_GRID = _np.arange(0.0, 21.0, 0.5)


def _decel_table(kr, pole_max):
    out = []
    for v in _V_GRID:
        lo, hi = 0.0, A_MAX
        if yaw_pole(v, -hi, kr) <= pole_max:
            out.append(hi)
            continue
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if yaw_pole(v, -mid, kr) <= pole_max:
                lo = mid
            else:
                hi = mid
        out.append(lo)
    return _np.array(out)


_DECEL = _decel_table(K_R, POLE_MAX)


def stable_decel(v):
    """Largest deceleration [m/s^2, positive] that keeps the yaw mode stable."""
    return float(_np.interp(abs(v), _V_GRID, _DECEL))


# ---------------------------------------------------------------------------
# Steady-state cornering of the single-track model with load transfer.
# For speed v and longitudinal acceleration a: steering per unit path curvature
# G(v, a) [rad*m] and rear-axle slip per unit curvature B(v, a) [rad*m].
# Braking shrinks G sharply (it reaches zero near 3 m/s^2 at 12 m/s), so corner
# braking must stay gentle; accelerating grows G (more understeer).
def _steady(v, a):
    glr = _G * LR - a * _H
    glf = _G * LF + a * _H
    L = WHEELBASE
    r = v
    A = _np.array([[-(_MU / (v * L)) * (_CSR * glf + _CSF * glr), (_MU / (v * L)) * _CSF * glr],
                   [(_MU * _M / (_I * L)) * (LR * _CSR * glf - LF * _CSF * glr),
                    (_MU * _M / (_I * L)) * LF * _CSF * glr]])
    b = _np.array([-(_MU / (v * L)) * (_CSR * glf * LR - _CSF * glr * LF) * r / v + r,
                   (_MU * _M / (_I * L)) * (LF * LF * _CSF * glr + LR * LR * _CSR * glf) * r / v])
    beta, delta = _np.linalg.solve(A, b)
    return float(delta), float(beta - LR)


_GV = _np.arange(0.5, 21.01, 0.5)
_GA = _np.arange(-9.5, 9.51, 0.5)
_GT = _np.zeros((_GV.size, _GA.size))
_BT = _np.zeros((_GV.size, _GA.size))
for _i, _v in enumerate(_GV):
    for _j, _a in enumerate(_GA):
        _GT[_i, _j], _BT[_i, _j] = _steady(_v, _a)


def _bilinear(T, v, a):
    v = min(max(v, _GV[0]), _GV[-1])
    a = min(max(a, _GA[0]), _GA[-1])
    fi = (v - _GV[0]) / 0.5
    fj = (a - _GA[0]) / 0.5
    i = min(int(fi), _GV.size - 2)
    j = min(int(fj), _GA.size - 2)
    u, w = fi - i, fj - j
    return ((1 - u) * (1 - w) * T[i, j] + u * (1 - w) * T[i + 1, j]
            + (1 - u) * w * T[i, j + 1] + u * w * T[i + 1, j + 1])


def steer_gain(v, a):
    """Steering [rad] per unit curvature [1/m] in steady cornering."""
    if v < 1.0:
        return WHEELBASE
    return _bilinear(_GT, v, a)


def rear_slip_gain(v, a):
    """Rear-axle slip angle [rad] per unit curvature (negative = slides outward)."""
    if v < 1.0:
        return 0.0
    return _bilinear(_BT, v, a)


def corner_decel(v, frac):
    """Largest braking deceleration keeping G(v, -d) >= frac * G(v, 0)."""
    g0 = steer_gain(v, 0.0)
    lo, hi = 0.0, A_MAX
    if steer_gain(v, -hi) >= frac * g0:
        return hi
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if steer_gain(v, -mid) >= frac * g0:
            lo = mid
        else:
            hi = mid
    return lo


def max_accel_for_steer(v, kappa, steer_cap):
    """Largest acceleration with G(v, a) * |kappa| <= steer_cap (or -inf if
    even full braking cannot meet it... returns the boundary value)."""
    k = abs(kappa)
    if k < 1e-4 or steer_gain(v, A_MAX) * k <= steer_cap:
        return A_MAX
    lo, hi = -A_MAX, A_MAX
    if steer_gain(v, lo) * k > steer_cap:
        return -A_MAX
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if steer_gain(v, mid) * k <= steer_cap:
            lo = mid
        else:
            hi = mid
    return lo


_CD_CACHE = {}


def _corner_decel_table(frac):
    key = round(frac, 3)
    if key not in _CD_CACHE:
        _CD_CACHE[key] = _np.array([corner_decel(max(v, 0.5), frac) for v in _GV])
    return _CD_CACHE[key]


def brake_limit(v, kappa, a_brk, corner_frac, ay_blend):
    """Allowed braking deceleration at speed v on curvature kappa: full a_brk in
    a straight line, blending to the corner limit as lateral demand rises.
    Shared by the speed profile and the tracker so the plan is always feasible."""
    tab = _corner_decel_table(corner_frac)
    c = float(_np.interp(abs(v), _GV, tab))
    w = min(1.0, v * v * abs(kappa) / ay_blend)
    return a_brk * (1.0 - w) + min(a_brk, c) * w


_MA_CACHE = {}


def max_accel_steer_fast(v, kappa, steer_cap):
    """Table-based max_accel_for_steer (curvature grid 0.05..1.4)."""
    key = round(steer_cap, 4)
    if key not in _MA_CACHE:
        ks = _np.arange(0.05, 1.41, 0.05)
        _MA_CACHE[key] = (ks, _np.array([[max_accel_for_steer(vv, kk, steer_cap) for kk in ks] for vv in _GV]))
    ks, T = _MA_CACHE[key]
    k = min(max(abs(kappa), ks[0]), ks[-1])
    vv = min(max(abs(v), _GV[0]), _GV[-1])
    fi = (vv - _GV[0]) / 0.5
    fj = (k - ks[0]) / 0.05
    i = min(int(fi), _GV.size - 2)
    j = min(int(fj), ks.size - 2)
    u, w = fi - i, fj - j
    return float((1 - u) * (1 - w) * T[i, j] + u * (1 - w) * T[i + 1, j]
                 + (1 - u) * w * T[i, j + 1] + u * w * T[i + 1, j + 1])


def corner_accel(v, frac_hi):
    """Largest acceleration keeping G(v, a) <= frac_hi * G(v, 0)."""
    g0 = steer_gain(v, 0.0)
    lo, hi = 0.0, A_MAX
    if steer_gain(v, hi) <= frac_hi * g0:
        return hi
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if steer_gain(v, mid) <= frac_hi * g0:
            lo = mid
        else:
            hi = mid
    return lo


_CA_CACHE = {}


def accel_limit(v, kappa, a_acc, accel_frac, ay_blend):
    """Allowed forward acceleration on curvature kappa (shared by plan and tracker)."""
    key = round(accel_frac, 3)
    if key not in _CA_CACHE:
        _CA_CACHE[key] = _np.array([corner_accel(max(vv, 0.5), accel_frac) for vv in _GV])
    c = float(_np.interp(abs(v), _GV, _CA_CACHE[key]))
    w = min(1.0, v * v * abs(kappa) / ay_blend)
    return min(a_acc, drive_accel_limit(v)) * (1.0 - w) + min(a_acc, drive_accel_limit(v), c) * w


def beta_gain(v, a):
    """Centre-of-gravity slip [rad] per unit curvature in steady cornering."""
    if v < 1.0:
        return LR
    return _bilinear(_BT, v, a) + LR
