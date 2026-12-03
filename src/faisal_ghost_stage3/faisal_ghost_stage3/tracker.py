"""Racing-line tracking: delay-compensated feedforward + error feedback steering,
and longitudinal control that inverts the simulator's speed loop."""
import math

import numpy as np

from . import vehicle as veh
from .lqr import LateralLQR

_LQR_CACHE = {}


def get_lqr(cfg):
    from . import lqr as _l
    if not _l.HAVE:
        return None
    key = (cfg["ctrl_T"], int(cfg["lqr_nd"]), cfg["q_y"], cfg["q_psi"], cfg["q_r"], cfg["r_u"])
    if key not in _LQR_CACHE:
        _LQR_CACHE[key] = LateralLQR(T=cfg["ctrl_T"], nd=int(cfg["lqr_nd"]), q_y=cfg["q_y"],
                                     q_psi=cfg["q_psi"], q_r=cfg["q_r"], r_u=cfg["r_u"])
    return _LQR_CACHE[key]


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Tracker:
    def __init__(self, rl, cfg):
        self.x = np.asarray(rl["x"], dtype=np.float64)
        self.y = np.asarray(rl["y"], dtype=np.float64)
        self.psi = np.asarray(rl["psi"], dtype=np.float64)
        self.kappa = np.asarray(rl["kappa"], dtype=np.float64)
        self.v_ref = np.asarray(rl["v"], dtype=np.float64)
        self.N = self.x.size
        self.ds = float(rl["ds"])
        self.cfg = cfg
        self.lqr = get_lqr(cfg) if cfg.get("use_lqr", 1.0) > 0 else None
        self.cmd_hist = [0.0] * 8
        self.a_prev = 0.0
        self.idx = None
        self.merge = None   # (start index, e_y0, e_psi0, length [m])
        self.dvds = (np.roll(self.v_ref, -1) - np.roll(self.v_ref, 1)) / (2 * self.ds)

    def set_speed(self, v):
        self.v_ref = np.asarray(v, dtype=np.float64)
        self.dvds = (np.roll(self.v_ref, -1) - np.roll(self.v_ref, 1)) / (2 * self.ds)

    def locate(self, x, y):
        if self.idx is None:
            d = (self.x - x) ** 2 + (self.y - y) ** 2
            self.idx = int(np.argmin(d))
            return self.idx, math.sqrt(float(d[self.idx]))
        w = 60
        ids = (self.idx + np.arange(-15, w)) % self.N
        d = (self.x[ids] - x) ** 2 + (self.y[ids] - y) ** 2
        j = int(np.argmin(d))
        if d[j] > 4.0:  # lost: global search
            d = (self.x - x) ** 2 + (self.y - y) ** 2
            self.idx = int(np.argmin(d))
            return self.idx, math.sqrt(float(d[self.idx]))
        self.idx = int(ids[j])
        return self.idx, math.sqrt(float(d[j]))

    def start_merge(self, x, y, yaw, length):
        """Blend the reference from the car's current offset onto the line over
        `length` metres (quintic smoothstep), so joining never overshoots."""
        self.merge = None
        i, e_y, e_psi = self.errors(x, y, yaw)
        if abs(e_y) > 0.03:
            self.merge = (i, e_y, length)

    def merge_offset(self, i):
        if self.merge is None:
            return 0.0, 0.0
        i0, e0, L = self.merge
        s = ((i - i0) % self.N) * self.ds
        if s >= L or s > 0.5 * self.N * self.ds:
            self.merge = None
            return 0.0, 0.0
        u = s / L
        h = 1.0 - (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
        dh = -(30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / L
        return e0 * h, math.atan(e0 * dh)

    def errors(self, x, y, course):
        i, _ = self.locate(x, y)
        dx, dy = x - self.x[i], y - self.y[i]
        ps = self.psi[i]
        e_y = -math.sin(ps) * dx + math.cos(ps) * dy          # left of line > 0
        e_psi = wrap(course - ps)
        return i, e_y, e_psi

    def control(self, x, y, yaw, vx, vy, r, scale_speed=1.0, v_cap=None):
        c = self.cfg
        v = math.hypot(vx, vy)
        beta = math.atan2(vy, vx) if vx > 0.5 else 0.0
        # Centre of gravity (the LQR model's reference point).
        gx, gy = x + veh.LR * math.cos(yaw), y + veh.LR * math.sin(yaw)
        i, e_y, e_psi = self.errors(gx, gy, yaw)
        off, off_psi = self.merge_offset(i)
        e_y -= off
        e_psi = wrap(e_psi - off_psi)
        # Curvature where the car will be when this command acts.
        t_act = c["t_ff"]
        ip = (i + int(round(max(v, 1.0) * t_act / self.ds))) % self.N
        k_ref = float(np.mean(self.kappa[[(ip - 2) % self.N, ip, (ip + 2) % self.N]]))
        # ---------------- longitudinal
        n_v = int(round(max(v, 1.0) * c["t_speed"] / self.ds))
        iv = (i + n_v) % self.N
        v_ref = float(self.v_ref[iv]) * scale_speed
        if v_cap is not None:
            v_ref = min(v_ref, v_cap)
        a_ff = v_ref * float(self.dvds[iv]) * scale_speed
        a_des = a_ff + c["kv"] * (v_ref - v)
        a_des = max(-c["a_brk_max"], min(veh.drive_accel_limit(v), a_des))
        if a_des > 0.0:
            a_des = min(a_des, veh.accel_limit(v, k_ref, veh.A_MAX, c["accel_frac"], c["ay_blend"]))
            if abs(k_ref) > 0.05:
                a_des = min(a_des, max(0.0, veh.max_accel_steer_fast(v, k_ref, c["steer_frac_trk"] * veh.MAX_STEER)))
        if a_des < 0.0:
            a_des = max(a_des, -veh.brake_limit(v, k_ref, c["a_brk_max"], c["corner_frac"], c["ay_blend"]))
        # Speed when this command lands (latency), then invert the speed loop.
        v_land = max(0.0, v + self.a_prev * c["lat_est"])
        v_cmd = veh.speed_command_for_accel(v_land, a_des, v_ref, c["speed_hold"])
        self.a_prev = a_des
        v_cmd = max(0.0, min(v_cmd, v_ref + 2.5))
        # ---------------- lateral
        g_ff = veh.steer_gain(v, a_des)
        d_ff = math.atan(veh.WHEELBASE * k_ref) + (g_ff - veh.WHEELBASE) * k_ref
        if self.lqr is not None and v > c["v_lqr"]:
            steer = self.lqr.control(v, a_des, e_y, e_psi, beta, r, k_ref, d_ff,
                                     veh.beta_gain(v, a_des) * k_ref)
        else:
            steer = self._pursuit(x, y, yaw, v, r, i, k_ref, d_ff)
            if self.lqr is not None:
                self.lqr.reset(self.lqr.delta_est)
        steer = max(-veh.MAX_STEER, min(veh.MAX_STEER, steer))
        if self.lqr is not None:
            self.cmd_hist = [steer] + self.cmd_hist[:-1]
            self.lqr.servo_update(self.cmd_hist[min(len(self.cmd_hist) - 1, int(c["lqr_nd"]))], c["ctrl_T"])
        return steer, v_cmd, dict(i=i, e_y=e_y, e_psi=e_psi, v_ref=v_ref)

    def _pursuit(self, x, y, yaw, v, r, i, k_ref, d_ff):
        """Low-speed pure pursuit (start from standstill)."""
        c = self.cfg
        ld = max(c["ld_min"], min(c["ld_max"], c["ld0"] + c["ld_k"] * v))
        j = self._ahead(i, x, y, ld)
        tx, ty = self.x[j], self.y[j]
        o2, _ = self.merge_offset(j)
        if o2 != 0.0:
            ps = self.psi[j]
            tx, ty = tx - math.sin(ps) * o2, ty + math.cos(ps) * o2
        dx, dy = tx - x, ty - y
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        kap = 2.0 * ly / max(lx * lx + ly * ly, 0.04)
        return math.atan(veh.WHEELBASE * kap)

    def _ahead(self, i, x, y, ld):
        """Index of the first line point at least ld from (x, y), searching forward."""
        n = int(ld / self.ds * 1.6) + 5
        ids = (i + np.arange(n)) % self.N
        d = np.hypot(self.x[ids] - x, self.y[ids] - y)
        k = np.flatnonzero(d >= ld)
        return int(ids[k[0]]) if k.size else int(ids[-1])
