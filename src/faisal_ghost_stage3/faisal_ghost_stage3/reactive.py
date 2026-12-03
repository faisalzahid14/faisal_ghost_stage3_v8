"""Footprint-aware reactive driving from LiDAR only (curvature-arc sampling).

For a fan of constant-curvature arcs the planner computes, in closed form, how
far the car body can travel along each arc before any LiDAR point enters its
swept band. It picks the arc with the most free travel (plus a centring and a
smoothness term) and the speed it can stop within. Used for the exploration lap
in practice, as the official-run fallback, and for recovery.
"""
import math

import numpy as np

from . import vehicle as veh


class ArcPlanner:
    def __init__(self, n_arcs=61, horizon=9.0, clearance=0.30, v_max=6.0,
                 a_lat=6.0, a_brake=6.0, min_speed=1.2):
        self.kappas = np.linspace(-veh.KAPPA_MAX * 0.97, veh.KAPPA_MAX * 0.97, n_arcs)
        self.horizon = horizon
        self.clearance = clearance          # body half width + margin, around the arc
        self.v_max = v_max
        self.a_lat = a_lat
        self.a_brake = a_brake
        self.min_speed = min_speed
        self.prev_kappa = 0.0
        self.last_free = horizon
        self.bias_kappa = None              # optional preferred curvature (rejoin a line)
        self.bias_weight = 0.0

    def free_lengths(self, px, py, clearance):
        """Free arc length (rear-axle path) for every candidate curvature.
        px, py: obstacle points in the rear-axle frame (x forward, y left)."""
        k = self.kappas[:, None]                       # (A,1)
        ak = np.abs(k)
        sgn = np.where(k >= 0.0, 1.0, -1.0)
        y = py[None, :] * sgn                          # mirror right turns to left turns
        x = np.broadcast_to(px[None, :], y.shape)
        straight = ak < 1e-3
        R = np.where(straight, 1e6, 1.0 / np.maximum(ak, 1e-6))
        dy = R - y
        dist = np.hypot(x, dy)
        lateral = np.where(straight, np.abs(y), np.abs(dist - R))
        theta = np.arctan2(x, dy)                      # angle swept from the start
        theta = np.where(theta < -0.35, theta + 2.0 * math.pi, theta)
        along = np.where(straight, x, R * theta)
        # Points inside the body's swept band, ahead of the rear axle.
        # The body extends FRONT_OVERHANG ahead of the reference: a point is hit
        # when the reference reaches (along - FRONT_OVERHANG).
        hit = (lateral < clearance) & (along > -0.05)
        reach = np.where(hit, along - veh.FRONT_OVERHANG, np.inf)
        # No nearby returns means no observed obstacle within the horizon.
        free = np.min(reach, axis=1, initial=np.inf)
        cap = np.where(straight[:, 0], self.horizon,
                       np.minimum(self.horizon, math.pi * R[:, 0] * 0.9))
        return np.clip(free, 0.0, cap), cap

    def gap_target(self, r, a):
        """Disparity extender: grow every near edge by the car's half width plus
        margin, then aim at the deepest remaining direction."""
        front = np.abs(a) <= math.radians(100.0)
        r = np.minimum(r[front].copy(), 15.0)
        a = a[front]
        inc = float(a[1] - a[0]) if a.size > 1 else 0.006
        half = self.clearance + 0.05
        ext = r.copy()
        d = np.diff(r)
        for j in np.flatnonzero(np.abs(d) > 0.25):
            if d[j] > 0:      # near on the left of j+1? near point is j, far side is j+1..
                near = r[j]
                n = int(math.ceil(math.atan2(half, max(near, 0.05)) / inc))
                lo, hi = j + 1, min(r.size, j + 1 + n)
                ext[lo:hi] = np.minimum(ext[lo:hi], near)
            else:
                near = r[j + 1]
                n = int(math.ceil(math.atan2(half, max(near, 0.05)) / inc))
                lo, hi = max(0, j + 1 - n), j + 1
                ext[lo:hi] = np.minimum(ext[lo:hi], near)
        best = float(np.max(ext))
        cand = np.flatnonzero(ext >= best - 0.15)
        # Deepest direction; among near-ties prefer the one closest to straight.
        k = int(cand[np.argmin(np.abs(a[cand]))])
        return float(a[k]), float(ext[k])

    def plan(self, ranges, angle_min, angle_inc, v_now, v_cap=None):
        r = np.asarray(ranges, dtype=np.float64)
        if (r.ndim != 1 or r.size == 0 or not math.isfinite(angle_min)
                or not math.isfinite(angle_inc) or angle_inc <= 0.0):
            return 0.0, 0.0, 0.0
        n = r.size
        ang = angle_min + angle_inc * np.arange(n)
        if not np.any(np.abs(ang) <= math.radians(100.0)):
            return 0.0, 0.0, 0.0
        # +inf is a valid no-return beam. NaN, negative and too-close readings
        # provide no clearance evidence; do not turn them into open space.
        r = np.where((r > 0.06) & ~np.isnan(r), np.minimum(r, 24.5), 0.0)
        tgt_a, tgt_r = self.gap_target(r, ang)
        sel = (np.abs(ang) < 2.0) & (r < 24.0)
        rr, aa = r[sel][::2], ang[sel][::2]
        px = rr * np.cos(aa) + veh.LIDAR_X
        py = rr * np.sin(aa)
        near = (px > -0.3) & (px < self.horizon + 1.0) & (np.abs(py) < self.horizon)
        px, py = px[near], py[near]
        # Pure pursuit (rear axle) to a point along the chosen gap direction.
        ld = max(1.2, min(tgt_r, 1.0 + 0.45 * max(v_now, 2.0)))
        tx = veh.LIDAR_X + ld * math.cos(tgt_a)
        ty = ld * math.sin(tgt_a)
        kap = 2.0 * ty / (tx * tx + ty * ty)
        if self.bias_kappa is not None and self.bias_weight > 0.0:
            w = min(1.0, self.bias_weight / 4.0)
            kap = (1.0 - w) * kap + w * self.bias_kappa
        kap = max(-self.kappas[-1], min(self.kappas[-1], kap))
        free, _ = self.free_lengths(px, py, self.clearance)
        j = int(np.argmin(np.abs(self.kappas - kap)))
        f = float(free[j])
        if f < 0.4:
            # The pursuit arc is blocked right ahead: take the freest arc instead.
            j = int(np.argmax(free - 0.3 * np.abs(self.kappas - kap)))
            kap, f = float(self.kappas[j]), float(free[j])
        kap = 0.7 * kap + 0.3 * self.prev_kappa
        self.prev_kappa = kap
        self.last_free = f
        vmax = self.v_max if v_cap is None else min(self.v_max, v_cap)
        v_corner = math.sqrt(self.a_lat / max(abs(kap), 1e-3))
        v_stop = math.sqrt(max(0.0, 2.0 * self.a_brake * max(0.0, min(f, tgt_r) - 0.4)))
        v = min(vmax, v_corner, v_stop)
        v = max(v, self.min_speed if f > 0.6 else 0.0)
        steer = math.atan(veh.WHEELBASE * kap)
        return steer, v, f
