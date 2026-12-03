"""Racing line from this run's own map: centreline extraction, minimum-curvature
QP inside the measured walls, and a time-optimal (forward/backward) speed profile.

Everything here is computed from the car's own LiDAR/odometry during the event.
"""
import math
import time

import numpy as np

from . import vehicle as veh

try:  # SciPy is on the platform; keep a degraded path if it ever is not.
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import distance_transform_edt
    HAVE_SCIPY = True
except Exception:  # pragma: no cover
    HAVE_SCIPY = False


# ---------------------------------------------------------------- geometry
def closed_length(xy):
    d = np.diff(np.vstack([xy, xy[:1]]), axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    return seg, float(seg.sum())


def resample_closed(xy, ds):
    seg, total = closed_length(xy)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(8, int(round(total / ds)))
    t = np.linspace(0.0, total, n, endpoint=False)
    ext = np.vstack([xy, xy[:1]])
    return np.column_stack([np.interp(t, s, ext[:, 0]), np.interp(t, s, ext[:, 1])])


def smooth_closed(a, sigma_pts):
    if sigma_pts <= 0.0:
        return a.copy()
    n = a.shape[0]
    half = int(min(n // 2 - 1, math.ceil(3.0 * sigma_pts)))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_pts) ** 2)
    k /= k.sum()
    out = np.zeros_like(a, dtype=np.float64)
    for j, w in zip(range(-half, half + 1), k):
        out += w * np.roll(a, -j, axis=0)
    return out


def tangents_normals(xy):
    d = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    t = d / np.maximum(np.hypot(d[:, 0], d[:, 1])[:, None], 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    return t, n


def dilate(mask, r=1):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            out |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def cast_widths(xy, nrm, occ, ox, oy, res, max_w=3.0, step=0.025):
    """Distance from each point to the first occupied cell along +normal (left)
    and -normal (right)."""
    k = np.arange(1, int(max_w / step) + 1) * step
    H, W = occ.shape
    out = []
    for sign in (1.0, -1.0):
        px = xy[:, 0:1] + sign * nrm[:, 0:1] * k[None, :]
        py = xy[:, 1:2] + sign * nrm[:, 1:2] * k[None, :]
        ix = ((px - ox) / res).astype(np.int64)
        iy = ((py - oy) / res).astype(np.int64)
        inside = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
        hit = np.zeros(ix.shape, dtype=bool)
        hit[inside] = occ[iy[inside], ix[inside]]
        first = np.where(hit.any(axis=1), np.argmax(hit, axis=1), k.size - 1)
        out.append(k[first])
    return out[0], out[1]


def clearance_along(xy, occ, ox, oy, res, radius):
    """Minimum distance (up to radius) from each point to an occupied cell."""
    r = int(math.ceil(radius / res))
    offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
            if dx * dx + dy * dy <= r * r]
    offs = np.array(offs)
    dist = np.hypot(offs[:, 0], offs[:, 1]) * res
    order = np.argsort(dist)
    offs, dist = offs[order], dist[order]
    H, W = occ.shape
    ix = ((xy[:, 0] - ox) / res).astype(np.int64)
    iy = ((xy[:, 1] - oy) / res).astype(np.int64)
    best = np.full(xy.shape[0], radius)
    for (dx, dy), d in zip(offs, dist):
        jx, jy = ix + dx, iy + dy
        inside = (jx >= 0) & (jy >= 0) & (jx < W) & (jy < H)
        h = np.zeros(xy.shape[0], dtype=bool)
        h[inside] = occ[jy[inside], jx[inside]]
        best = np.where(h & (d < best), d, best)
    return best


# ---------------------------------------------------------------- centreline
class Field:
    """Distance-to-nearest-wall field of this run's own wall map."""

    def __init__(self, occ, ox, oy, res):
        self.ox, self.oy, self.res = ox, oy, res
        self.H, self.W = occ.shape
        occ = dilate(occ, 1)   # close sub-cell gaps between LiDAR hits
        if HAVE_SCIPY:
            self.d = distance_transform_edt(~occ).astype(np.float32) * res + 0.5 * res
        else:  # pragma: no cover - coarse fallback
            self.d = np.where(occ, 0.0, 5.0).astype(np.float32)

    def at(self, x, y):
        """Bilinear distance lookup; outside the map counts as a wall."""
        fx = (np.asarray(x) - self.ox) / self.res - 0.5
        fy = (np.asarray(y) - self.oy) / self.res - 0.5
        ix = np.floor(fx).astype(np.int64)
        iy = np.floor(fy).astype(np.int64)
        ax, ay = fx - ix, fy - iy
        ok = (ix >= 0) & (iy >= 0) & (ix < self.W - 1) & (iy < self.H - 1)
        ix, iy = np.clip(ix, 0, self.W - 2), np.clip(iy, 0, self.H - 2)
        d = self.d
        v = ((1 - ax) * (1 - ay) * d[iy, ix] + ax * (1 - ay) * d[iy, ix + 1]
             + (1 - ax) * ay * d[iy + 1, ix] + ax * ay * d[iy + 1, ix + 1])
        return np.where(ok, v, 0.0)


def free_interval(field, c, n, thresh, reach=1.6, step=0.02):
    """For each point, the interval of normal offsets [lo, hi] connected to the
    point (or to its nearest admissible offset) where wall distance >= thresh.
    Never crosses a wall."""
    offs = np.arange(-reach, reach + 1e-9, step)
    M = offs.size
    c0 = int(np.argmin(np.abs(offs)))
    d = field.at(c[:, 0:1] + n[:, 0:1] * offs[None, :], c[:, 1:2] + n[:, 1:2] * offs[None, :])
    ok = d >= thresh
    N = c.shape[0]
    lo = np.zeros(N)
    hi = np.zeros(N)
    valid = np.ones(N, dtype=bool)
    for i in range(N):
        row = ok[i]
        j = c0
        if not row[j]:
            cand = np.flatnonzero(row)
            if cand.size == 0:
                valid[i] = False
                continue
            j = int(cand[np.argmin(np.abs(cand - c0))])
            if abs(j - c0) * step > 0.6:
                valid[i] = False
                continue
        a = j
        while a > 0 and row[a - 1]:
            a -= 1
        b = j
        while b < M - 1 and row[b + 1]:
            b += 1
        lo[i], hi[i] = offs[a], offs[b]
    return lo, hi, valid, d[:, c0]


def centreline(path_xy, field, ds=0.25, iters=10):
    """Elastic band on the distance field: each point slides along its normal
    to the medial ridge (largest wall distance) inside its own free interval."""
    c = resample_closed(path_xy, ds)
    c = smooth_closed(c, 1.0 / ds)
    offs = np.arange(-1.2, 1.2 + 1e-9, 0.04)
    c0 = int(np.argmin(np.abs(offs)))
    for it in range(iters):
        _, n = tangents_normals(c)
        d = field.at(c[:, 0:1] + n[:, 0:1] * offs[None, :], c[:, 1:2] + n[:, 1:2] * offs[None, :])
        # Mask everything beyond the first wall on each side.
        wall = d < 0.06
        right = wall[:, c0:]
        k1 = np.where(right.any(axis=1), np.argmax(right, axis=1), right.shape[1])
        left = wall[:, :c0 + 1][:, ::-1]
        k2 = np.where(left.any(axis=1), np.argmax(left, axis=1), left.shape[1])
        idx = np.arange(offs.size)[None, :]
        inside = (idx < c0 + k1[:, None]) & (idx > c0 - k2[:, None])
        score = np.where(inside, d - 0.02 * np.abs(offs)[None, :], -1.0)
        step = offs[np.argmax(score, axis=1)]
        step = np.where(score.max(axis=1) > 0, step, 0.0)
        c = c + n * (0.6 * step)[:, None]
        c = smooth_closed(resample_closed(c, ds), (0.8 if it < iters - 2 else 0.4) / ds)
    _, n = tangents_normals(c)
    w = field.at(c[:, 0], c[:, 1])
    return c, n, w, w


# ---------------------------------------------------------------- min curvature
def _qp_box_admm(Q, q, lb, ub, rho=0.05, iters=4000, tol=1e-5, x0=None):
    """min 0.5 x'Qx + q'x  s.t. lb <= x <= ub  (ADMM, one sparse factorisation)."""
    N = q.size
    K = splu((Q + rho * sparse.identity(N)).tocsc())
    z = np.clip(np.zeros(N) if x0 is None else x0, lb, ub)
    u = np.zeros(N)
    x = z.copy()
    for k in range(iters):
        x = K.solve(rho * (z - u) - q)
        xh = 1.6 * x - 0.6 * z
        z_old = z
        z = np.clip(xh + u, lb, ub)
        u = u + xh - z
        if k % 25 == 0:
            r_p = np.max(np.abs(x - z))
            r_d = rho * np.max(np.abs(z - z_old))
            if r_p < tol and r_d < tol:
                break
    return z, k


def min_curvature(c, n, lb, ub, w_len=0.0):
    N = c.shape[0]
    bad = lb > ub
    mid = 0.5 * (lb + ub)
    lb = np.where(bad, mid, lb)
    ub = np.where(bad, mid, ub)
    if not HAVE_SCIPY:
        return np.clip(np.zeros(N), lb, ub)
    i = np.arange(N)
    D2 = sparse.csr_matrix((np.concatenate([np.ones(N), -2 * np.ones(N), np.ones(N)]),
                            (np.concatenate([i, i, i]),
                             np.concatenate([(i - 1) % N, i, (i + 1) % N]))), shape=(N, N))
    Nx, Ny = sparse.diags(n[:, 0]), sparse.diags(n[:, 1])
    blocks = [D2 @ Nx, D2 @ Ny]
    rhs = [-(D2 @ c[:, 0]), -(D2 @ c[:, 1])]
    if w_len > 0.0:
        D1 = sparse.csr_matrix((np.concatenate([-np.ones(N), np.ones(N)]),
                                (np.concatenate([i, i]), np.concatenate([i, (i + 1) % N]))), shape=(N, N))
        sw = math.sqrt(w_len)
        blocks += [sw * (D1 @ Nx), sw * (D1 @ Ny)]
        rhs += [-sw * (D1 @ c[:, 0]), -sw * (D1 @ c[:, 1])]
    A = sparse.vstack(blocks).tocsr()
    b = np.concatenate(rhs)
    scale = 1.0 / max(1e-9, float(np.max(np.abs(A).sum(axis=1))))
    Q = (A.T @ A) * scale * scale * 1e2
    q = -(A.T @ b) * scale * scale * 1e2
    x, _ = _qp_box_admm(Q, q, lb, ub)
    return x


# ---------------------------------------------------------------- line + profile
def spline_closed(xy, ds):
    """Uniform arc-length samples, heading and curvature of a closed curve."""
    seg, total = closed_length(xy)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    ext = np.vstack([xy, xy[:1]])
    n = int(round(total / ds))
    t = np.linspace(0.0, total, n, endpoint=False)
    if HAVE_SCIPY:
        sx = CubicSpline(s, ext[:, 0], bc_type="periodic")
        sy = CubicSpline(s, ext[:, 1], bc_type="periodic")
        x, y = sx(t), sy(t)
        dx, dy = sx(t, 1), sy(t, 1)
        ddx, ddy = sx(t, 2), sy(t, 2)
    else:  # pragma: no cover
        x, y = np.interp(t, s, ext[:, 0]), np.interp(t, s, ext[:, 1])
        p = np.column_stack([x, y])
        d1 = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / (2 * ds)
        d2 = (np.roll(p, -1, 0) - 2 * p + np.roll(p, 1, 0)) / ds ** 2
        dx, dy, ddx, ddy = d1[:, 0], d1[:, 1], d2[:, 0], d2[:, 1]
    sp = np.maximum(np.hypot(dx, dy), 1e-9)
    kappa = (dx * ddy - dy * ddx) / sp ** 3
    psi = np.arctan2(dy, dx)
    return np.column_stack([x, y]), psi, kappa, total


def speed_profile(kappa, ds, v_top, a_lat, a_acc, a_brk, steer_rate_frac=0.6,
                  combined=0.5, v_floor=1.5, corner_frac=0.55, ay_blend=3.0, steer_frac=0.85,
                  scale=None, accel_frac=1.6):
    """Forward/backward time-optimal pass with this car's physics:
    - lateral limit a_lat and steering-angle limit at coasting;
    - braking: full on straights, limited in corners so the steering gain stays
      >= corner_frac of its coasting value (no spin-inducing trail braking);
    - acceleration: limited so the steering demand never saturates."""
    N = kappa.size
    ak = np.maximum(np.abs(kappa), 1e-4)
    steer_cap = steer_frac * veh.MAX_STEER
    v_lim = np.minimum(v_top, np.sqrt(a_lat / ak))
    # Steering angle at coasting: G(v,0) * kappa <= steer_cap.
    vg = np.arange(0.5, v_top + 0.01, 0.25)
    gg = np.array([veh.steer_gain(v, 0.0) for v in vg])
    for i in np.flatnonzero(ak > 0.05):
        okv = vg[gg * ak[i] <= steer_cap]
        v_lim[i] = min(v_lim[i], okv[-1] if okv.size else 0.5)
    dk = np.abs(np.roll(kappa, -1) - np.roll(kappa, 1)) / (2 * ds)
    dk = smooth_closed(dk[:, None], 2.0)[:, 0]
    v_sr = steer_rate_frac * veh.MAX_STEER_RATE / (np.maximum(gg.min(), 0.33) * np.maximum(dk, 1e-4))
    v_lim = np.maximum(v_floor, np.minimum(v_lim, v_sr))
    if scale is not None:
        v_lim = np.maximum(v_floor, v_lim * scale)
    v = v_lim.copy()

    def brake_allow(vv, k):
        return veh.brake_limit(vv, k, a_brk, corner_frac, ay_blend)

    for _ in range(2):  # forward (acceleration), wrapping around the loop
        for j in range(N):
            vv = v[j - 1]
            a = veh.accel_limit(vv, kappa[j - 1], a_acc, accel_frac, ay_blend)
            if abs(kappa[j - 1]) > 0.05:
                a = min(a, max(0.3, veh.max_accel_steer_fast(vv, kappa[j - 1], steer_cap)))
            v[j] = min(v[j], math.sqrt(vv * vv + 2.0 * a * ds))
    for _ in range(2):  # backward (braking)
        for j in range(N - 1, -1, -1):
            i1 = (j + 1) % N
            vv = v[i1]
            a = brake_allow(vv, kappa[i1])
            v[j] = min(v[j], math.sqrt(vv * vv + 2.0 * a * ds))
    return v, v_lim


def lap_time(v, ds):
    return float(np.sum(ds / np.maximum(v, 0.1)))


def build_raceline(path_xy, occ, ox, oy, res, cfg, log=print):
    """path_xy: closed driven loop (own odometry). occ: own wall-hit mask."""
    t0 = time.time()
    # Trim both ends so the seam is bridged by a gentle straight, not a jog.
    seg = np.hypot(*np.diff(path_xy, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = (cum > 2.0) & (cum < cum[-1] - 2.0)
    if np.count_nonzero(keep) > 50:
        path_xy = path_xy[keep]
    field = Field(occ, ox, oy, res)
    c, n, w, _ = centreline(path_xy, field)
    log(f"centreline: {c.shape[0]} pts, {closed_length(c)[1]:.1f} m, half-width "
        f"min {np.min(w):.2f} med {np.median(w):.2f} m ({time.time() - t0:.1f} s)")
    margin = cfg["margin"]
    ds = cfg.get("ds", 0.1)
    ref = c
    for it in range(int(cfg.get("qp_iters", 4))):
        _, n = tangents_normals(ref)
        lo, hi, valid, _ = free_interval(field, ref, n, margin)
        lo = np.where(valid, lo, 0.0)
        hi = np.where(valid, hi, 0.0)
        if it > 0:  # trust region: re-linearised steps stay local
            lo, hi = np.maximum(lo, -0.5), np.minimum(hi, 0.5)
        alpha = min_curvature(ref, n, np.minimum(lo, 0.0), np.maximum(hi, 0.0), w_len=cfg.get("w_len", 0.0))
        line = ref + n * alpha[:, None]
        ref = resample_closed(line, 0.25)
    xy, psi, kappa, total = spline_closed(line, ds)
    clr = field.at(xy[:, 0], xy[:, 1])
    kappa = smooth_closed(kappa[:, None], 1.0)[:, 0]
    v, v_lim = speed_profile(kappa, ds, cfg["v_top"], cfg["a_lat"], cfg["a_acc"], cfg["a_brk"],
                             cfg.get("steer_rate_frac", 0.6), cfg.get("combined", 0.5),
                             corner_frac=cfg.get("corner_frac", 0.55), ay_blend=cfg.get("ay_blend", 3.0),
                             steer_frac=cfg.get("steer_frac", 0.85), accel_frac=cfg.get("accel_frac", 1.6))
    T = lap_time(v, ds)
    log(f"raceline: {total:.1f} m, |kappa|max {np.max(np.abs(kappa)):.2f}, min wall clearance "
        f"{np.min(clr):.2f} m, predicted lap {T:.2f} s, vmax {np.max(v):.1f}, "
        f"built in {time.time() - t0:.1f} s")
    return dict(x=xy[:, 0], y=xy[:, 1], psi=psi, kappa=kappa, v=v, clr=clr,
                ds=np.array(ds), length=np.array(total), t_pred=np.array(T),
                scale=np.ones(xy.shape[0]))


def check_raceline(rl, min_clear=0.18, max_kappa=None):
    """Reject malformed persistence before any tracker state is changed."""
    if max_kappa is None:
        max_kappa = veh.KAPPA_MAX * 0.95
    vectors = ("x", "y", "psi", "kappa", "v", "clr")
    for key in (*vectors, "ds", "length"):
        if key not in rl:
            return False, f"missing {key}"
    n = np.asarray(rl["x"]).size
    if not 200 <= n <= 100000:
        return False, "line size out of bounds"
    for key in (*vectors, "scale", "v_lim"):
        if key not in rl:
            continue
        a = np.asarray(rl[key])
        if (a.shape != (n,) or a.dtype.kind not in "fiu"
                or not np.all(np.isfinite(a))):
            return False, f"invalid {key}: expected matching finite numeric vector"
    for key in ("ds", "length"):
        a = np.asarray(rl[key])
        if (a.shape != () or a.dtype.kind not in "fiu"
                or not np.isfinite(a) or float(a) <= 0.0):
            return False, f"invalid {key}: expected positive finite scalar"
    ds, length = float(rl["ds"]), float(rl["length"])
    if ds > 0.5 or not math.isclose(ds * n, length, rel_tol=0.02):
        return False, "inconsistent line spacing or length"
    if np.any(rl["v"] <= 0.0) or np.any(rl["v"] > veh.V_MAX):
        return False, "speed out of bounds"
    if "v_lim" in rl and (np.any(rl["v_lim"] <= 0.0) or np.any(rl["v_lim"] > veh.V_MAX)):
        return False, "speed limit out of bounds"
    if "scale" in rl and (np.any(rl["scale"] <= 0.0) or np.any(rl["scale"] > 1.0)):
        return False, "learned scale out of bounds"
    x, y = rl["x"], rl["y"]
    d = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    if np.max(d) > 0.5 or np.min(d) <= 1e-8:
        return False, "gap in line"
    if not math.isclose(float(d.sum()), length, rel_tol=0.05):
        return False, "line geometry does not match stored length"
    if float(np.min(rl["clr"])) < min_clear:
        return False, f"line too close to a wall ({float(np.min(rl['clr'])):.2f} m)"
    if float(np.max(np.abs(rl["kappa"]))) > max_kappa:
        return False, f"curvature {float(np.max(np.abs(rl['kappa']))):.2f} too tight"
    return True, "ok"
