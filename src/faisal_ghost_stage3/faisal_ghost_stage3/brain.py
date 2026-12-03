"""Ghost V8 decision core (ROS-free, so it can be tested off-line).

States
  EXPLORE  reactive arc planner + own wall map + path recording until the loop closes
  LINE     racing line tracking with LiDAR supervision
  REJOIN   reactive driving biased back onto the racing line
  RECOVER  short reverse manoeuvre after a stall/contact

Practice: explore one lap, build the line, save it at once, race it for the
remaining laps while learning per-segment speed scales, re-save after each lap.
Official run: load the practice line (read-only). If it is missing or invalid,
run the practice pipeline in-memory/TMP instead (still drives, still learns).
"""
import json
import math
import os
import threading
import time

import numpy as np

from . import vehicle as veh
from .mapping import HitGrid
from .planner import build_raceline, check_raceline, speed_profile, smooth_closed
from .reactive import ArcPlanner
from .tracker import Tracker, wrap

LINE_FILE = "v8_raceline.npz"
DATA_LIMIT = 50_000_000

DEFAULTS = dict(
    # racing line / speed profile
    margin=0.45, v_top=12.0, a_lat=10.0, a_acc=6.0, a_brk=5.0, a_brk_max=7.0, speed_hold=0.02, lat_est=0.03, steer_rate_frac=0.6,
    combined=0.3, w_len=0.0, qp_iters=4, ds=0.1,
    # tracking
    tau=0.04, t_speed=0.06, kv=3.0, merge_m=6.0, k_r=0.02, corner_frac=0.3, ay_blend=3.0, steer_frac=0.70, steer_frac_trk=0.8, accel_frac=3.0, ld0=0.6, ld_k=0.15, ld_min=0.9, ld_max=3.5, t_ff=0.08,
    use_lqr=1.0, v_lqr=2.5, ctrl_T=0.02, lqr_nd=2, q_y=30.0, q_psi=8.0, q_r=0.05, r_u=10.0,
    # exploration (reactive)
    explore_vmax=4.0, explore_alat=3.5, explore_abrk=5.0, explore_clear=0.36,
    # supervisor
    sup_brake=7.0, rejoin_ey=0.75, rejoin_epsi=0.9,
    # practice learning
    learn=1.0,
)


def _atomic_save_npz(path, arrays):
    # Include ZIP headers and the old file while its replacement is written.
    estimate = sum(np.asarray(a).nbytes for a in arrays.values()) + 4096 * len(arrays)
    used = sum(os.path.getsize(os.path.join(root, name))
               for root, _, names in os.walk(os.path.dirname(path)) for name in names)
    if used + estimate > DATA_LIMIT:
        raise ValueError("save would exceed the 50 MB data budget")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


class Brain:
    def __init__(self, mode="race", data_dir="", tmp_dir="", log=print, **overrides):
        self.cfg = dict(DEFAULTS)
        for k, v in overrides.items():
            if k in self.cfg:
                self.cfg[k] = float(v)
        self.mode = mode if mode in ("practice", "race") else "race"
        self.data_dir = data_dir or ""
        self.tmp_dir = tmp_dir or ""
        self.log = log
        # Where this run may write what it learns.
        self.store_dir = self.data_dir if self.mode == "practice" else self.tmp_dir
        self.state = "EXPLORE"
        self.pose = None
        self.vel = (0.0, 0.0, 0.0)
        self.t = 0.0
        self.t_start = None
        self.status = ""
        self.lap_count = 0
        self.collision = False
        self.collisions = 0
        c = self.cfg
        self.reactive = ArcPlanner(v_max=c["explore_vmax"], a_lat=c["explore_alat"],
                                   a_brake=c["explore_abrk"], clearance=c["explore_clear"])
        self.grid = None
        self.path = []
        self.travel = 0.0
        self.start_ref = None
        self.prev_lon = None
        self.build_thread = None
        self.build_result = None
        self.learn_thread = None
        self.learn_result = None
        self.build_attempts = 0
        self.rl = None
        self.tracker = None
        self.v_lim = None
        self.scale = None
        self.lap_stats = None
        self.own_laps = 0
        self.progress = 0
        self.last_idx = None
        self.recover_until = 0.0
        self.recover_steer = 0.0
        self.stall_since = None
        self.last_cmd = (0.0, 0.0)
        self.last_log = -10.0
        self.min_clear_lap = 9.0
        self.loaded = False
        self.merge_pending = False
        if self.mode == "race":
            self._try_load()
        self.log(f"Ghost V8 mode={self.mode} data={self.data_dir or '-'} "
                 f"state={self.state} {'line loaded' if self.loaded else 'no line: explore + learn'}")

    # ------------------------------------------------------------ persistence
    def _try_load(self):
        if not self.data_dir:
            return
        p = os.path.join(self.data_dir, LINE_FILE)
        if not os.path.isfile(p):
            self.log("no practice line in DATA; reactive start, will learn the track this run")
            return
        try:
            if os.path.getsize(p) > DATA_LIMIT:
                raise ValueError("practice file exceeds 50 MB")
            with np.load(p, allow_pickle=False) as z:
                keys = ("x", "y", "psi", "kappa", "v", "clr", "ds", "length", "scale", "v_lim")
                rl = {k: np.array(z[k]) for k in keys if k in z.files}
            ok, why = check_raceline(rl)
            if not ok:
                self.log(f"practice line rejected: {why}")
                return
            self._activate(rl, source="DATA")
            self.loaded = True
        except Exception as ex:  # corrupt / partial file: never crash
            self.log(f"practice line unreadable ({type(ex).__name__}: {ex}); reactive start")

    def _save(self, why):
        if not self.store_dir or self.rl is None:
            return
        try:
            out = dict(self.rl)
            out["v"] = self.tracker.v_ref.copy()
            out["scale"] = self.scale.copy()
            out["v_lim"] = self.v_lim.copy()
            _atomic_save_npz(os.path.join(self.store_dir, LINE_FILE), out)
            self.log(f"saved racing line ({why}) -> {self.store_dir}")
        except Exception as ex:
            self.log(f"save failed ({type(ex).__name__}: {ex})")

    def _activate(self, rl, source):
        # Construct everything locally so a failed load leaves reactive driving
        # intact rather than retaining a half-initialised line/tracker.
        tracker = Tracker(rl, self.cfg)
        n = rl["x"].size
        scale = np.array(rl["scale"], dtype=np.float64) if "scale" in rl and rl["scale"].size == n \
            else np.ones(n)
        if "v_lim" in rl and rl["v_lim"].size == n:
            v_lim = np.array(rl["v_lim"], dtype=np.float64)
        else:
            _, v_lim = self._profile(rl["kappa"], float(rl["ds"]))
        tracker.set_speed(np.array(rl["v"], dtype=np.float64))
        self.rl, self.tracker = rl, tracker
        self.scale, self.v_lim = scale, v_lim
        self.lap_stats = self._new_stats(n)
        self.state = "LINE"
        if self.pose is not None:
            self.tracker.start_merge(*self.pose, self.cfg["merge_m"])
        else:
            self.merge_pending = True
        self.log(f"racing line active from {source}: {float(rl['length']):.1f} m, "
                 f"profile lap {float(np.sum(float(rl['ds']) / np.maximum(self.tracker.v_ref, .1))):.2f} s")

    @staticmethod
    def _new_stats(n):
        return dict(ey=np.zeros(n), clear=np.full(n, 9.0), hit=np.zeros(n, dtype=bool))

    # ------------------------------------------------------------ inputs
    def on_status(self, s):
        self.status = s

    def on_lap_count(self, n):
        self.lap_count = int(n)

    def on_collision(self, c):
        c = bool(c)
        if c and not self.collision:
            self.collisions += 1
            self.log(f"contact {self.collisions} in state {self.state}")
            if self.state == "LINE" and self.tracker is not None and self.tracker.idx is not None:
                self.lap_stats["hit"][self.tracker.idx] = True
        self.collision = c

    def on_odom(self, t, x, y, yaw, vx, vy, r):
        self.t = t
        if self.t_start is None:
            self.t_start = t
        self.pose = (x, y, yaw)
        self.vel = (vx, vy, r)
        if self.start_ref is None:
            self.start_ref = (x, y, math.cos(yaw), math.sin(yaw))
            self.grid = HitGrid(x, y)
        if self.rl is None:
            self._record(x, y, yaw, vx)

    def _record(self, x, y, yaw, vx):
        if vx < 0.2:
            return
        if self.path:
            px, py = self.path[-1]
            d = math.hypot(x - px, y - py)
            if d < 0.1:
                return
            if (x - px) * math.cos(yaw) + (y - py) * math.sin(yaw) < 0.0:
                return
            self.travel += d
        self.path.append((x, y))
        # Loop closure: crossing the start gate forward after a long drive.
        sx, sy, tx, ty = self.start_ref
        lon = (x - sx) * tx + (y - sy) * ty
        lat = -(x - sx) * ty + (y - sy) * tx
        if (self.prev_lon is not None and self.prev_lon < 0.0 <= lon and abs(lat) < 2.5
                and self.travel > 40.0 and self.build_thread is None and self.build_result is None
                and self.build_attempts < 4):
            self._start_build()
        self.prev_lon = lon

    def _start_build(self):
        from . import planner as _p
        if not _p.HAVE_SCIPY:
            if self.build_attempts == 0:
                self.log("SciPy unavailable: racing line disabled, reactive driving only")
            self.build_attempts = 99
            return
        path = np.array(self.path, dtype=np.float64)
        self.build_attempts += 1
        self.log(f"loop closed after {self.travel:.1f} m ({path.shape[0]} pts); building racing line")
        occ, ox, oy = self.grid.crop(path[:, 0], path[:, 1])
        cfg = dict(self.cfg)
        cfg["margin"] = self.cfg["margin"] + 0.04 * (self.build_attempts - 1)

        def work():
            try:
                rl = build_raceline(path, occ, ox, oy, self.grid.res, cfg, log=self.log)
                ok, why = check_raceline(rl)
                self.build_result = (rl, ok, why)
            except Exception as ex:
                self.build_result = (None, False, f"{type(ex).__name__}: {ex}")

        self.build_thread = threading.Thread(target=work, daemon=True)
        self.build_thread.start()
        # Next lap starts recording afresh (used if this build fails).
        self.path = [self.path[-1]]
        self.travel = 0.0

    # ------------------------------------------------------------ main step
    def on_scan(self, t, ranges, angle_min, angle_inc):
        if self.pose is None:
            return 0.0, 0.0
        x, y, yaw = self.pose
        vx, vy, r = self.vel
        v = math.hypot(vx, vy)
        ranges = np.asarray(ranges, dtype=np.float64)
        if (ranges.ndim != 1 or ranges.size == 0 or not math.isfinite(angle_min)
                or not math.isfinite(angle_inc) or angle_inc <= 0.0):
            return 0.0, 0.0
        if self.rl is None and self.grid is not None:
            self.grid.add_scan(x, y, yaw, ranges, angle_min, angle_inc)
        self._poll_build()
        self._poll_learn()
        # Body clearance from the scan (rear-axle frame).
        ang = angle_min + angle_inc * np.arange(ranges.size)
        ok = np.isfinite(ranges) & (ranges > 0.06) & (ranges < 6.0)
        px = ranges[ok] * np.cos(ang[ok]) + veh.LIDAR_X
        py = ranges[ok] * np.sin(ang[ok])
        ddx = np.maximum(0.0, np.maximum(px - veh.FRONT_OVERHANG, -veh.REAR_OVERHANG - px))
        ddy = np.maximum(0.0, np.abs(py) - veh.HALF_WIDTH)
        body_clear = float(np.min(np.hypot(ddx, ddy))) if px.size else 9.0

        steer, speed = self._step(t, x, y, yaw, vx, vy, r, v, ranges, angle_min, angle_inc,
                                  px, py, body_clear)
        steer = float(max(-veh.MAX_STEER, min(veh.MAX_STEER, steer)))
        speed = float(max(-2.0, min(veh.V_MAX, speed)))
        # Stall detection (wall contact / boxed in).
        if self.state != "RECOVER":
            if v < 0.25 and (t - (self.t_start if self.t_start is not None else t)) > 2.0:
                if self.stall_since is None:
                    self.stall_since = t
                elif t - self.stall_since > (0.6 if speed > 0.8 else 1.0):
                    self._begin_recover(t, steer, py, px)
            else:
                self.stall_since = None
        self.last_cmd = (steer, speed)
        if t - self.last_log >= 1.0:
            self.last_log = t
            extra = ""
            if self.tracker is not None and self.tracker.idx is not None:
                extra = f" i={self.tracker.idx}/{self.tracker.N}"
            self.log(f"t={t - (self.t_start if self.t_start is not None else t):6.1f} {self.state:7s} v={v:5.2f} cmd={speed:5.2f} "
                     f"steer={steer:+.3f} clear={body_clear:.2f}{extra} laps={self.lap_count}")
        return steer, speed

    def _poll_build(self):
        if self.build_result is None:
            return
        rl, ok, why = self.build_result
        self.build_result = None
        self.build_thread = None
        if ok:
            try:
                self._activate(rl, source="this run")
            except Exception as ex:
                self.log(f"line activation failed ({type(ex).__name__}: {ex}); keep exploring")
                return
            self._save("line built")
            if self.state == "LINE":
                # Join only where the reactive path meets the line.
                self.state = "REJOIN"
        else:
            self.log(f"racing line not usable ({why}); keep exploring, retry next lap")
            if self.build_attempts >= 4:
                self.log("giving up on line building; reactive driving only")
                self.build_attempts = 99

    def _begin_recover(self, t, steer, py, px):
        self.state_before = self.state
        self.state = "RECOVER"
        self.recover_until = t + 0.9
        # Reverse while steering towards the more open side behind.
        left = np.sum((py > 0) & (np.abs(px) < 1.0) & (np.abs(py) < 0.6))
        right = np.sum((py < 0) & (np.abs(px) < 1.0) & (np.abs(py) < 0.6))
        self.recover_steer = -0.35 if left > right else 0.35
        if abs(steer) > 0.05:
            self.recover_steer = -math.copysign(0.35, steer)
        self.stall_since = None
        self.log("stalled: reversing to recover")

    def _step(self, t, x, y, yaw, vx, vy, r, v, ranges, amin, ainc, px, py, body_clear):
        c = self.cfg
        if self.state == "RECOVER":
            if t < self.recover_until:
                return self.recover_steer, -1.2
            self.state = "REJOIN" if self.rl is not None else "EXPLORE"
            self.reactive.prev_kappa = 0.0
        if self.state == "EXPLORE":
            steer, speed, _ = self.reactive.plan(ranges, amin, ainc, v)
            return steer, speed
        # LINE / REJOIN
        tr = self.tracker
        if self.merge_pending:
            self.merge_pending = False
            tr.start_merge(x, y, yaw, c["merge_m"])
        i, e_y, e_psi = tr.errors(x, y, yaw)
        if self.state == "REJOIN":
            if abs(e_y) < 0.2 and abs(e_psi) < 0.25:
                self.state = "LINE"
                tr.start_merge(x, y, yaw, self.cfg["merge_m"])
                self.log(f"on the racing line (e_y={e_y:+.2f}, e_psi={e_psi:+.2f})")
            else:
                # Pure-pursuit curvature towards the line 2.5 m ahead as a bias.
                j = (i + int(2.5 / tr.ds)) % tr.N
                dx, dy = tr.x[j] - x, tr.y[j] - y
                lx = math.cos(yaw) * dx + math.sin(yaw) * dy
                ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
                kap = 2.0 * ly / max(lx * lx + ly * ly, 0.5)
                self.reactive.bias_kappa = kap
                self.reactive.bias_weight = 1.2
                steer, speed, _ = self.reactive.plan(ranges, amin, ainc, v, v_cap=c["explore_vmax"])
                self.reactive.bias_weight = 0.0
                return steer, speed
        if abs(e_y) > c["rejoin_ey"] or abs(e_psi) > c["rejoin_epsi"]:
            self.log(f"off line (e_y={e_y:.2f}, e_psi={e_psi:.2f}); rejoining")
            self.state = "REJOIN"
            self.reactive.prev_kappa = 0.0
            return self.last_cmd[0], min(self.last_cmd[1], 3.0)
        steer, v_cmd, info = tr.control(x, y, yaw, vx, vy, r)
        i = info["i"]
        # Supervisor: anything on the line ahead within stopping distance?
        v_allow = self._line_blocked(i, x, y, yaw, px, py, v)
        if v_allow is not None and v_allow < v_cmd:
            v_cmd = min(v_cmd, max(0.0, veh.speed_command_for_accel(v, -c["sup_brake"], v_allow)
                                   if v > v_allow else v_allow))
        self._learn(i, e_y, body_clear)
        return steer, v_cmd

    def _line_blocked(self, i, x, y, yaw, px, py, v):
        tr = self.tracker
        dist = v * v / (2.0 * self.cfg["sup_brake"]) + 2.0
        m = int(dist / tr.ds)
        ids = (i + np.arange(0, m, 3)) % tr.N
        cy, sy = math.cos(yaw), math.sin(yaw)
        dx, dy = tr.x[ids] - x, tr.y[ids] - y
        lx = cy * dx + sy * dy
        ly = -sy * dx + cy * dy
        sel = (px > 0.2) & (px < dist + 1.0)
        if not np.any(sel):
            return None
        qx, qy = px[sel][::2], py[sel][::2]
        d2 = (lx[:, None] - qx[None, :]) ** 2 + (ly[:, None] - qy[None, :]) ** 2
        near = d2 < (veh.HALF_WIDTH + 0.06) ** 2
        if not np.any(near):
            return None
        k = int(np.argmax(near.any(axis=1)))
        s_block = k * 3 * tr.ds
        return math.sqrt(max(0.0, 2.0 * self.cfg["sup_brake"] * max(0.0, s_block - 0.7)))

    def _learn(self, i, e_y, body_clear):
        st = self.lap_stats
        st["ey"][i] = max(st["ey"][i], abs(e_y))
        st["clear"][i] = min(st["clear"][i], body_clear)
        if self.last_idx is not None:
            step = i - self.last_idx
            if step < -self.tracker.N // 2:
                step += self.tracker.N
            if 0 < step < 200:
                self.progress += step
        if self.last_idx is not None and self.last_idx > 0.9 * self.tracker.N and i < 0.1 * self.tracker.N \
                and self.progress > 0.8 * self.tracker.N:
            self.own_laps += 1
            self.progress = 0
            self._end_of_lap()
        self.last_idx = i

    def _end_of_lap(self):
        st = self.lap_stats
        n = self.tracker.N
        ds = self.tracker.ds
        worst_clear = float(np.min(st["clear"]))
        worst_ey = float(np.max(st["ey"]))
        hits = int(np.sum(st["hit"]))
        self.log(f"own lap {self.own_laps}: max|e_y| {worst_ey:.2f} m, min body clearance "
                 f"{worst_clear:.2f} m, contacts {hits}")
        if self.cfg["learn"] > 0.0:
            factor = np.ones(n)
            idx = np.arange(n)

            def penalise(where, f, before_m, after_m):
                for j in np.flatnonzero(where):
                    lo, hi = int(before_m / ds), int(after_m / ds)
                    ids = (j + np.arange(-lo, hi + 1)) % n
                    factor[ids] = np.minimum(factor[ids], f)

            penalise(st["hit"], 0.85, 8.0, 2.0)
            penalise(st["clear"] < 0.06, 0.93, 6.0, 1.0)
            penalise(st["ey"] > 0.30, 0.95, 6.0, 1.0)
            if np.any(factor < 1.0) and self.learn_thread is None:
                self.scale = np.maximum(0.5, self.scale * factor)
                slowed = int(np.sum(factor < 1.0) * ds)
                lap_no = self.own_laps

                def work():
                    try:
                        v, _ = self._profile_from_scale()
                        self.learn_result = (v, slowed, lap_no)
                    except Exception as ex:
                        self.log(f"profile update failed ({type(ex).__name__}: {ex})")
                        self.learn_result = None
                        self.learn_thread = None

                self.learn_thread = threading.Thread(target=work, daemon=True)
                self.learn_thread.start()
                self.lap_stats = self._new_stats(n)
                return   # saved once the new profile is in use
            del idx
        self.lap_stats = self._new_stats(n)
        self._save(f"after own lap {self.own_laps}")

    def _poll_learn(self):
        if self.learn_result is None:
            return
        v, slowed, lap_no = self.learn_result
        self.learn_result = None
        self.learn_thread = None
        self.tracker.set_speed(v)
        ds = self.tracker.ds
        self.log(f"learned: slowed {slowed} m of track; profile lap {float(np.sum(ds / np.maximum(v, .1))):.2f} s")
        self._save(f"after own lap {lap_no}")

    def _profile(self, kappa, ds, scale=None):
        c = self.cfg
        return speed_profile(kappa, ds, c["v_top"], c["a_lat"], c["a_acc"], c["a_brk"],
                             c["steer_rate_frac"], c["combined"], corner_frac=c["corner_frac"],
                             ay_blend=c["ay_blend"], steer_frac=c["steer_frac"], scale=scale,
                             accel_frac=c["accel_frac"])

    def _profile_from_scale(self):
        rl = self.rl
        sc = smooth_closed(self.scale[:, None], 3.0)[:, 0]
        v, _ = self._profile(rl["kappa"], float(rl["ds"]), scale=sc)
        return v, self.v_lim

    def shutdown(self):
        pass
