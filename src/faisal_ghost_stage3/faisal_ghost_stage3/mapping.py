"""Occupancy (wall-hit) map built online from this run's own LiDAR and odometry.

Unbounded: 25.6 m square tiles are created on demand, so any track size works.
"""
import math

import numpy as np

from . import vehicle as veh

TILE = 512


class HitGrid:
    def __init__(self, cx, cy, res=0.05):
        self.res = res
        self.ox = cx  # global cell (0, 0) corner
        self.oy = cy
        self.tiles = {}

    def add_scan(self, x, y, yaw, ranges, angle_min, angle_inc, max_range=10.0, stride=1):
        r = np.asarray(ranges, dtype=np.float64)[::stride]
        ang = angle_min + angle_inc * stride * np.arange(r.size)
        ok = np.isfinite(r) & (r > 0.06) & (r < max_range)
        r, ang = r[ok], ang[ok]
        if r.size == 0:
            return
        c, s = math.cos(yaw), math.sin(yaw)
        lx = x + veh.LIDAR_X * c
        ly = y + veh.LIDAR_X * s
        wx = lx + r * np.cos(ang + yaw)
        wy = ly + r * np.sin(ang + yaw)
        ix = np.floor((wx - self.ox) / self.res).astype(np.int64)
        iy = np.floor((wy - self.oy) / self.res).astype(np.int64)
        key = np.unique(np.stack([ix, iy], axis=1), axis=0)
        tx, ty = np.floor_divide(key[:, 0], TILE), np.floor_divide(key[:, 1], TILE)
        for t in np.unique(np.stack([tx, ty], axis=1), axis=0):
            sel = (tx == t[0]) & (ty == t[1])
            tile = self.tiles.get((int(t[0]), int(t[1])))
            if tile is None:
                tile = np.zeros((TILE, TILE), dtype=np.uint8)
                self.tiles[(int(t[0]), int(t[1]))] = tile
            lx_ = key[sel, 0] - t[0] * TILE
            ly_ = key[sel, 1] - t[1] * TILE
            v = tile[ly_, lx_]
            tile[ly_, lx_] = np.where(v < 255, v + 1, v)

    def crop(self, xs, ys, pad=4.0, min_hits=2):
        """Occupied mask covering the bounding box of the path, plus its origin."""
        x0 = int(math.floor((np.min(xs) - pad - self.ox) / self.res))
        y0 = int(math.floor((np.min(ys) - pad - self.oy) / self.res))
        x1 = int(math.ceil((np.max(xs) + pad - self.ox) / self.res))
        y1 = int(math.ceil((np.max(ys) + pad - self.oy) / self.res))
        out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for (tx, ty), tile in self.tiles.items():
            gx0, gy0 = tx * TILE, ty * TILE
            ax0, ay0 = max(x0, gx0), max(y0, gy0)
            ax1, ay1 = min(x1, gx0 + TILE), min(y1, gy0 + TILE)
            if ax0 >= ax1 or ay0 >= ay1:
                continue
            out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = \
                tile[ay0 - gy0:ay1 - gy0, ax0 - gx0:ax1 - gx0] >= min_hits
        return out, self.ox + x0 * self.res, self.oy + y0 * self.res
