"""The site as a dense voxel grid, and the two queries the sim asks of it.

This is the sim's ground truth for *sensing and footing*: the lidar's rays and
the ground under the robot are answered here,
on the very voxels `octomap.bt` holds. MuJoCo has the robot, the props and
the boxes under the feet (`terrains/`), and answers none of these.

Why not MuJoCo for the rays: `mj_multiRay` scales linearly with the number of
box geoms (dp's 360 k boxes: seconds per scan) and, against the same site as a
mesh, its BVH still needed 325 ms for 20 k rays (8.5 M triangles). The
Amanatides–Woo walk below, compiled by numba and spread over the cores, does
the same 20 k rays in 1.3 ms. It is also exact for the voxel world: a ray
returns the point where it enters the first occupied voxel, which is where a
lidar return off a voxel face would be.

Memory: dp's occupied space spans 100 x 110 x 12 m, 130 MB as a bool array at
0.1 m. Voxels higher than `z_clip_above_lowest_m` over the lowest one are
dropped (a few stray returns above 10 m would otherwise add another 60 MB of
empty slices).

Coordinates: grid index i on an axis covers metres [origin + i * res, origin +
(i + 1) * res). `origin_m` is the lower corner of index (0, 0, 0).
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from syncai_sim.world.btree import TREE_MAX_VAL


def dense(voxels: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The bool array over [lo, hi) with `voxels` (M, 3), indices in it, set."""
    grid = np.zeros(tuple((hi - lo).tolist()), dtype=np.bool_)
    idx = voxels - lo
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid


# A value per voxel is kept as a table: sorted linear keys and their values
# (the measured floor, the intensities, the colours).

def linear(idx: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """(N,) keys of grid indices (N, 3); -1 outside the grid."""
    idx = np.asarray(idx, dtype=np.int64)
    inside = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    return np.where(inside, (idx[:, 0] * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2], -1)


def table_lookup(keys: np.ndarray, values: np.ndarray, lin: np.ndarray) -> np.ndarray:
    """float32 `values` ((K,) or (K, C)) at `linear`'s keys; NaN where the table has none."""
    out = np.full((lin.shape[0], *values.shape[1:]), np.nan, dtype=np.float32)
    if keys.shape[0] == 0:
        return out
    pos = np.minimum(np.searchsorted(keys, lin), keys.shape[0] - 1)
    hit = keys[pos] == lin
    out[hit] = values[pos[hit]]
    return out


def median_per_key(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unique keys, sorted; the median of each one's values)."""
    order = np.lexsort((values, keys))
    k, v = keys[order], values[order]
    starts = np.flatnonzero(np.concatenate(([True], k[1:] != k[:-1])))
    counts = np.diff(np.concatenate((starts, [k.shape[0]])))
    return k[starts], v[starts + counts // 2]


class VoxelGrid:
    def __init__(self, voxels: np.ndarray, resolution: float, z_clip_above_lowest_m: float = 12.0):
        """voxels: (M, 3) absolute OcTree voxel indices (btree.cubes_to_voxels)."""
        if voxels.shape[0] == 0:
            raise ValueError("empty voxel set")
        v = voxels.astype(np.int64)
        if z_clip_above_lowest_m > 0:
            zmin = int(v[:, 2].min())
            v = v[v[:, 2] <= zmin + int(round(z_clip_above_lowest_m / resolution))]
        self.res = float(resolution)
        self.lo = v.min(axis=0)
        hi = v.max(axis=0) + 1
        self.grid = dense(v, self.lo, hi)
        self.origin_m = ((self.lo - TREE_MAX_VAL) * self.res).astype(np.float64)
        self.n_voxels = int(v.shape[0])

    # -- geometry helpers ------------------------------------------------------
    def bounds_m(self) -> tuple[np.ndarray, np.ndarray]:
        return self.origin_m.copy(), self.origin_m + np.array(self.grid.shape) * self.res

    # -- queries ---------------------------------------------------------------
    def cast(self, origin_m, dirs: np.ndarray, max_range: float) -> tuple[np.ndarray, np.ndarray]:
        """Ray-cast unit `dirs` (N, 3) from `origin_m` — one point (3,) for all
        rays, or one per ray (N, 3): a lidar scan is 0.1 s long and the sensor
        moves meanwhile (lidar.rays_along_motion). Returns (dist, points):
        the distance along each ray to the first occupied voxel (-1 where
        nothing is hit within `max_range` metres) and the return point (N, 3)
        in metres (undefined where dist < 0).

        The point is where a lidar return off that voxel would plausibly be:
        a millimetre inside the voxel, and, when the voxel is a SURFACE voxel
        (nothing occupied directly above it), at the voxel's mid-height
        instead of on the face that was hit. A mapped floor is a layer of
        voxels whose tops undulate by one voxel; the real floor is somewhere
        inside them, so returns at the faces would put the sim's floor 0 to
        0.1 m above the real one, and a ray grazing the vertical side of a
        voxel one step proud of its neighbour would read 0.1 m above that
        neighbour — which the planner's dynamic overlay marks as an obstacle
        (threshold 0.10). Walls (voxels with occupied voxels above) keep the
        face hit."""
        n = dirs.shape[0]
        dist = np.empty(n, dtype=np.float64)
        pts = np.empty((n, 3), dtype=np.float64)
        origins = np.asarray(origin_m, dtype=np.float64)
        if origins.ndim == 1:
            origins = np.broadcast_to(origins, (n, 3))
        _cast(self.grid, self.origin_m, self.res, np.ascontiguousarray(origins),
              np.ascontiguousarray(dirs, dtype=np.float64), float(max_range), dist, pts)
        return dist, pts

    def ground_under(self, x: float, y: float, z_hint: float,
                     search_up: float = 0.3, search_down: float = 3.0) -> float:
        """Top of the highest occupied voxel in column (x, y) whose top is at or
        below z_hint + search_up, looking down to z_hint - search_down.

        The answer is the ground nearest to z_hint among that column and its
        eight neighbours, the centre winning ties within a voxel: a mapped
        floor has one-column holes where nothing was ever seen (the lidar's
        blind cone under the mapper, the base of a handrail post whose lower
        part was never scanned — dp's first flight has one right on the stair
        link), and a stair tread with a cell missing shows the step below
        through the hole (dp's second flight: 1.3 m where the tread is 1.6).
        A foot does not fall through a 0.1 m gap, so neither does the base.
        A real step, up or down, spans the whole patch and is still seen. NaN
        only when the whole 3 x 3 patch is empty (off the map, a real void)."""
        return _ground_under_patch(self.grid, self.origin_m, self.res, x, y, z_hint, search_up,
                                   search_down)


# --- numba kernels -----------------------------------------------------------

@nb.njit(cache=True, parallel=True, fastmath=True)
def _cast(grid, origin, res, pnts, dirs, max_range, out, pts):
    nx, ny, nz = grid.shape
    tmax_v = max_range / res
    inf = 1e30
    for r in nb.prange(dirs.shape[0]):
        px = (pnts[r, 0] - origin[0]) / res
        py = (pnts[r, 1] - origin[1]) / res
        pz = (pnts[r, 2] - origin[2]) / res
        dx = dirs[r, 0]
        dy = dirs[r, 1]
        dz = dirs[r, 2]
        ix = int(math.floor(px))
        iy = int(math.floor(py))
        iz = int(math.floor(pz))
        sx = 1 if dx > 0 else -1
        sy = 1 if dy > 0 else -1
        sz = 1 if dz > 0 else -1
        tdx = abs(1.0 / dx) if dx != 0 else inf
        tdy = abs(1.0 / dy) if dy != 0 else inf
        tdz = abs(1.0 / dz) if dz != 0 else inf
        tmx = ((ix + (1 if dx > 0 else 0)) - px) / dx if dx != 0 else inf
        tmy = ((iy + (1 if dy > 0 else 0)) - py) / dy if dy != 0 else inf
        tmz = ((iz + (1 if dz > 0 else 0)) - pz) / dz if dz != 0 else inf
        t = 0.0
        hit = -1.0
        while t <= tmax_v:
            if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                if grid[ix, iy, iz]:
                    hit = t * res + 0.001  # a millimetre inside: see VoxelGrid.cast
                    px_m = pnts[r, 0] + dx * hit
                    py_m = pnts[r, 1] + dy * hit
                    pz_m = pnts[r, 2] + dz * hit
                    surface = iz + 1 >= nz or not grid[ix, iy, iz + 1]
                    if surface:
                        pz_m = origin[2] + (iz + 0.5) * res
                    pts[r, 0] = px_m
                    pts[r, 1] = py_m
                    pts[r, 2] = pz_m
                    break
            else:
                # Outside the grid and heading away on some axis: nothing ahead.
                if ((ix < 0 and dx <= 0) or (ix >= nx and dx >= 0)
                        or (iy < 0 and dy <= 0) or (iy >= ny and dy >= 0)
                        or (iz < 0 and dz <= 0) or (iz >= nz and dz >= 0)):
                    break
            if tmx < tmy:
                if tmx < tmz:
                    ix += sx
                    t = tmx
                    tmx += tdx
                else:
                    iz += sz
                    t = tmz
                    tmz += tdz
            else:
                if tmy < tmz:
                    iy += sy
                    t = tmy
                    tmy += tdy
                else:
                    iz += sz
                    t = tmz
                    tmz += tdz
        out[r] = hit
        if hit < 0:
            pts[r, 0] = 0.0
            pts[r, 1] = 0.0
            pts[r, 2] = 0.0


@nb.njit(cache=True)
def _ground_under(grid, origin, res, x, y, z_hint, search_up, search_down):
    nx, ny, nz = grid.shape
    ix = int(math.floor((x - origin[0]) / res))
    iy = int(math.floor((y - origin[1]) / res))
    if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
        return math.nan
    # A voxel's top is at origin + (iz + 1) * res; the highest allowed top is
    # z_hint + search_up, so the highest allowed iz is floor((top - origin) / res) - 1.
    top_iz = int(math.floor((z_hint + search_up - origin[2]) / res)) - 1
    bot_iz = int(math.floor((z_hint - search_down - origin[2]) / res))
    if top_iz >= nz:
        top_iz = nz - 1
    if bot_iz < 0:
        bot_iz = 0
    for iz in range(top_iz, bot_iz - 1, -1):
        if grid[ix, iy, iz]:
            return origin[2] + (iz + 1) * res
    return math.nan


@nb.njit(cache=True)
def _ground_under_patch(grid, origin, res, x, y, z_hint, search_up, search_down):
    g = _ground_under(grid, origin, res, x, y, z_hint, search_up, search_down)
    if not math.isnan(g) and abs(g - z_hint) <= res + 1e-6:
        return g  # the centre is within a voxel of where we stand: no doubt
    best = g
    best_d = abs(g - z_hint) if not math.isnan(g) else 1e30
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            gn = _ground_under(grid, origin, res, x + dx * res, y + dy * res, z_hint, search_up,
                               search_down)
            if not math.isnan(gn):
                d = abs(gn - z_hint)
                if d < best_d - 1e-6:
                    best_d = d
                    best = gn
    return best
