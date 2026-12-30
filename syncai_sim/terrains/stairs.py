"""The fitted flights as fixed boxes: one solid step per tread, where the feet meet them.

surface_heights.py fits every flight as equal risers on equal treads, but
terrain_patch.py's boxes are 0.1 m columns, which round each riser's position to
the grid: a fitted 0.240 m tread comes out as 0.20 / 0.20 / 0.30 ... (dp's
flight 1), a different one at every step. So each fit becomes static boxes in
the scene: a slab up to the first riser, one box per tread, a slab after the last
riser, each `UNDER` thicker than its step so that no riser has a gap.

The patch leaves its voxels out of each box's own columns (`regions`). One region
per box, not one per flight: a flight-wide band also took the floor under the
flight's high end, and the robot fell through it (dp's middle stair, 2026-10-26).

How wide: each side grows a column at a time, up to `MAX_HALF_WIDTH`, while the
column has a voxel near the tread's height and is clear above it (`CLEAR_LOW` to
`CLEAR_HIGH`: a wall or a handrail stops it). A flight whose own line fails is
left to the voxels. On a stair walk's flight a column with no voxel near the tread
counts too, if clear above: the lidar saw those stairs only from afar. A track
flight keeps the strict test, because the well of a U stair is such a column.

Where the top: a measured stair's fit can end a tread short of the map's flight,
which left a pit before the landing that HimLoco tipped over in (2 of 20 climbs,
2026-11-09). So the top slab runs on over pits until something rises over it, at
most `RUNOUT_MAX`.

The lidar and the planner still read the voxels (CLAUDE.md, rule 2): these boxes
are what the feet touch, nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

UNDER = 0.10  # m of box under a step's own riser: the box below overlaps it by this
ABOVE = 0.30  # m over a flight's top that the patch leaves out in its columns
MAX_HALF_WIDTH = 0.8  # m either side of the track's line; dp's flights are 1.4-1.6 wide
CLEAR_LOW, CLEAR_HIGH = 0.15, 0.8  # m over a tread that must be free in a column of the flight
STEP_BELOW = 0.35  # m under a tread's height where the column must have a voxel
COLUMN_OK = 0.7  # share of a column's treads that must pass for the column to count
RUNOUT_MAX = 0.4  # m the top slab may run on past its column: a tread and a bit
RUNOUT_LIP = 0.06  # m under the top that reads as a pit, over the voxels' rounding (0.05)
RUNOUT_DEPTH = 0.6  # m under the top that a pit's floor is looked for


@dataclass
class StairBoxes:
    boxes: np.ndarray  # (K, 6) centre x y z, half-sizes x y z; axis-aligned
    regions: np.ndarray  # (K, 6) x0 x1 y0 y1 z0 z1 the patch leaves to the boxes, one per box
    widths: list[tuple[float, float]]  # per flight kept, metres either side of its line


def _column(occ: np.ndarray, origin: np.ndarray, res: float, f, u: float, c: float
            ) -> np.ndarray | None:
    """The voxel column at `u` along the flight and `c` across it; None off the grid."""
    p = [0.0, 0.0]
    p[f.axis], p[1 - f.axis] = f.sign * u, c
    ix, iy = (int(np.floor((p[i] - origin[i]) / res)) for i in range(2))
    return occ[ix, iy] if 0 <= ix < occ.shape[0] and 0 <= iy < occ.shape[1] else None


def _z_index(occ: np.ndarray, origin: np.ndarray, res: float, z: float) -> int:
    return int(np.clip(np.floor((z - origin[2]) / res), 0, occ.shape[2]))


def _column_ok(occ: np.ndarray, origin: np.ndarray, res: float, f, c: float) -> bool:
    """The column at `c` across the flight looks like the flight at most of its treads
    (on a stair walk's flight, an unseen tread counts: module docstring)."""
    unseen_ok = f.walk >= 0
    z = partial(_z_index, occ, origin, res)
    hits = 0
    for k in range(f.n - 1):
        u = f.u0 + (k + 0.5) * f.tread
        h = f.bottom + f.riser * (k + 1)
        col = _column(occ, origin, res, f, u, c)
        if col is None:
            continue
        step = col[z(h - STEP_BELOW):z(h) + 1].any()
        clear = not col[z(h + CLEAR_LOW):z(h + CLEAR_HIGH) + 1].any()
        hits += bool((step or unseen_ok) and clear)
    return hits >= COLUMN_OK * max(f.n - 1, 1)


def _top_runout(occ: np.ndarray, origin: np.ndarray, res: float, f, lo: float, hi: float,
                u_end: float, top: float) -> float:
    """How far past `u_end` (the top slab's end, a column edge) the slab runs on: a
    column at a time while one of the flight's columns there is a pit under the
    top (its highest voxel more than RUNOUT_LIP under it, or none within
    RUNOUT_DEPTH) and none steps up over it (a voxel up to CLEAR_LOW over the
    top), at most RUNOUT_MAX. Higher up is a handrail or a wall, not the floor:
    the rail of dp's west well stands 0.7 m over the second flight's top."""
    z = partial(_z_index, occ, origin, res)
    ext = 0.0
    while ext + res <= RUNOUT_MAX + 1e-9:
        u = u_end + ext + 0.5 * res
        pit = False
        for c in np.arange(lo + 0.5 * res, hi, res):
            col = _column(occ, origin, res, f, u, c)
            if col is None:
                continue
            if col[z(top + RUNOUT_LIP):z(top + CLEAR_LOW) + 1].any():
                return ext  # a step up: the landing, the flight has ended
            below = np.nonzero(col[z(top - RUNOUT_DEPTH):z(top + RUNOUT_LIP)])[0]
            ground = origin[2] + (z(top - RUNOUT_DEPTH) + below[-1] + 1) * res if below.size else None
            pit |= ground is None or ground < top - RUNOUT_LIP
        if not pit:
            return ext
        ext += res
    return ext


def build(flights: list, occ: np.ndarray, origin: np.ndarray, res: float, log=print) -> StairBoxes:
    """Boxes and patch regions for `flights` (surface_heights.FlightFit) on the
    voxel grid `occ` (origin, res: VoxelGrid's)."""
    boxes, regions, widths = [], [], []
    for f in flights:
        ax = f.axis
        cell = lambda v, i: origin[i] + np.floor((v - origin[i]) / res) * res  # noqa: E731
        # Across: the column the line is in, then outwards a column at a time.
        c_cell = cell(f.across, 1 - ax)
        if not _column_ok(occ, origin, res, f, c_cell + 0.5 * res):
            log(f"[stairs] flight at {f.name}: its own line "
                f"does not look like the fitted flight; left to the voxels")
            continue
        lo, hi = c_cell, c_cell + res
        ok = lambda c: _column_ok(occ, origin, res, f, c)  # noqa: E731
        while f.across - (lo - res) <= MAX_HALF_WIDTH and ok(lo - 0.5 * res):
            lo -= res
        while hi + res - f.across <= MAX_HALF_WIDTH and ok(hi + 0.5 * res):
            hi += res
        # Along, in u (climbing): the risers, out to the edges of their end columns.
        risers = f.u0 + f.tread * np.arange(f.n)
        ends = sorted(f.sign * risers[[0, -1]])
        a_lo = cell(ends[0], ax)
        a_hi = cell(ends[1], ax) + res
        u_lo, u_hi = sorted((f.sign * a_lo, f.sign * a_hi))
        edges = np.concatenate([[u_lo], risers, [u_hi]])
        tops = np.concatenate([[float(f.height(np.array([0.5 * (u_lo + risers[0])]))[0])],
                               f.bottom + f.riser * np.arange(1, f.n),
                               [float(f.height(np.array([0.5 * (risers[-1] + u_hi)]))[0])]])
        edges[-1] += _top_runout(occ, origin, res, f, lo, hi, u_hi, tops[-1])
        for k in range(edges.size - 1):
            u0, u1 = edges[k], edges[k + 1]
            if u1 - u0 < 1e-3:
                continue
            thick = f.riser + UNDER
            centre, half = [0.0, 0.0, tops[k] - 0.5 * thick], [0.0, 0.0, 0.5 * thick]
            centre[ax], half[ax] = f.sign * 0.5 * (u0 + u1), 0.5 * (u1 - u0)
            centre[1 - ax], half[1 - ax] = 0.5 * (lo + hi), 0.5 * (hi - lo)
            boxes.append([*centre, *half])
            r = [0.0] * 6
            r[2 * ax], r[2 * ax + 1] = sorted((f.sign * u0, f.sign * u1))
            r[2 * (1 - ax)], r[2 * (1 - ax) + 1] = lo, hi
            r[4], r[5] = tops[k] - thick, tops[k] + ABOVE
            regions.append(r)
        widths.append((f.across - lo, hi - f.across))
        log(f"[stairs] flight at {f.name}: {f.n} risers of "
            f"{f.riser:.3f} m on {f.tread:.3f} m treads as {edges.size - 1} boxes, "
            f"{hi - lo:.1f} m wide ({'xy'[1 - ax]} {lo:.2f} .. {hi:.2f})")
    return StairBoxes(np.array(boxes, np.float64).reshape(-1, 6),
                      np.array(regions, np.float64).reshape(-1, 6), widths)
