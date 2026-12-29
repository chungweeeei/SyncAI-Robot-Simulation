"""`map/<name>/map.pcd`: reading it, and which of its points are on the site.

Until 2026-12-29 this was pcd_mesh.py, which also built the viewer's
`pointcloud` site from it (a Poisson surface). Removed: the build held the
whole sim still for its 3 minutes, and it blurred what `voxels` and `mesh` show.
"""

from __future__ import annotations

import numpy as np

from syncai_sim.world.build import World
from syncai_sim.world.storeys import storey_of


def read_pcd(path: str, intensity: bool = False):
    """(N, 3) float32 xyz of a binary PCD with float32 x y z first (Point-LIO /
    clean_map's); with `intensity`, also its (N,) intensity field (zeros if none)."""
    with open(path, "rb") as f:
        hdr: dict[str, list[str]] = {}
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no DATA line")
            parts = line.decode("ascii", "replace").split()
            if not parts or parts[0].startswith("#"):
                continue
            hdr[parts[0]] = parts[1:]
            if parts[0] == "DATA":
                break
        fields = hdr["FIELDS"]
        if hdr["DATA"][0] != "binary" or fields[:3] != ["x", "y", "z"] \
                or any(t != "F" for t in hdr["TYPE"]) or any(s != "4" for s in hdr["SIZE"]):
            raise ValueError(f"{path}: expected binary float32 fields x y z ..., got "
                             f"{hdr['DATA']} {fields} {hdr['TYPE']} {hdr['SIZE']}")
        n = int(hdr["POINTS"][0])
        data = np.fromfile(f, dtype=np.float32, count=n * len(fields)).reshape(n, -1)
    if not intensity:
        return data[:, :3]
    i = data[:, fields.index("intensity")] if "intensity" in fields else np.zeros(n, np.float32)
    return data[:, :3], i


def on_site(points: np.ndarray, world: World, max_height: float) -> np.ndarray:
    """(N,) bool: the point's voxel or a face neighbour is occupied in the
    cleaned grid, and it is at most `max_height` over its column's lowest voxel
    within its storey (the viewer's ceiling cut, per storey)."""
    g = world.grid
    shape = np.array(g.grid.shape)
    idx = np.floor((points - g.origin_m) / g.res).astype(np.int64)
    inside = np.all((idx >= 1) & (idx < shape - 1), axis=1)
    keep = np.zeros(points.shape[0], bool)
    pts, idx = points[inside], idx[inside]
    near = g.grid[idx[:, 0], idx[:, 1], idx[:, 2]].copy()
    for axis in range(3):
        for step in (-1, 1):
            j = idx.copy()
            j[:, axis] += step
            near |= g.grid[j[:, 0], j[:, 1], j[:, 2]]
    bounds = world.storey_bounds
    which = storey_of(pts[:, 2], bounds)
    cuts = [0] + [int(np.clip(np.floor((b - g.origin_m[2]) / g.res), 0, shape[2])) for b in bounds] \
        + [int(shape[2])]
    floor_z = np.full(pts.shape[0], np.inf)
    for k in range(len(bounds) + 1):
        band = g.grid[:, :, cuts[k]:cuts[k + 1]]
        lowest = np.where(band.any(axis=2), np.argmax(band, axis=2) + cuts[k], shape[2])
        sel = which == k
        floor_z[sel] = g.origin_m[2] + lowest[idx[sel, 0], idx[sel, 1]] * g.res
    keep[inside] = near & (pts[:, 2] <= floor_z + max_height)
    return keep
