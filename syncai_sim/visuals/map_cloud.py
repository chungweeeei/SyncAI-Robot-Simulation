"""The site as a point cloud: `map.pcd`, thinned, one per storey, for the
browser viewer's "Lidar map" layer (viewer/web_view.py), with the points'
intensity, which is what makes a lidar map legible — floor markings, signs,
glass.

The points are those the picture shows elsewhere (`on_site`: on the
cleaned voxels, under the per-storey ceiling cut), then a `voxel` grid keeps
one averaged point per cell. 4 cm keeps 6.1 M on dp, 16 bytes each, more than
a websocket hands a browser comfortably; 6 cm keeps 2.22 M on 1F and 1.46 M on
2F (59 MB, built in 11 s, 2026-10-24). Cached as cache/<map>/map_cloud.npz.
"""

from __future__ import annotations

import json
import os

import numpy as np

from syncai_sim.world.build import World
from syncai_sim.world.files import save_npz, stamp
from syncai_sim.world.pcd import read_pcd
from syncai_sim.world.storeys import storey_of

FORMAT = 1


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


def thin(points: np.ndarray, values: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """One point per `voxel` cell: the mean position and value of the points in it."""
    if points.shape[0] == 0:
        return points, values
    key = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    out = np.zeros((counts.size, 3))
    np.add.at(out, inverse, points)
    val = np.zeros(counts.size)
    np.add.at(val, inverse, values)
    return (out / counts[:, None]).astype(np.float32), (val / counts).astype(np.float32)


def load_or_build(map_dir: str, cache_dir: str, world: World, voxel: float = 0.06,
                  max_height: float = 3.0, log=print) -> dict[int, np.ndarray] | None:
    """storey -> (N, 4) float32 x y z intensity; None without map.pcd."""
    pcd_path = os.path.join(map_dir, "map.pcd")
    if not os.path.isfile(pcd_path):
        log(f"[map_cloud] {pcd_path} not found; no lidar map layer")
        return None
    key = json.dumps({"format": FORMAT, "pcd": stamp(pcd_path),
                      "world": world.stats.cache_key, "world_options": world.stats.options,
                      "storeys": world.storey_bounds, "voxel": voxel, "max_height": max_height},
                     sort_keys=True)
    path = os.path.join(cache_dir, "map_cloud.npz")
    if os.path.isfile(path):
        z = np.load(path)
        if str(z["key"]) == key:
            clouds = {int(k[1:]): z[k] for k in z.files if k.startswith("s")}
            log(f"[map_cloud] cached ({sum(c.shape[0] for c in clouds.values())} points)")
            return clouds
    xyz, intensity = read_pcd(pcd_path, intensity=True)
    keep = on_site(xyz, world, max_height)
    xyz, intensity = xyz[keep], intensity[keep]
    which = storey_of(xyz[:, 2], world.storey_bounds)
    clouds = {}
    for k in range(len(world.storey_bounds) + 1):
        p, i = thin(xyz[which == k], intensity[which == k], voxel)
        clouds[k] = np.concatenate([p, i[:, None]], axis=1).astype(np.float32)
    log(f"[map_cloud] {keep.size} points -> {int(keep.sum())} on the site -> "
        f"{ {k + 1: c.shape[0] for k, c in clouds.items()} } per storey at {voxel:g} m")
    save_npz(path, key=key, **{f"s{k}": c for k, c in clouds.items()})
    return clouds
