"""A site modelled in Blender -> a site the sim reads. Run by Blender, on the host:

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec \\
        --python-exit-code 1 <site>.blend -P scripts/blend_scene.py -- <name> <x> <y> <z>

(x, y, z) is a spot of open, level floor (z its height): poses.txt's short
mapping track goes there, and the profile's spawn should too. The .blend is
only read. Into scenes/<name>/ go

    octomap.bt, map.pcd, poses.txt   the site as a mapped one is written: what
                                     the lidar, the ground and the feet read
    site.glb                         the picture (`visual_mesh: mesh`), nothing else

The model's mesh never reaches MuJoCo (CLAUDE.md, rule 2; it would collide as
its convex hull). Every triangle is sampled every `POINT_STEP` instead: the
voxels are those a sample is in, and map.pcd holds the highest sample per
2.5 cm cell and voxel. The highest, because surface_heights.py takes the median
of the points in a voxel as the floor's height, and a slab thinner than a
voxel would put its underside in that median.

What is print (labels, floor markings, mats) or under 0.1 m is left out of the
voxels: a voxel would make a 0.1 m block of it. Glass is a wall, to the lidar
too. The picture is cut at `CUT_Z`, as the voxels' is
(visual_max_height_above_column_floor_m): the viewer's camera is above the
ceiling.
"""

from __future__ import annotations

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_scenes as ms  # noqa: E402

# The names gs_sdf's isaac_export.py gives no collider either.
PRINT = re.compile(r"joint|_label|_text|_paper|caption|_lines|_logo|_qr|_stripe|_mark$|_sheet"
                   r"|_mat(_\d+)?$|_glow|_flower|_cord|_hose_|_tag|_menu")
MIN_SIZE = 0.1  # m, the largest side of what is still left out
CUT_Z = 3.0  # m
TEXTURE_MAX = 2048  # px: the model's 8192 ones are 350 MB each on the GPU
CHUNK = 4_000_000  # samples at a time


def samples(tris: np.ndarray, step: float = ms.POINT_STEP):
    """Points on the triangles (N, 3, 3), at most `step` apart, edges
    included, in chunks (M, 3)."""
    # From the corner between the two shorter sides, so a sliver takes few.
    longest = np.linalg.norm(tris[:, [2, 0, 1]] - tris[:, [1, 2, 0]], axis=2).argmax(axis=1)
    k = np.arange(len(tris))
    o = tris[k, longest]
    e1, e2 = tris[k, (longest + 1) % 3] - o, tris[k, (longest + 2) % 3] - o
    n = np.maximum(1, np.ceil(np.stack([np.linalg.norm(e1, axis=1),
                                        np.linalg.norm(e2, axis=1)], axis=1) / step)).astype(int)
    for (n1, n2), group in _groups(n):
        u, v = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, n1 + 1),
                                               np.linspace(0, 1, n2 + 1), indexing="ij"))
        inside = u + v <= 1 + 1e-9
        u, v = u[inside], v[inside]
        size = max(1, CHUNK // u.size)
        for i in range(0, group.size, size):
            g = group[i:i + size]
            yield (o[g, None] + u[None, :, None] * e1[g, None]
                   + v[None, :, None] * e2[g, None]).reshape(-1, 3)


def _groups(n: np.ndarray):
    """(row value, indices of the rows with it) for each distinct row of n."""
    values, inverse = np.unique(n, axis=0, return_inverse=True)
    order = np.argsort(inverse.reshape(-1), kind="stable")
    ends = np.cumsum(np.bincount(inverse.reshape(-1)))
    for value, a, b in zip(values, np.r_[0, ends[:-1]], ends):
        yield value, order[a:b]


def site(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(octree keys (V, 3) of the occupied voxels, points (P, 3) of map.pcd)."""
    voxels, points = np.zeros((0, 3), np.int64), np.zeros((0, 3))
    for p in _batches(samples(tris), 3 * CHUNK):
        p = p - [0.0, 0.0, ms.POINT_DROP]  # a floor at 0.0 is in the voxel under it
        # 1e-4: a wall modelled on a voxel boundary stays on one side of it.
        v = np.column_stack([np.floor(p[:, :2] / ms.RES + 1e-4), np.floor(p[:, 2] / ms.RES)])
        voxels = np.unique(np.concatenate([voxels, v.astype(np.int64)]), axis=0)
        p = np.concatenate([points, p])
        cell = np.column_stack([np.floor(p[:, :2] / ms.POINT_STEP + 1e-4),
                                np.floor(p[:, 2] / ms.RES)]).astype(np.int64)
        order = np.lexsort((-p[:, 2], cell[:, 2], cell[:, 1], cell[:, 0]))
        cell = cell[order]
        first = np.r_[True, (np.diff(cell, axis=0) != 0).any(axis=1)]
        points = p[order][first]
    return voxels + ms.TREE_MAX_VAL, points.astype(np.float32)


def _batches(arrays, size: int):
    """The arrays joined into ones of `size` rows or more (the last: what is left)."""
    held, n = [], 0
    for a in arrays:
        held.append(a)
        n += len(a)
        if n >= size:
            yield np.concatenate(held)
            held, n = [], 0
    if held:
        yield np.concatenate(held)


# --- Blender ---------------------------------------------------------------
def read_triangles(bpy, objects) -> np.ndarray:
    """World-frame triangles (N, 3, 3) of what is solid."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in objects:
        if PRINT.search(o.name):
            continue
        ev = o.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        f = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", f)
        ev.to_mesh_clear()
        m = np.array(o.matrix_world)
        v = v.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
        if f.size and np.ptp(v, axis=0).max() >= MIN_SIZE:
            out.append(v[f.reshape(-1, 3)])
    return np.concatenate(out)


def export_picture(bpy, objects, path: str) -> None:
    """Everything as one mesh, cut at CUT_Z (3568 objects would be as many draw
    calls), z up as the viewer's scene is."""
    import bmesh

    def own_uv(material) -> bool:  # reads the layer by name, not the object's active one
        return any(n.type == "UVMAP" for n in material.node_tree.nodes)

    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        if o.data.users > 1:
            o.data = o.data.copy()
        me = o.data
        # One UV layer for all, "sim" (the baked textures'): faces whose material
        # reads the active layer take that one's coordinates.
        active = next((u for u in me.uv_layers if u.active_render), None)
        if active is not None and active.name != "sim":
            if "sim" not in me.uv_layers:
                active.name = "sim"
            else:
                sim = me.uv_layers["sim"]
                for p in me.polygons:
                    if not own_uv(o.material_slots[p.material_index].material):
                        for i in p.loop_indices:
                            sim.data[i].uv = active.data[i].uv
                me.uv_layers.remove(me.uv_layers[active.name])
        o.hide_set(False)
        o.select_set(True)
    joined = objects[0]
    bpy.context.view_layer.objects.active = joined
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    b = bmesh.new()
    b.from_mesh(joined.data)
    bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], plane_co=(0, 0, CUT_Z),
                           plane_no=(0, 0, 1), clear_outer=True)
    b.to_mesh(joined.data)
    b.free()
    for image in bpy.data.images:
        if max(image.size) > TEXTURE_MAX:
            image.scale(*(max(1, s * TEXTURE_MAX // max(image.size)) for s in image.size))
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                              export_yup=False, export_image_format="JPEG",
                              export_animations=False)


def main(argv: list[str]) -> None:
    import bpy

    name, x, y, z = argv[0], *map(float, argv[1:4])
    out = os.path.abspath(os.path.join(ms.REPO, "scenes", name))
    os.makedirs(out, exist_ok=True)
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    tris = read_triangles(bpy, objects)
    voxels, points = site(tris)
    ms.write_occupied(os.path.join(out, "octomap.bt"), voxels, ms.RES)
    ms.write_pcd(os.path.join(out, "map.pcd"), points)
    ms.write_poses(os.path.join(out, "poses.txt"), ms._line(x - 0.5, x + 0.5, y), z)
    print(f"{out}: {len(tris)} triangles, {len(voxels)} voxels, {len(points)} points")
    glb = os.path.join(out, "site.glb")
    export_picture(bpy, objects, glb)
    print(f"{glb}: {os.path.getsize(glb) / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])
