"""A site modelled in Blender -> a site the sim reads. Run by Blender, on the host:

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec \\
        --python-exit-code 1 [<site>.blend] -P scripts/blend_scene.py -- \\
        [--usd <site>.usda] <name> <x> <y> <z> [<x> <y> <z> ...]

The model is the .blend, or the USD gs_sdf exports for Isaac Sim (its materials
are baked already). (x, y, z) is a spot of open, level floor (z its height), one
per storey, the lowest first and at the same x y (a jump across the plan reads as
a flight of stairs, surface_heights.py): poses.txt's short mapping track goes
there, and the profile's spawn should be one of them. The model is only read. Into scenes/<name>/ go

    octomap.bt, map.pcd, poses.txt   the site as a mapped one is written: what
                                     the lidar, the ground and the feet read
    site.glb, site_1.glb, ...        the picture (`visual_mesh: mesh`), nothing else:
                                     a file per storey

The model's mesh never reaches MuJoCo (CLAUDE.md, rule 2; it would collide as
its convex hull). Every triangle is sampled every `POINT_STEP` instead: the
voxels are those a sample is in, and map.pcd holds the highest sample per
2.5 cm cell and voxel. The highest, because surface_heights.py takes the median
of the points in a voxel as the floor's height, and a slab thinner than a
voxel would put its underside in that median.

What is print (labels, floor markings, mats) or under 0.1 m is left out of the
voxels: a voxel would make a 0.1 m block of it. A USD says itself what is solid:
what has a collider. Glass is a wall, to the lidar too. Each storey's picture is
cut `CUT_Z` over its floor, as the voxels' is (visual_max_height_above_column_floor_m):
the viewer's camera is above the ceiling. The stairs (`STAIRS`) are kept up to
the next storey, or the robot would climb on nothing. Its light is the model's own lamps', baked with the ceiling still on
(bake_light): the viewer's lamps washed the floor out and left the columns
black. It is kept per corner, over the textures, not baked into one image: an
atlas of the whole floor would have a texel every few centimetres.
"""

from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_scenes as ms  # noqa: E402

# The names gs_sdf's isaac_export.py gives no collider either.
PRINT = re.compile(r"joint|_label|_text|_paper|caption|_lines|_logo|_qr|_stripe|_mark$|_sheet"
                   r"|_mat(_\d+)?$|_glow|_flower|_cord|_hose_|_tag|_menu")
STAIRS = re.compile(r"tread|flight|landing(?!.*(wall|window))|stringer|handrail|stair_|stairs_rail"
                    r"|railing|_steps|2_passage")
MIN_SIZE = 0.1  # m, the largest side of what is still left out
CUT_Z = 3.0  # m over a storey's floor
HOLLOW = 3  # voxels: a slab is modelled as its skin, up to 0.4 m thick
SLAB = 0.4  # m, what of a storey's picture is under its floor
TEXTURE_MAX = 2048  # px; the 8192 ones (the floors) keep 4096: 90 MB each on the GPU, not 350
LIGHT_STEP = 0.4  # m, the longest edge of the picture's triangles: the light is per corner
LIGHT_MAX = 4.0  # the brightest light kept (1: a white surface shows white)
LIGHT_SAMPLES = 256
DARK = 0.01  # light under this is none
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
    return fill(voxels) + ms.TREE_MAX_VAL, points.astype(np.float32)


def fill(voxels: np.ndarray) -> np.ndarray:
    """The voxels (V, 3), and those of every gap of up to HOLLOW between two of a
    column: over a slab's underside there would be a surface 0.2 m under the floor,
    and surface_heights.py would take the floor's height between the two."""
    v = voxels[np.lexsort(voxels.T[::-1])]
    gap = np.where((np.diff(v[:, :2], axis=0) == 0).all(axis=1), np.diff(v[:, 2]) - 1, 0)
    return np.concatenate([v] + [v[:-1][(gap >= k) & (gap <= HOLLOW)] + [0, 0, k]
                                 for k in range(1, HOLLOW + 1)])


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


def smooth(corners: np.ndarray, normals: np.ndarray, light: np.ndarray) -> np.ndarray:
    """The light (N, 3, 3) of the triangles' corners (N, 3, 3), each the mean over the
    corners at its place on faces of its direction (N, 3): one value either side of an
    edge. A corner with no light at all is inside something (a wall's foot under the
    floor): it takes its triangle's, or the wall would fade to black above the floor."""
    key = np.concatenate([np.round(corners.reshape(-1, 3) * 1000),
                          np.round(np.repeat(normals, 3, axis=0) * 4)], axis=1).astype(np.int64)
    _, k = np.unique(key, axis=0, return_inverse=True)
    k = k.reshape(-1)

    def mean(values, seen):
        n = np.maximum(np.bincount(k, seen), 1)
        return np.stack([np.bincount(k, values[:, c] * seen) / n for c in range(3)], axis=1)[k]

    first = mean(light.reshape(-1, 3), light.reshape(-1, 3).max(axis=1) > DARK)
    first = first.reshape(light.shape)
    seen = first.max(axis=2) > DARK
    own = (first * seen[..., None]).sum(axis=1) / np.maximum(seen.sum(axis=1), 1)[:, None]
    filled = np.where(seen[..., None], first, own[:, None])
    return mean(filled.reshape(-1, 3), filled.reshape(-1, 3).max(axis=1) > DARK).reshape(light.shape)


def unlit(glb: bytes, scale: float) -> bytes:
    """The GLB with its plain materials shown as texture x vertex colour x `scale`,
    whatever the viewer's lights. Glass, metal and what glows stay lit by the
    viewer, without the vertex colour."""
    n = int.from_bytes(glb[12:16], "little")
    doc, rest = json.loads(glb[20:20 + n]), glb[20 + n:]
    plain = set()
    for i, m in enumerate(doc["materials"]):
        pbr = m.setdefault("pbrMetallicRoughness", {})
        if (m.get("alphaMode", "OPAQUE") != "OPAQUE" or pbr.get("metallicFactor", 1) > 0.5
                or any(m.get("emissiveFactor", []))):
            continue
        plain.add(i)
        c = pbr.get("baseColorFactor", [1, 1, 1, 1])
        pbr["baseColorFactor"] = [v * scale for v in c[:3]] + [c[3]]
        m["extensions"] = {"KHR_materials_unlit": {}}
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            if p.get("material") not in plain:
                p["attributes"].pop("COLOR_0", None)
    doc["extensionsUsed"] = sorted({*doc.get("extensionsUsed", []), "KHR_materials_unlit"})
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (glb[:8] + (20 + len(text) + len(rest)).to_bytes(4, "little")
            + len(text).to_bytes(4, "little") + b"JSON" + text + rest)


# --- Blender ---------------------------------------------------------------
def import_usd(bpy, path: str) -> set[str]:
    """The USD in place of the open file; the names of what has a collider."""
    from pxr import Usd, UsdPhysics

    for o in list(bpy.data.objects):  # the startup file's; its world takes the USD's sky
        bpy.data.objects.remove(o)
    # Unmerged, the parent keeps the prim's name: a mesh that objects share is named once.
    bpy.ops.wm.usd_import(filepath=path, merge_parent_xform=False)
    stage = Usd.Stage.Open(path)  # held: its prims go with it
    return {p.GetParent().GetName() for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.CollisionAPI)}


def name_of(o) -> str:
    return o.parent.name if o.parent and o.parent.type == "EMPTY" else o.name


def read_triangles(bpy, objects, solid) -> np.ndarray:
    """World-frame triangles (N, 3, 3) of the objects whose name is `solid`."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in objects:
        if not solid(name_of(o)):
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


def bake_light(bpy, picture) -> None:
    """The light of the scene's own lamps on `picture` (triangles), as its colour
    attribute, / LIGHT_MAX: Cycles, on a white copy the light does not see, each
    triangle shrunk and lifted 2 mm so that no corner is inside its neighbour."""
    me = picture.data
    n = len(me.polygons)
    vertices, index = np.empty(len(me.vertices) * 3, np.float32), np.empty(n * 3, np.int32)
    normals = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", vertices)
    me.loops.foreach_get("vertex_index", index)
    me.polygons.foreach_get("normal", normals)
    corners, normals = vertices.reshape(-1, 3)[index].reshape(n, 3, 3), normals.reshape(n, 3)
    shrunk = corners + 0.1 * (corners.mean(axis=1, keepdims=True) - corners)
    probe = bpy.data.meshes.new("probe")
    probe.from_pydata((shrunk + 0.002 * normals[:, None]).reshape(-1, 3), [],
                      np.arange(n * 3).reshape(n, 3))
    white = bpy.data.materials.new("white")
    white.use_nodes = True
    white.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 1, 1, 1)
    probe.materials.append(white)
    probe.color_attributes.new("light", "FLOAT_COLOR", "CORNER")
    o = bpy.data.objects.new("probe", probe)
    scene = bpy.context.scene
    scene.collection.objects.link(o)
    for ray in ("diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
        setattr(o, f"visible_{ray}", False)
    picture.hide_render = True
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if sys.platform == "darwin":
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        scene.cycles.device = "GPU"
    scene.cycles.samples = LIGHT_SAMPLES
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"},
                        target="VERTEX_COLORS")
    light = np.empty(n * 12, np.float32)
    probe.color_attributes["light"].data.foreach_get("color", light)
    light = smooth(corners, normals, light.reshape(n, 3, 4)[:, :, :3])
    print(f"light: {n} triangles, percentiles 5/50/95/99 "
          f"{np.round(np.percentile(light, [5, 50, 95, 99]), 2)}")
    out = np.ones((n * 3, 4), np.float32)
    out[:, :3] = np.clip(light.reshape(-1, 3) / LIGHT_MAX, 0, 1)
    for old in list(me.color_attributes):
        me.color_attributes.remove(old)
    attribute = me.color_attributes.new("light", "FLOAT_COLOR", "CORNER")
    attribute.data.foreach_set("color", out.ravel())
    me.color_attributes.active_color = attribute
    bpy.data.objects.remove(o)
    picture.hide_render = False
    picture.select_set(True)
    bpy.context.view_layer.objects.active = picture


def join(bpy, objects):
    """Everything as one mesh (3568 objects would be as many draw calls), its
    faces marked where they are stairs."""
    def uv_name(material):  # the layer it reads by name; None: the object's active one
        return next((n.uv_map for n in material.node_tree.nodes if n.type == "UVMAP"), None)

    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        if o.data.users > 1:
            o.data = o.data.copy()
        me = o.data
        # One UV layer for all, "sim" (the baked textures'): each face takes the
        # coordinates of the layer its material reads.
        active = next((u.name for u in me.uv_layers if u.active_render), None)
        if active is not None:
            layers = {}
            for u in me.uv_layers:
                layers[u.name] = np.empty(len(me.loops) * 2, np.float32)
                u.data.foreach_get("uv", layers[u.name])
            uv = layers.get("sim", layers[active]).copy().reshape(-1, 2)
            reads = [uv_name(s.material) if s.material else None for s in o.material_slots]
            slot = np.empty(len(me.polygons), np.int32)
            total = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", slot)
            me.polygons.foreach_get("loop_total", total)
            slot = np.repeat(slot, total)
            for k, name in enumerate(reads):
                mine = slot == k
                uv[mine] = layers.get(name or active, layers[active]).reshape(-1, 2)[mine]
            while me.uv_layers:
                me.uv_layers.remove(me.uv_layers[0])
            me.uv_layers.new(name="sim", do_init=False).data.foreach_set("uv", uv.ravel())
        if STAIRS.search(name_of(o)):
            me.attributes.new("stairs", "INT", "FACE").data.foreach_set(
                "value", np.ones(len(me.polygons), np.int32))
        o.hide_set(False)
        o.select_set(True)
    for material in bpy.data.materials:
        for n in material.node_tree.nodes if material.node_tree else ():
            if n.type == "UVMAP":
                n.uv_map = "sim"
    joined = objects[0]
    bpy.context.view_layer.objects.active = joined
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return joined


def cut(bpy, whole, low: float, high: float, top: float):
    """A copy of `whole` between `low` and `high`, its stairs up to `top`, in
    triangles of at most LIGHT_STEP."""
    import bmesh

    picture = whole.copy()
    picture.data = whole.data.copy()
    bpy.context.scene.collection.objects.link(picture)
    b = bmesh.new()
    b.from_mesh(picture.data)
    for z in {low, high, top} - {-np.inf, np.inf}:
        bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:],
                               plane_co=(0, 0, z), plane_no=(0, 0, 1))
    stairs = b.faces.layers.int.get("stairs")
    gone = [f for f in b.faces
            if not low < f.calc_center_median().z < (top if stairs and f[stairs] else high)]
    bmesh.ops.delete(b, geom=gone, context="FACES")
    # Halved as often as the longest edge needs and no more: a triangle of no area
    # gets its long edge back from each triangulation.
    longest = max(e.calc_length() for e in b.edges)
    for _ in range(int(np.ceil(np.log2(longest / LIGHT_STEP)))):
        bmesh.ops.triangulate(b, faces=b.faces[:], quad_method="SHORT_EDGE")
        # The two options split a triangle into triangles; without them each round
        # triangulates polygons into slivers, more of them every time.
        bmesh.ops.subdivide_edges(b, edges=[e for e in b.edges if e.calc_length() > LIGHT_STEP],
                                  cuts=1, use_grid_fill=True, use_single_edge=True)
    bmesh.ops.triangulate(b, faces=b.faces[:])
    b.to_mesh(picture.data)
    b.free()
    return picture


def export_pictures(bpy, objects, floors: list[float], out: str) -> None:
    """site.glb, site_1.glb, ...: one per storey's floor, z up as the viewer's scene is."""
    whole = join(bpy, objects)  # with its ceilings: what the light falls through and bounces off
    for image in bpy.data.images:
        size = max(image.size)
        if size > TEXTURE_MAX:
            image.scale(*(max(1, s * max(TEXTURE_MAX, size // 2) // size) for s in image.size))
    for k, floor in enumerate(floors):
        low = floor - SLAB if k else -np.inf
        top = floors[k + 1] - SLAB if k + 1 < len(floors) else floor + CUT_Z
        picture = cut(bpy, whole, low, floor + CUT_Z, top)
        bake_light(bpy, picture)
        path = os.path.join(out, f"site_{k}.glb" if k else "site.glb")
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                                  export_yup=False, export_image_format="JPEG",
                                  export_animations=False, export_vertex_color="ACTIVE")
        with open(path, "rb") as f:
            glb = f.read()
        with open(path, "wb") as f:
            f.write(unlit(glb, LIGHT_MAX))
        print(f"{path}: {len(picture.data.polygons)} triangles, {os.path.getsize(path) / 1e6:.0f} MB")
        bpy.data.objects.remove(picture)


def main(argv: list[str]) -> None:
    import bpy

    usd = None
    if argv[0] == "--usd":
        usd, argv = os.path.abspath(argv[1]), argv[2:]
    name, spots = argv[0], np.array(argv[1:], float).reshape(-1, 3)
    out = os.path.abspath(os.path.join(ms.REPO, "scenes", name))
    os.makedirs(out, exist_ok=True)
    if usd:
        solid = import_usd(bpy, usd).__contains__
    else:
        def solid(n):
            return not PRINT.search(n)
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    tris = read_triangles(bpy, objects, solid)
    voxels, points = site(tris)
    ms.write_occupied(os.path.join(out, "octomap.bt"), voxels, ms.RES)
    ms.write_pcd(os.path.join(out, "map.pcd"), points)
    track = [ms._line(x - 0.5, x + 0.5, y) for x, y, _ in spots]
    ms.write_poses(os.path.join(out, "poses.txt"), np.concatenate(track),
                   np.repeat(spots[:, 2], [len(t) for t in track]))
    print(f"{out}: {len(tris)} triangles, {len(voxels)} voxels, {len(points)} points", flush=True)
    export_pictures(bpy, objects, spots[:, 2].tolist(), out)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])
