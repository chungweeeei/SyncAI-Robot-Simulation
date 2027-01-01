"""scripts/blend_scene.py: what it makes of triangles (the Blender side is not
run here: the module imports bpy in main only)."""

import json
import os
import sys

import numpy as np

from syncai_sim import REPO_DIR
from syncai_sim.world.btree import TREE_MAX_VAL

sys.path.insert(0, os.path.join(REPO_DIR, "scripts"))
import blend_scene as bs  # noqa: E402


def quad(a, b, c, d):
    return np.array([[a, b, c], [a, c, d]], float)


def slab(z, x1=3.0, y1=2.0):
    return quad((0, 0, z), (x1, 0, z), (x1, y1, z), (0, y1, z))


def test_a_floor_fills_every_column_once_and_keeps_its_height():
    vox, pts = bs.site(slab(0.17))
    v = vox - TREE_MAX_VAL
    inside = v[(v[:, 0] >= 0) & (v[:, 0] < 30) & (v[:, 1] >= 0) & (v[:, 1] < 20)]
    assert len(inside) == 30 * 20 and (inside[:, 2] == 1).all()
    assert np.allclose(pts[:, 2], 0.17, atol=0.001)


def test_a_floor_on_a_voxel_boundary_is_in_the_voxel_under_it():
    vox, _ = bs.site(slab(0.0))
    assert set(vox[:, 2] - TREE_MAX_VAL) == {-1}


def test_the_underside_of_a_slab_thinner_than_a_voxel_is_no_height():
    _, pts = bs.site(np.concatenate([slab(0.17), slab(0.12)]))
    assert np.allclose(pts[:, 2], 0.17, atol=0.001)


def test_a_hollow_slab_has_no_surface_inside_and_a_room_stays_open():
    vox, pts = bs.site(np.concatenate([slab(0.0), slab(-0.2), slab(2.8)]))
    column = vox[(vox[:, 0] == TREE_MAX_VAL + 5) & (vox[:, 1] == TREE_MAX_VAL + 5)][:, 2]
    assert sorted(column - TREE_MAX_VAL) == [-3, -2, -1, 27]
    assert len(np.unique(vox, axis=0)) == len(vox)
    assert np.allclose(np.unique(np.round(pts[:, 2], 3)), [-0.2, 0.0, 2.8], atol=0.001)


def test_stairs_are_known_by_name_and_their_walls_are_not():
    assert all(bs.STAIRS.search(n) for n in ("atrium_upper_tread_003", "stairs_flight_2",
                                             "stairs_landing_1", "showroom_handrail_east"))
    assert not any(bs.STAIRS.search(n) for n in ("stairs_west_wall", "stairs_landing_2_back_wall",
                                                 "hall_s_ceiling_passage_north", "cafe_ceiling"))


def test_samples_are_dense_on_a_sliver_and_stay_on_the_triangle():
    tri = np.array([[[0, 0, 0], [10, 0, 0], [10, 0.01, 0]]], float)
    p = np.concatenate(list(bs.samples(tri)))
    assert len(p) < 2000
    x = np.sort(p[:, 0])
    assert x[0] == 0 and x[-1] == 10 and np.diff(x).max() <= bs.ms.POINT_STEP + 1e-9
    assert (p[:, 1] >= -1e-12).all() and (p[:, 1] <= p[:, 0] * 0.001 + 1e-9).all()


def test_print_is_left_out_and_furniture_is_not():
    assert all(bs.PRINT.search(n) for n in ("v2_shop_text_latin", "v2_small_board_lines", "x_mat_2"))
    assert not any(bs.PRINT.search(n) for n in ("v2_floor", "v2_table_material_box", "v2_hall_sofa"))


def test_light_is_one_value_across_an_edge_and_a_buried_corner_takes_its_triangles():
    tris = slab(0.0)
    normals = np.tile([0.0, 0.0, 1.0], (2, 1))
    light = np.ones((2, 3, 3))
    light[0, 0] = 3.0  # corner a, shared: 1 in the other triangle
    light[0, 1] = 0.0  # corner b, only here: inside something
    out = bs.smooth(tris, normals, light)
    assert np.allclose(out[0, 0], 2.0) and np.allclose(out[1, 0], 2.0)
    assert np.allclose(out[0, 1], 1.5)  # the mean of its triangle's 2 and 1
    assert (bs.smooth(tris, normals, np.zeros((2, 3, 3))) == 0).all()


def test_only_plain_materials_are_unlit_and_the_glb_stays_whole():
    doc = {"materials": [{"pbrMetallicRoughness": {"metallicFactor": 0, "baseColorFactor": [.5, .5, .5, 1]}},
                         {"pbrMetallicRoughness": {"metallicFactor": 0}, "alphaMode": "BLEND"},
                         {"pbrMetallicRoughness": {"metallicFactor": 1}},
                         {"pbrMetallicRoughness": {"metallicFactor": 0}, "emissiveFactor": [1, 1, 1]}],
           "meshes": [{"primitives": [{"material": m, "attributes": {"POSITION": 0, "COLOR_0": 1}}
                                      for m in range(4)]}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    rest = (4).to_bytes(4, "little") + b"BIN\0" + b"data"
    glb = b"glTF" + (2).to_bytes(4, "little") + (20 + len(text) + len(rest)).to_bytes(4, "little") \
        + len(text).to_bytes(4, "little") + b"JSON" + text + rest
    out = bs.unlit(glb, 4.0)
    n = int.from_bytes(out[12:16], "little")
    assert int.from_bytes(out[8:12], "little") == len(out) and n % 4 == 0 and out[20 + n:] == rest
    new = json.loads(out[20:20 + n])
    assert [("KHR_materials_unlit" in m.get("extensions", {})) for m in new["materials"]] \
        == [True, False, False, False]
    assert new["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] == [2, 2, 2, 1]
    assert ["COLOR_0" in p["attributes"] for p in new["meshes"][0]["primitives"]] \
        == [True, False, False, False]
