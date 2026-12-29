"""scripts/blend_scene.py: what it makes of triangles (the Blender side is not
run here: the module imports bpy in main only)."""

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
