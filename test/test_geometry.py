import numpy as np
from ov_objects import geometry as g
from synthetic import K, Box, look, render, unit

BOX = Box(1, (0, 0, 0.5), (0.6, 0.4, 1.0), "box", unit(1))
T = look((2.0, 0.3, 1.2), (0, 0, 0.5))


def test_backprojection_lands_on_the_box_surface():
    depth, ids = render([BOX], T)
    world = g.transform(T, g.backproject(depth, ids == 1, K))
    assert len(world) > 500
    d = np.abs(world - np.array(BOX.center)) - np.array(BOX.size) / 2
    # Every point is on a face: the largest signed distance to the faces is zero.
    assert np.abs(d.max(axis=1)).max() < 1e-3


def test_backprojection_ignores_invalid_and_far_depth():
    depth = np.full((4, 4), 2.0, np.float32)
    depth[0, 0], depth[0, 1], depth[0, 2] = 0.0, np.nan, 9.0
    assert len(g.backproject(depth, np.ones((4, 4), bool), (1, 1, 2, 2), zmax=5.0)) == 13


def test_quaternion_matches_known_rotation():
    q = np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    assert np.allclose(g.quaternion_to_matrix(q) @ [1, 0, 0], [0, 1, 0])


def test_largest_cluster_drops_a_detached_group():
    r = np.random.default_rng(0)
    a, b = r.uniform(0, 0.2, (300, 3)), r.uniform(0, 0.2, (40, 3)) + [2, 0, 0]
    keep = g.largest_cluster(np.vstack([a, b]), 0.08)
    assert keep[:300].all() and not keep[300:].any()


def test_overlap_is_directional():
    small = np.random.default_rng(0).uniform(0, 0.1, (200, 3))
    large = np.vstack([small, np.random.default_rng(1).uniform(1, 2, (800, 3))])
    ab, ba = g.overlap(small, large, 0.02)
    assert ab > 0.95 and ba < 0.3


def test_look_at_tells_empty_surface_occluded_and_outside_apart():
    wall = Box(2, (1.0, 0, 0.6), (0.1, 3.0, 1.2), "screen", unit(2))
    points = g.transform(T, g.backproject(*[f(render([BOX], T)) for f in (lambda r: r[0], lambda r: r[1] == 1)], K))
    assert (g.look_at(points, render([BOX], T)[0], K, T) == g.SURFACE).mean() > 0.99
    # The lowest points touch the floor, so the floor is a surface at their position.
    empty = g.look_at(points, render([], T)[0], K, T)
    assert (empty[points[:, 2] > 0.15] == g.EMPTY).all() and not (empty == g.OCCLUDED).any()
    assert (g.look_at(points, render([wall], T)[0], K, T) == g.OCCLUDED).mean() > 0.9
    away = look((2.0, 0.3, 1.2), (4, 0.3, 1.2))
    assert (g.look_at(points, render([], away)[0], K, away) == g.OUTSIDE).all()


def test_quaternion_round_trip():
    r = np.random.default_rng(3)
    for _ in range(50):
        q = r.normal(size=4)
        R = g.quaternion_to_matrix(q)
        assert np.allclose(g.quaternion_to_matrix(g.matrix_to_quaternion(R)), R, atol=1e-9)


def test_voxel_downsample_averages_each_cell_once():
    p = np.array([[0.01, 0.01, 0.01], [0.03, 0.03, 0.03], [-0.01, 0.01, 0.01], [5.0, -3.0, 2.0]])
    q = g.voxel_downsample(p, 0.05)
    assert len(q) == 3
    assert min(np.linalg.norm(q - [0.02, 0.02, 0.02], axis=1)) < 1e-12
    r = np.random.default_rng(0).uniform(-3, 3, (20000, 3))
    cells = {tuple(c) for c in np.floor(r / 0.2).astype(int)}
    assert len(g.voxel_downsample(r, 0.2)) == len(cells)
