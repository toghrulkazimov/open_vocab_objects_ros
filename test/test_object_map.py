import numpy as np
import pytest
from ov_objects.association import MODES, Matcher, assign
from ov_objects.object_map import MapConfig, ObjectMap, load_visit, save_visit
from scenes import S, build, observe
from synthetic import K, Box, look, orbit, render, unit

CHAIR = Box(1, (0.9, 0, 0.45), (0.5, 0.5, 0.9), "chair", unit(1))
TABLE = Box(2, (-0.6, 0, 0.35), (1.0, 0.8, 0.7), "table", unit(2))
CUP = Box(3, (-0.6, 0, 0.78), (0.12, 0.12, 0.16), "cup", unit(3))
BOOK = Box(4, (-0.35, 0.2, 0.72), (0.25, 0.2, 0.04), "book", unit(4))
CAMERAS = orbit((0, 0, 0.5), radius=2.3, height=1.7, n=10)


def test_assignment_is_one_to_one_and_respects_the_threshold():
    score = np.array([[0.9, 0.8], [0.85, 0.1], [0.2, 0.1]])
    assert sorted(assign(score, 0.3)) == [(0, 1), (1, 0)]
    assert assign(np.zeros((0, 3)), 0.3) == []


@pytest.mark.parametrize("mode", MODES)
def test_each_object_becomes_exactly_one_map_object(mode):
    m = build([CHAIR, TABLE, CUP, BOOK], CAMERAS, Matcher(mode))
    truth = sorted(o.truth_id for o in m.confirmed())
    assert truth == [1, 2, 3, 4]
    for o in m.confirmed():
        assert {x.truth_id for x in o.observations} == {o.truth_id}


def test_label_is_voted_and_descriptor_is_a_unit_vector():
    m = build([CHAIR], CAMERAS, Matcher("appearance"))
    o, = m.confirmed()
    o.observations[0].label = "sofa"
    o.touch()
    assert o.label == "chair" and abs(np.linalg.norm(o.descriptor) - 1) < 1e-9


def test_objects_seen_too_rarely_are_not_shown():
    m = build([CHAIR], CAMERAS[:2], Matcher("geometry"), config=MapConfig(min_views=3))
    assert len(m.objects) == 1 and m.confirmed() == []


def test_objects_follow_a_pose_correction():
    m = build([CHAIR], CAMERAS, Matcher("geometry"))
    before = m.world_points(m.confirmed()[0]).mean(0)
    C = np.eye(4)
    C[:3, 3] = [0.4, -0.2, 0.1]
    stamps = sorted(m.keyframes.poses)
    m.update_keyframes(stamps, [C @ m.keyframes.poses[s] for s in stamps])
    assert np.allclose(m.world_points(m.confirmed()[0]).mean(0) - before, C[:3, 3], atol=0.03)


def test_duplicates_from_drift_merge_after_the_loop_closes():
    """The second half of the path has 0.6 m drift until a loop closure removes it."""
    rng = np.random.default_rng(0)
    m = ObjectMap(Matcher("geometry"), K, MapConfig())
    cams = orbit((0.9, 0, 0.45), radius=1.8, height=1.5, n=10, span=np.pi / 2)
    W = np.linalg.inv(cams[0])
    true = [np.eye(4)] + [W @ T for T in cams[1:]]
    drift = np.eye(4)
    drift[:3, 3] = [0.6, 0, 0]
    est = [T if i < 5 else drift @ T for i, T in enumerate(true)]
    for i, T in enumerate(cams):
        m.update_keyframes([j * S for j in range(i + 1)], est[:i + 1])
        depth, obs = observe([CHAIR], T, i * S, rng)
        m.add_keyframe(i * S, obs, depth)
    assert len(m.confirmed()) == 2
    m.update_keyframes([j * S for j in range(10)], true)
    m.merge()
    assert len(m.confirmed()) == 1


def test_two_things_seen_side_by_side_never_merge():
    """A book lies fully within reach of the table surface, but both are seen at once."""
    m = build([TABLE, BOOK], CAMERAS, Matcher("geometry"))
    assert len(m.confirmed()) == 2


def test_save_and_load_round_trip(tmp_path):
    m = build([CHAIR, TABLE], CAMERAS, Matcher("appearance"))
    v = m.export(T_apartment_world=CAMERAS[0])
    save_visit(v, tmp_path / "map")
    w = load_visit(tmp_path / "map")
    assert [o.id for o in w.objects] == [o.id for o in v.objects]
    for a, b in zip(v.objects, w.objects):
        assert a.label == b.label and a.views == b.views and a.truth_id == b.truth_id
        assert np.allclose(a.points, b.points, atol=1e-5) and np.allclose(a.descriptor, b.descriptor, atol=1e-5)
    assert len(w.frames) == len(v.frames) and np.allclose(w.frames[3].pose, v.frames[3].pose)
    assert np.allclose(w.frames[3].depth, v.frames[3].depth, atol=2e-3)
    assert np.allclose(w.K, v.K)


def test_book_is_not_absorbed_when_the_detector_misses_the_table():
    """A book is laid on a mapped table. All its points are near the table top, but it
    covers little of what the camera sees of the table."""
    rng = np.random.default_rng(0)
    m = ObjectMap(Matcher("geometry"), K, MapConfig())
    W = np.linalg.inv(CAMERAS[0])
    for i, T in enumerate(CAMERAS):
        m.update_keyframes([j * S for j in range(i + 1)], [np.eye(4)] + [W @ C for C in CAMERAS[1:i + 1]])
        depth, obs = observe([TABLE] if i < 5 else [TABLE, BOOK], T, i * S, rng)
        m.add_keyframe(i * S, [o for o in obs if o.truth_id == (2 if i < 5 else 4)], depth)
    assert {o.truth_id for o in m.objects[0].observations} == {2}
    assert len(m.objects) == 2
