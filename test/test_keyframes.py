import numpy as np
from ov_objects.observations import KeyframeStore
from synthetic import look

S = 1_000_000_000


def shift(x):
    T = np.eye(4)
    T[0, 3] = x
    return T


def poses(n):
    return [np.eye(4)] + [look((i * 0.2, 0, 1), (i * 0.2 + 1, 1, 1)) for i in range(1, n)]


def test_points_follow_a_pose_correction():
    store = KeyframeStore()
    P = poses(4)
    store.update([i * S for i in range(4)], P)
    corrected = [P[0], P[1], P[2], shift(0.5) @ P[3]]
    up = store.update([i * S for i in range(4)], corrected)
    assert abs(up.max_shift_m - 0.5) < 1e-9 and not up.added and not up.removed
    assert np.allclose(store.pose(3 * S), corrected[3])


def test_stamp_noise_from_the_double_is_tolerated():
    store = KeyframeStore()
    store.update([0, S, 2 * S], poses(3))
    up = store.update([0, S + 200, 2 * S - 300], poses(3))
    assert not up.added and not up.removed and store.key(S + 400_000) == S
    assert store.key(S + 5_000_000) is None


def test_culled_keyframe_follows_its_nearest_survivor():
    store = KeyframeStore()
    P = poses(5)
    store.update([i * S for i in range(5)], P)
    up = store.update([0, S, 2 * S, 4 * S], [P[0], P[1], P[2], P[4]])
    assert up.removed == [3 * S]
    assert np.allclose(store.pose(3 * S), P[3])
    C = shift(1.0)
    store.update([0, S, 2 * S, 4 * S], [P[0], C @ P[1], C @ P[2], C @ P[4]])
    assert np.allclose(store.pose(3 * S), C @ P[3])


def test_cull_and_correction_in_one_update_do_not_mix():
    store = KeyframeStore()
    P = poses(5)
    store.update([i * S for i in range(5)], P)
    C = shift(1.0)
    store.update([0, S, 2 * S, 4 * S], [P[0]] + [C @ P[i] for i in (1, 2, 4)])
    assert np.allclose(store.pose(3 * S), C @ P[3])


def test_chain_of_culled_keyframes():
    store = KeyframeStore()
    P = poses(6)
    store.update([i * S for i in range(6)], P)
    store.update([0, S, 2 * S, 3 * S, 5 * S], [P[i] for i in (0, 1, 2, 3, 5)])
    store.update([0, S, 5 * S], [P[i] for i in (0, 1, 5)])
    C = shift(-0.3)
    store.update([0, S, 5 * S], [P[0], C @ P[1], C @ P[5]])
    for k in (2, 3, 4):
        assert np.allclose(store.pose(k * S), C @ P[k])


def test_identity_pose_means_removed_except_for_the_first():
    store = KeyframeStore()
    P = poses(4)
    store.update([i * S for i in range(4)], P)
    up = store.update([i * S for i in range(4)], [P[0], P[1], np.eye(4), P[3]])
    assert up.removed == [2 * S] and 0 in store.poses
    assert np.allclose(store.pose(2 * S), P[2])


def test_whole_list_replaced_is_reported_as_reset():
    store = KeyframeStore()
    store.update([i * S for i in range(4)], poses(4))
    up = store.update([(i + 10) * S for i in range(4)], poses(4))
    assert up.reset and store.resets == 1
