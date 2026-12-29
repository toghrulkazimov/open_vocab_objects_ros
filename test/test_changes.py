from dataclasses import replace

import numpy as np
import pytest
from ov_objects.association import MODES, Matcher
from ov_objects.changes import GONE, MOVED, NEW, NOT_REOBSERVED, UNCHANGED, compare_visits
from scenes import visit
from synthetic import Box, look, orbit, unit

SHELF = Box(1, (-2.0, 0, 0.6), (0.4, 1.0, 1.2), "shelf", unit(1))
CHAIR = Box(2, (1.5, 0, 0.45), (0.5, 0.5, 0.9), "chair", unit(2))
LAMP = Box(3, (0, 1.8, 0.7), (0.3, 0.3, 1.4), "lamp", unit(3))
PLANT = Box(4, (0, -1.8, 0.4), (0.4, 0.4, 0.8), "plant", unit(4))
A = orbit((0, 0, 0.5), radius=3.2, height=1.8, n=16)
B = orbit((0, 0, 0.5), radius=3.1, height=1.7, n=16, start=0.2)


def moved(box, to):
    return replace(box, center=(to[0], to[1], box.center[2]))


def run(first, second, mode, a=A, b=B):
    m = Matcher(mode)
    v1, v2 = visit(first, a, m, 0), visit(second, b, m, 1)
    return v1, v2, compare_visits(v1, v2, m)


def by_truth(v1, v2, changes):
    """{(truth 1, truth 2): status}"""
    t1, t2 = {o.id: o.truth_id for o in v1.objects}, {o.id: o.truth_id for o in v2.objects}
    return {(t1.get(c.first), t2.get(c.second)): c.status for c in changes}


@pytest.mark.parametrize("mode", MODES)
def test_nothing_changed(mode):
    r = by_truth(*run([SHELF, CHAIR, LAMP], [SHELF, CHAIR, LAMP], mode))
    assert r == {(1, 1): UNCHANGED, (2, 2): UNCHANGED, (3, 3): UNCHANGED}


@pytest.mark.parametrize("mode", ["label", "appearance"])
def test_moved_object_is_recognised(mode):
    r = by_truth(*run([SHELF, CHAIR], [SHELF, moved(CHAIR, (0.2, 1.5))], mode))
    assert r == {(1, 1): UNCHANGED, (2, 2): MOVED}


def test_geometry_alone_reports_a_far_move_as_gone_and_new():
    r = by_truth(*run([SHELF, CHAIR], [SHELF, moved(CHAIR, (0.2, 1.5))], "geometry"))
    assert r == {(1, 1): UNCHANGED, (2, None): GONE, (None, 2): NEW}


@pytest.mark.parametrize("mode", MODES)
def test_new_and_gone(mode):
    r = by_truth(*run([SHELF, LAMP], [SHELF, PLANT], mode))
    assert r == {(1, 1): UNCHANGED, (3, None): GONE, (None, 4): NEW}


@pytest.mark.parametrize("mode", MODES)
def test_occluded_place_is_not_reported_as_gone(mode):
    """A tall screen hides the lamp's old place in every view of visit 2."""
    screen = Box(9, (0, 0.9, 0.95), (2.6, 0.1, 1.9), "screen", unit(9))
    front = [look((x, -2.8, 1.2), (0, 1.0, 0.8)) for x in np.linspace(-0.8, 0.8, 8)]
    v1, v2, changes = run([SHELF, LAMP], [SHELF, screen], mode, a=A, b=front)
    r = by_truth(v1, v2, changes)
    assert r[(3, None)] == NOT_REOBSERVED
    assert "occluded" in next(c.reason for c in changes if c.first is not None and c.status == NOT_REOBSERVED)


@pytest.mark.parametrize("mode", MODES)
def test_place_never_visited_again_is_not_reported_as_gone(mode):
    west = [look((-0.2, y, 1.4), (-2.0, 0, 0.6)) for y in np.linspace(-0.8, 0.8, 6)]
    r = by_truth(*run([SHELF, CHAIR], [SHELF, CHAIR], mode, b=west))
    assert r == {(1, 1): UNCHANGED, (2, None): NOT_REOBSERVED}


def test_object_in_an_area_not_seen_before_is_not_called_new():
    west = [look((-0.2, y, 1.4), (-2.0, 0, 0.6)) for y in np.linspace(-0.8, 0.8, 6)]
    v1, v2, changes = run([SHELF, CHAIR], [SHELF, CHAIR], "appearance", a=west, b=A)
    c = next(c for c in changes if c.first is None)
    assert c.status == NOT_REOBSERVED and "newly observed area" in c.reason


def test_label_alone_pairs_two_different_chairs_but_appearance_does_not():
    """One chair was removed and a different one was added."""
    other = Box(7, (0.2, 1.5, 0.45), (0.5, 0.5, 0.9), "chair", unit(7))
    label = by_truth(*run([SHELF, CHAIR], [SHELF, other], "label"))
    look_ = by_truth(*run([SHELF, CHAIR], [SHELF, other], "appearance"))
    assert label[(2, 7)] == MOVED
    assert look_[(2, None)] == GONE and look_[(None, 7)] == NEW


def test_identical_twins_are_paired_one_to_one_by_the_shorter_move():
    twin = replace(CHAIR, id=5, center=(0.0, -1.8, 0.45))
    first, second = [SHELF, CHAIR, twin], [SHELF, moved(CHAIR, (1.4, 1.2)), moved(twin, (-0.9, -2.2))]
    for mode in ("label", "appearance"):
        r = by_truth(*run(first, second, mode))
        assert r[(2, 2)] == MOVED and r[(5, 5)] == MOVED


def test_a_scrap_seen_in_few_keyframes_is_not_reported_as_a_change():
    v1, v2, changes = run([SHELF, CHAIR], [SHELF, CHAIR], "appearance")
    v2.objects = [o for o in v2.objects if o.truth_id != 2]
    chair = next(o for o in v1.objects if o.truth_id == 2)
    chair.views = 4
    c = next(c for c in compare_visits(v1, v2, Matcher("appearance")) if c.first == chair.id)
    assert c.status == NOT_REOBSERVED and "too few views" in c.reason
