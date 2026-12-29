from types import SimpleNamespace

import numpy as np
from ov_objects.changes import GONE, MOVED, NEW, NOT_REOBSERVED, UNCHANGED, Change
from ov_objects.evaluation import map_quality, score_changes
from ov_objects.object_map import ObjectSummary, Visit


def obj(i, truth, n=100, x=0.0):
    p = np.random.default_rng(i).uniform(0, 0.3, (n, 3)) + [x, 0, 0]
    return ObjectSummary(i, p, "x", {"x": 1.0}, np.ones(4) / 2, 5, truth)


def visit(*objects):
    return Visit(list(objects), [], (1, 1, 1, 1))


TRUTH = {1: "moved", 2: "moved", 3: "new", 4: "removed"}  # everything else is unchanged


def test_perfect_result():
    a = visit(obj(1, 1), obj(2, 2), obj(3, 4), obj(4, 9))
    b = visit(obj(1, 1), obj(2, 2), obj(3, 3), obj(4, 9))
    r = score_changes(a, b, [Change(MOVED, 1, 1), Change(MOVED, 2, 2), Change(GONE, 3), Change(NEW, None, 3),
                             Change(UNCHANGED, 4, 4)], TRUTH)
    c = r["counts"]
    assert (c["moved_correct"], c["new_correct"], c["gone_correct"], c["unchanged_correct"]) == (2, 1, 1, 1)
    assert c["wrong_pairs"] == c["new_false"] == c["gone_false"] == c["unchanged_reported_changed"] == 0


def test_errors_are_counted_and_named():
    a = visit(obj(1, 1), obj(2, 2), obj(3, 4), obj(4, 9), obj(5, 8))
    b = visit(obj(1, 1), obj(2, 2), obj(3, 3), obj(4, 9), obj(5, 8))
    r = score_changes(a, b, [Change(MOVED, 1, 2), Change(UNCHANGED, 2, 1), Change(MOVED, 3, 3),
                             Change(GONE, 4), Change(NEW, None, 4), Change(MOVED, 5, 5)], TRUTH)
    c = r["counts"]
    assert c["moved_correct"] == 0 and c["wrong_pairs"] == 3
    assert c["gone_false"] == 1 and c["new_false"] == 1 and c["unchanged_reported_changed"] == 2
    row = {o["truth"]: o["outcome"] for o in r["objects"]}
    assert row[1].startswith("wrong pair") and row[3].startswith("wrong pair") and row[4].startswith("wrong pair")


def test_right_identity_but_missed_move_is_its_own_outcome():
    r = score_changes(visit(obj(1, 1)), visit(obj(1, 1)), [Change(UNCHANGED, 1, 1)], {1: "moved"})
    assert r["counts"]["moved_correct"] == 0 and r["counts"]["moved_called_unchanged"] == 1
    assert r["objects"][0]["outcome"] == "paired, but called unchanged"


def test_unmapped_and_unjudged_objects():
    r = score_changes(visit(obj(1, 4)), visit(), [Change(NOT_REOBSERVED, 1, reason="occluded")], {1: "moved", 4: "removed"})
    row = {o["truth"]: o["outcome"] for o in r["objects"]}
    assert row[1] == "not in map 1 or map 2" and row[4] == "not re-observed (occluded)"


def test_map_quality_finds_duplicates_and_mixtures():
    def with_truth(i, ids, x=0.0):
        s = obj(i, ids[0], x=x)
        return SimpleNamespace(id=i, points=s.points, truth_id=ids[0],
                               observations=[SimpleNamespace(truth_id=t) for t in ids])
    m = [with_truth(1, [5, 5, 5]), with_truth(1, [5, 5, 5]), with_truth(3, [6, 6, 7, 7]), with_truth(4, [5, 5], x=3.0)]
    q = map_quality(m)
    assert q["objects"] == 4 and q["duplicates"] == 1 and q["wrongly_merged"] == 1 and q["separate_parts"] == 1


def test_an_object_whose_other_half_went_to_a_wrong_partner_says_so():
    a, b = visit(obj(1, 1), obj(2, 2)), visit(obj(1, 1))
    r = score_changes(a, b, [Change(GONE, 1), Change(MOVED, 2, 1)], {1: "moved"})
    assert r["objects"][0]["outcome"] == "not paired: gone in map 1, paired with another object in map 2"
