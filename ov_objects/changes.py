"""Compare two visits given in one common frame."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .association import Matcher, assign
from .geometry import EMPTY, OCCLUDED, SURFACE, boxes_apart, look_at, share_near, thin

UNCHANGED, MOVED, NEW, GONE, NOT_REOBSERVED = "unchanged", "moved", "new", "gone", "not_reobserved"
STATUSES = (UNCHANGED, MOVED, NEW, GONE, NOT_REOBSERVED)


@dataclass
class ChangeConfig:
    near: float = 0.05        # metres between points that count as the same place
    same_place: float = 0.5   # two-sided overlap needed for "unchanged"
    min_observed: float = 0.3  # share of a place that must be seen to judge it
    min_empty: float = 0.5    # share of the seen part that must be empty
    margin: float = 0.05      # metres the depth must lie beyond a point to call it empty
    min_views: int = 5        # keyframes an object needs before a change is reported for it


@dataclass
class Change:
    status: str
    first: int = None    # object ID in visit 1
    second: int = None   # object ID in visit 2
    score: float = 0.0
    distance: float = 0.0
    reason: str = ""
    place: dict = None   # what the other visit saw at this place


class Place:
    """What the other visit saw at the position of an object."""

    def __init__(self, points, visit, config, limit=600):
        self.box, self.tree = (points.min(0), points.max(0)), cKDTree(points)
        self.points = points = thin(points, limit)
        empty, surface, occluded = (np.zeros(len(points), dtype=int) for _ in range(3))
        for f in visit.frames:
            c = look_at(points, f.depth, visit.K, f.pose, margin=config.margin)
            empty += c == EMPTY
            surface += c == SURFACE
            occluded += c == OCCLUDED
        self.observed = (empty + surface) > 0
        is_empty = self.observed & (empty > surface)
        self.share = {
            "empty": float(is_empty.mean()), "surface": float((self.observed & ~is_empty).mean()),
            "occluded": float((~self.observed & (occluded > 0)).mean()),
            "never_in_view": float((~self.observed & (occluded == 0)).mean())}

    def verdict(self, config):
        """'empty', 'occupied', 'occluded' or 'never in view'."""
        s = self.share
        if s["empty"] + s["surface"] < config.min_observed:
            return "occluded" if s["occluded"] > s["never_in_view"] else "never in view"
        return "empty" if s["empty"] / (s["empty"] + s["surface"]) >= config.min_empty else "occupied"


def same_place_score(a: Place, b: Place, near):
    """Two-sided overlap over the parts that the other visit could see."""
    if boxes_apart(a.box, b.box, near):
        return 0.0
    share = []
    for x, y in ((a, b), (b, a)):
        seen = x.points[x.observed] if x.observed.sum() >= 10 else x.points
        share.append(share_near(seen, y.tree, near))
        if share[-1] == 0:
            return 0.0
    return 2 * share[0] * share[1] / sum(share)


def compare_visits(first, second, matcher: Matcher, config: ChangeConfig = None):
    config = config or ChangeConfig()
    A, B = first.objects, second.objects
    in_second = [Place(a.points, second, config) for a in A]
    in_first = [Place(b.points, first, config) for b in B]
    distance = np.array([[np.linalg.norm(a.center - b.center) for b in B] for a in A]).reshape(len(A), len(B))
    changes, left_a, left_b = [], set(range(len(A))), set(range(len(B)))

    # 1. Still in the same place.
    score = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            s = same_place_score(in_second[i], in_first[j], config.near)
            if s >= config.same_place and matcher.compatible(a, b):
                score[i, j] = s
    for i, j in assign(score, config.same_place):
        changes.append(Change(UNCHANGED, A[i].id, B[j].id, float(score[i, j]), float(distance[i, j])))
        left_a.discard(i)
        left_b.discard(j)

    # Scraps seen in a few keyframes cause most false reports, so they are not judged.
    few = "mapped from too few views to judge"
    for i in [i for i in left_a if A[i].views < config.min_views]:
        changes.append(Change(NOT_REOBSERVED, A[i].id, None, reason=few))
        left_a.discard(i)
    for j in [j for j in left_b if B[j].views < config.min_views]:
        changes.append(Change(NOT_REOBSERVED, None, B[j].id, reason=few))
        left_b.discard(j)

    # 2. The same object in another place.
    rows, cols = sorted(left_a), sorted(left_b)
    score = np.array([[matcher.moved_score(A[i], B[j], distance[i, j]) for j in cols] for i in rows])
    for r, c in assign(score.reshape(len(rows), len(cols)), 1e-9):
        i, j = rows[r], cols[c]
        changes.append(Change(MOVED, A[i].id, B[j].id, float(score[r, c]), float(distance[i, j])))
        left_a.discard(i)
        left_b.discard(j)

    # 3. The rest is judged by what the other visit saw at that place.
    for i in sorted(left_a):
        v = in_second[i].verdict(config)
        status = GONE if v == "empty" else NOT_REOBSERVED
        reason = {"empty": "old place seen again and empty",
                  "occupied": "old place seen again, a surface is still there",
                  "occluded": "old place occluded in visit 2",
                  "never in view": "old place never in view in visit 2"}[v]
        changes.append(Change(status, A[i].id, None, reason=reason, place=in_second[i].share))
    for j in sorted(left_b):
        v = in_first[j].verdict(config)
        status = NEW if v == "empty" else NOT_REOBSERVED
        reason = {"empty": "place was seen empty in visit 1",
                  "occupied": "place was seen in visit 1, a surface was already there",
                  "occluded": "newly observed area (occluded in visit 1)",
                  "never in view": "newly observed area (never in view in visit 1)"}[v]
        changes.append(Change(status, None, B[j].id, reason=reason, place=in_first[j].share))
    return changes
