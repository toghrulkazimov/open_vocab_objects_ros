"""Object map of one visit: association, merging, saving and loading."""
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .association import Matcher, assign
from .geometry import SURFACE, look_at, overlap, transform, voxel_downsample
from .observations import KeyframeStore


@dataclass
class MapConfig:
    voxel: float = 0.025          # point spacing of an object
    near: float = 0.05            # two points this close count as the same place
    min_association: float = 0.3  # two-sided overlap needed to join an object
    merge_overlap: float = 0.6    # share of the smaller object that must lie on the larger one
    merge_cover: float = 0.4      # share of the visible larger object the smaller one must cover
    max_seen_together: float = 0.2  # objects often detected side by side are different
    min_views: int = 3            # keyframes needed before an object is shown
    descriptor_views: int = 5     # best views averaged into the descriptor
    merge_every: int = 10         # keyframes
    merge_after_shift: float = 0.05  # metres of pose correction that trigger a merge
    depth_stride: int = 2         # kept depth images are thinned by this factor


class MapObject:
    def __init__(self, object_id, observation, descriptor_views=5):
        self.id = object_id
        self.observations = [observation]
        self.descriptor_views = descriptor_views
        self.touch()

    def touch(self):
        """Forget derived values after a change."""
        self._votes = self._descriptor = self.points = None

    @property
    def views(self):
        return len({o.keyframe for o in self.observations})

    @property
    def label_votes(self):
        if self._votes is None:
            votes = defaultdict(float)
            for o in self.observations:
                if o.label:
                    votes[o.label] += o.score
            total = sum(votes.values())
            self._votes = {k: v / total for k, v in votes.items()} if total else {}
        return self._votes

    @property
    def label(self):
        return max(self.label_votes, key=self.label_votes.get) if self.label_votes else ""

    @property
    def descriptor(self):
        """Normalised mean over the largest views."""
        if self._descriptor is None:
            best = sorted((o for o in self.observations if o.descriptor is not None),
                          key=lambda o: -o.area)[:self.descriptor_views]
            if best:
                m = np.mean([o.descriptor for o in best], axis=0)
                self._descriptor = m / np.linalg.norm(m)
        return self._descriptor

    @property
    def truth_id(self):
        """Most frequent dataset ID of the masks. For scoring only, never for matching."""
        return Counter(o.truth_id for o in self.observations).most_common(1)[0][0]


class SingleView:
    """Gives one observation the same interface as an object."""

    def __init__(self, o):
        self.label_votes = {o.label: 1.0} if o.label else {}
        self.descriptor = o.descriptor


class ObjectMap:
    def __init__(self, matcher: Matcher, K, config: MapConfig = None):
        self.matcher, self.K, self.config = matcher, tuple(map(float, K)), config or MapConfig()
        self.keyframes = KeyframeStore()
        self.objects = []
        self.depths = {}
        self._next_id = 1
        self._since_merge = 0

    # Poses -----------------------------------------------------------------
    def update_keyframes(self, stamps, poses):
        up = self.keyframes.update(stamps, poses)
        if up.removed or up.max_shift_m > 1e-4 or up.max_turn_deg > 1e-2:
            for o in self.objects:
                o.points = None
            if up.max_shift_m > self.config.merge_after_shift:
                self.merge()
        return up

    def world_points(self, obj):
        if obj.points is None:
            parts = [transform(T, o.points) for o in obj.observations
                     if (T := self.keyframes.pose(o.keyframe)) is not None]
            obj.points = voxel_downsample(np.concatenate(parts), self.config.voxel) if parts else np.zeros((0, 3))
        return obj.points

    # Objects ---------------------------------------------------------------
    def add_keyframe(self, key, observations, depth):
        """Join the detections of one keyframe to the map. Returns the object of each."""
        T = self.keyframes.pose(key)
        if T is None or key in self.depths:
            return []
        self.depths[key] = depth[::self.config.depth_stride, ::self.config.depth_stride].copy()
        score = np.zeros((len(observations), len(self.objects)))
        worlds = [transform(T, o.points) for o in observations]
        for j, obj in enumerate(self.objects):
            pts = self.world_points(obj)
            if len(pts) == 0:
                continue
            lo, hi = pts.min(0) - self.config.near, pts.max(0) + self.config.near
            near = [i for i, w in enumerate(worlds) if (w.min(0) <= hi).all() and (w.max(0) >= lo).all()]
            if not near:
                continue
            # Only the part of the object this camera can see has to be covered.
            visible = pts[look_at(pts, depth, self.K, T) == SURFACE]
            for i in near:
                if self.matcher.compatible(SingleView(observations[i]), obj):
                    score[i, j] = self._two_sided(worlds[i], pts, visible)
        result = [None] * len(observations)
        for i, j in assign(score, self.config.min_association):
            self.objects[j].observations.append(observations[i])
            self.objects[j].touch()
            result[i] = self.objects[j]
        for i, o in enumerate(observations):
            if result[i] is None:
                result[i] = MapObject(self._next_id, o, self.config.descriptor_views)
                self.objects.append(result[i])
                self._next_id += 1
        self._since_merge += 1
        if self._since_merge >= self.config.merge_every:
            self.merge()
        return result

    def _two_sided(self, detection, pts, visible):
        """Harmonic mean of both coverages. A book on a table covers little of the table."""
        inside, _ = overlap(detection, pts, self.config.near)
        if inside == 0 or len(visible) < 10:
            return inside
        _, covered = overlap(detection, visible, self.config.near)
        return 2 * inside * covered / (inside + covered) if covered else 0.0

    def merge(self):
        """Join duplicates: same place, compatible, and hardly ever detected side by side."""
        self._since_merge = 0
        changed = True
        while changed:
            changed = False
            for i, a in enumerate(self.objects):
                for b in self.objects[i + 1:]:
                    if self._duplicates(a, b):
                        a.observations += b.observations
                        a.touch()
                        self.objects.remove(b)
                        changed = True
                        break
                if changed:
                    break

    def _duplicates(self, a, b):
        pa, pb = self.world_points(a), self.world_points(b)
        a_in_b, b_in_a = overlap(pa, pb, self.config.near)
        if max(a_in_b, b_in_a) < self.config.merge_overlap:
            return False
        fa, fb = ({o.keyframe for o in x.observations} for x in (a, b))
        if len(fa & fb) > self.config.max_seen_together * min(len(fa), len(fb)):
            return False
        if not self.matcher.compatible(a, b):
            return False
        small, large, keys = (pa, pb, fa) if a_in_b >= b_in_a else (pb, pa, fb)
        return self._cover(small, large, keys) >= self.config.merge_cover

    def _cover(self, small, large, keys):
        """Share of `large` that `small` covers, over what the views of `small` could see."""
        K = tuple(k / self.config.depth_stride for k in self.K)
        seen = np.zeros(len(large), dtype=bool)
        for k in sorted(keys)[::max(1, len(keys) // 5)]:
            seen |= look_at(large, self.depths[k], K, self.keyframes.pose(k)) == SURFACE
        return overlap(large[seen], small, self.config.near)[0] if seen.sum() >= 10 else 1.0

    def confirmed(self):
        return [o for o in self.objects if o.views >= self.config.min_views and len(self.world_points(o))]

    def export(self, T_apartment_world=None):
        T = np.eye(4) if T_apartment_world is None else T_apartment_world
        objects = [ObjectSummary(o.id, transform(T, self.world_points(o)), o.label, o.label_votes,
                                 o.descriptor, o.views, o.truth_id) for o in self.confirmed()]
        frames = [Frame(k, T @ p, self.depths[k]) for k in sorted(self.depths)
                  if (p := self.keyframes.pose(k)) is not None]
        s = self.config.depth_stride
        return Visit(objects, frames, tuple(k / s for k in self.K))


# Finished maps -------------------------------------------------------------
@dataclass
class ObjectSummary:
    id: int
    points: np.ndarray
    label: str
    label_votes: dict
    descriptor: np.ndarray
    views: int
    truth_id: int = -1

    @property
    def center(self):
        return (self.points.min(0) + self.points.max(0)) / 2

    @property
    def size(self):
        return self.points.max(0) - self.points.min(0)


@dataclass
class Frame:
    stamp: int
    pose: np.ndarray   # camera to common frame
    depth: np.ndarray  # metres, thinned


@dataclass
class Visit:
    objects: list
    frames: list
    K: tuple           # intrinsics of the thinned depth images
    info: dict = field(default_factory=dict)


def save_visit(visit, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    none = next((np.zeros_like(o.descriptor) for o in visit.objects if o.descriptor is not None), np.zeros(1))
    np.savez_compressed(
        folder / "objects.npz",
        counts=np.array([len(o.points) for o in visit.objects], dtype=int),
        points=np.concatenate([o.points for o in visit.objects] or [np.zeros((0, 3))]).astype(np.float32),
        descriptors=np.array([none if o.descriptor is None else o.descriptor for o in visit.objects], dtype=np.float32))
    np.savez_compressed(
        folder / "frames.npz",
        stamps=np.array([f.stamp for f in visit.frames], dtype=np.int64),
        poses=np.array([f.pose for f in visit.frames]).reshape(-1, 4, 4),
        depth_mm=np.array([np.clip(np.nan_to_num(f.depth) * 1000, 0, 65535) for f in visit.frames]).astype(np.uint16))
    meta = {"K": visit.K, "info": visit.info, "objects": [
        {"id": o.id, "label": o.label, "label_votes": o.label_votes, "views": o.views, "truth_id": int(o.truth_id),
         "center": np.round(o.center, 3).tolist(), "size": np.round(o.size, 3).tolist()} for o in visit.objects]}
    (folder / "map.json").write_text(json.dumps(meta, indent=1))


def load_visit(folder):
    folder = Path(folder)
    meta = json.loads((folder / "map.json").read_text())
    a, f = np.load(folder / "objects.npz"), np.load(folder / "frames.npz")
    pts = np.split(a["points"].astype(np.float64), np.cumsum(a["counts"])[:-1]) if len(a["counts"]) else []
    objects = []
    for m, p, d in zip(meta["objects"], pts, a["descriptors"].astype(np.float64)):
        n = np.linalg.norm(d)
        objects.append(ObjectSummary(m["id"], p, m["label"], m["label_votes"], d / n if n else None,
                                     m["views"], m["truth_id"]))
    depth = f["depth_mm"].astype(np.float32) / 1000
    frames = [Frame(int(s), T, d) for s, T, d in zip(f["stamps"], f["poses"], depth)]
    return Visit(objects, frames, tuple(meta["K"]), meta.get("info", {}))
