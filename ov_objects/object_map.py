"""Object map of one visit: association, merging, saving and loading."""
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .association import Matcher, assign
from .geometry import (SURFACE, boxes_apart, look_at, rotation_angle_deg, share_near, thin, transform,
                       voxel_downsample)
from .observations import KeyframeStore


@dataclass
class MapConfig:
    voxel: float = 0.025          # point spacing of an object
    near: float = 0.05            # two points this close count as the same place
    min_association: float = 0.3  # two-sided overlap needed to join an object
    sure_overlap: float = 0.6     # nothing moves within a visit, so this much needs no other evidence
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
        self._votes = self._descriptor = None
        self.set_points(None)

    def set_points(self, points, used=None):
        self.points = points
        self.used = used or {}  # keyframe -> pose with which the points were placed
        self._tree = None
        self.box = (points.min(0), points.max(0)) if points is not None and len(points) else None
        self.version = getattr(self, "version", 0) + 1

    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.points)
        return self._tree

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
        self.K_thin = tuple(k / self.config.depth_stride for k in self.K)
        self.keyframes = KeyframeStore()
        self.objects = []
        self.depths = {}
        self._next_id = 1
        self._since_merge = 0
        self._distinct = {}  # pairs already found to be different, with their versions

    # Poses -----------------------------------------------------------------
    def update_keyframes(self, stamps, poses):
        up = self.keyframes.update(stamps, poses)
        if up.removed or up.max_shift_m > 1e-3 or up.max_turn_deg > 0.05:
            for o in self.objects:
                if o.points is not None and self._outdated(o):
                    o.set_points(None)
            if up.max_shift_m > self.config.merge_after_shift:
                self.merge()
        return up

    def _outdated(self, obj, metres=0.005, degrees=0.2):
        """Has any keyframe of this object moved since its points were placed?"""
        for k, old in obj.used.items():
            new = self.keyframes.pose(k)
            if new is None or np.abs(new[:3, 3] - old[:3, 3]).max() > metres:
                return True
            if np.abs(new[:3, :3] - old[:3, :3]).max() > np.radians(degrees) and \
                    rotation_angle_deg(old[:3, :3].T @ new[:3, :3]) > degrees:
                return True
        return False

    def world_points(self, obj):
        if obj.points is None:
            used, parts = {}, []
            for o in obj.observations:
                T = self.keyframes.pose(o.keyframe)
                if T is not None:
                    used[o.keyframe] = T
                    parts.append(transform(T, o.points))
            obj.set_points(voxel_downsample(np.concatenate(parts), self.config.voxel) if parts
                           else np.zeros((0, 3)), used)
        return obj.points

    def _join(self, obj, observation, world, T):
        """Add one observation without placing all earlier ones again."""
        points, used = self.world_points(obj), obj.used
        obj.observations.append(observation)
        obj.touch()
        if len(points):
            obj.set_points(voxel_downsample(np.concatenate([points, world]), self.config.voxel),
                           {**used, observation.keyframe: T})

    # Objects ---------------------------------------------------------------
    def add_keyframe(self, key, observations, depth, thinned=False):
        """Join the detections of one keyframe to the map. Returns the object of each."""
        T = self.keyframes.pose(key)
        if T is None or key in self.depths:
            return []
        depth = depth if thinned else depth[::self.config.depth_stride, ::self.config.depth_stride].copy()
        self.depths[key] = depth
        score = np.zeros((len(observations), len(self.objects)))
        worlds = [transform(T, o.points) for o in observations]
        boxes = [(w.min(0), w.max(0)) for w in worlds]
        trees = [cKDTree(w) for w in worlds]
        for j, obj in enumerate(self.objects):
            pts = self.world_points(obj)
            near = [i for i, box in enumerate(boxes) if len(pts) and not boxes_apart(box, obj.box, self.config.near)]
            if not near:
                continue
            # Only the part of the object this camera can see has to be covered.
            sample = thin(pts, 1500)
            visible = sample[look_at(sample, depth, self.K_thin, T) == SURFACE]
            for i in near:
                s = self._two_sided(worlds[i], trees[i], obj, visible)
                if s >= self.config.sure_overlap or (s >= self.config.min_association and
                                                     self.matcher.compatible(SingleView(observations[i]), obj)):
                    score[i, j] = s
        result = [None] * len(observations)
        for i, j in assign(score, self.config.min_association):
            self._join(self.objects[j], observations[i], worlds[i], T)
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

    def _two_sided(self, detection, tree, obj, visible):
        """Harmonic mean of both coverages. A book on a table covers little of the table."""
        inside = share_near(detection, obj.tree, self.config.near)
        if inside == 0 or len(visible) < 10:
            return inside
        covered = share_near(visible, tree, self.config.near)
        return 2 * inside * covered / (inside + covered) if covered else 0.0

    def merge(self):
        """Join duplicates: same place, compatible, and hardly ever detected side by side."""
        self._since_merge = 0
        for o in self.objects:
            self.world_points(o)
        i = 0
        while i < len(self.objects):
            a = self.objects[i]
            b = next((b for b in self.objects[i + 1:] if self._duplicates(a, b)), None)
            if b is None:
                i += 1
                continue
            a.observations += b.observations
            a.touch()
            self.world_points(a)
            self.objects.remove(b)
            i = 0  # the grown object may now touch an earlier one
        alive = {o.id for o in self.objects}
        self._distinct = {k: v for k, v in self._distinct.items() if k[0] in alive and k[1] in alive}

    def _duplicates(self, a, b):
        versions = (a.version, b.version)
        if self._distinct.get((a.id, b.id)) == versions:
            return False
        if self._same_thing(a, b):
            return True
        self._distinct[(a.id, b.id)] = versions
        return False

    def _same_thing(self, a, b):
        if a.box is None or b.box is None or boxes_apart(a.box, b.box, self.config.near):
            return False
        a_in_b = share_near(a.points, b.tree, self.config.near)
        b_in_a = share_near(b.points, a.tree, self.config.near)
        if max(a_in_b, b_in_a) < self.config.merge_overlap:
            return False
        fa, fb = ({o.keyframe for o in x.observations} for x in (a, b))
        if len(fa & fb) > self.config.max_seen_together * min(len(fa), len(fb)):
            return False
        small, large, keys = (a, b, fa) if a_in_b >= b_in_a else (b, a, fb)
        cover = self._cover(small, large, keys)
        return cover >= self.config.sure_overlap or (cover >= self.config.merge_cover and self.matcher.compatible(a, b))

    def _cover(self, small, large, keys):
        """Share of `large` that `small` covers, over what the views of `small` could see."""
        points = thin(large.points, 1500)
        seen = np.zeros(len(points), dtype=bool)
        for k in sorted(keys)[::max(1, len(keys) // 5)]:
            seen |= look_at(points, self.depths[k], self.K_thin, self.keyframes.pose(k)) == SURFACE
        return share_near(points[seen], small.tree, self.config.near) if seen.sum() >= 10 else 1.0

    def confirmed(self):
        return [o for o in self.objects if o.views >= self.config.min_views and len(self.world_points(o))]

    def export(self, T_apartment_world=None):
        T = np.eye(4) if T_apartment_world is None else T_apartment_world
        objects = [ObjectSummary(o.id, transform(T, self.world_points(o)), o.label, o.label_votes,
                                 o.descriptor, o.views, o.truth_id) for o in self.confirmed()]
        frames = [Frame(k, T @ p, self.depths[k]) for k in sorted(self.depths)
                  if (p := self.keyframes.pose(k)) is not None]
        return Visit(objects, frames, self.K_thin)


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
