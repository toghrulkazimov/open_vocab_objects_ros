"""Keyframe poses and the anchoring of observations to them.

vS-Graphs republishes all current keyframes with their current optimised poses. An
observation stores its points in its own camera frame and an anchor (keyframe, relative
pose), so it follows every later pose correction.
"""
import logging
from dataclasses import dataclass, field

import numpy as np

from .geometry import rotation_angle_deg

log = logging.getLogger("ov_objects")
TOLERANCE_NS = 1_000_000  # stamps pass through a double in vS-Graphs


@dataclass
class Update:
    added: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    max_shift_m: float = 0.0
    max_turn_deg: float = 0.0
    reset: bool = False


class KeyframeStore:
    """Latest keyframe list, keyed by capture time in nanoseconds."""

    def __init__(self, tolerance_ns=TOLERANCE_NS):
        self.tolerance = tolerance_ns
        self.poses = {}       # current keyframes: stamp -> 4x4 camera-to-world
        self.last_known = {}  # every keyframe ever seen, with its last valid pose
        self.anchors = {}     # stamp of a removed keyframe -> (surviving stamp, relative pose)
        self.resets = 0

    def _match(self, stamp, stamps):
        if len(stamps) == 0:
            return None
        i = int(np.argmin(np.abs(stamps - stamp)))
        return int(stamps[i]) if abs(int(stamps[i]) - int(stamp)) <= self.tolerance else None

    def key(self, stamp):
        """Key of the known keyframe captured at this time, or None."""
        return self._match(stamp, np.fromiter(self.last_known, dtype=np.int64, count=len(self.last_known)))

    def update(self, stamps, matrices):
        known = np.fromiter(self.last_known, dtype=np.int64, count=len(self.last_known))
        first = min(stamps) if len(stamps) else None
        new = {}
        for s, T in zip(stamps, matrices):
            # A bad keyframe is published as an exact identity. The first one is identity too.
            if s != first and np.array_equal(T, np.eye(4)):
                continue
            k = self._match(s, known)
            new[int(s) if k is None else k] = np.asarray(T, dtype=float)

        up = Update(added=sorted(k for k in new if k not in self.poses),
                    removed=sorted(k for k in self.poses if k not in new))
        old = self.poses
        if len(old) >= 3 and new and not set(old) & set(new):
            up.reset = True
            self.resets += 1
            log.error("the whole keyframe list was replaced: tracking was lost, this run is not valid")
        for k in set(old) & set(new):
            d = np.linalg.inv(old[k]) @ new[k]
            up.max_shift_m = max(up.max_shift_m, float(np.linalg.norm(new[k][:3, 3] - old[k][:3, 3])))
            up.max_turn_deg = max(up.max_turn_deg, rotation_angle_deg(d[:3, :3]))

        if new and not up.reset:
            # Both poses must come from the same list, or a correction would leak in.
            shared = sorted(set(old) & set(new))
            survivors = np.array(shared or sorted(new), dtype=np.int64)
            for k in up.removed:
                s = int(survivors[np.argmin(np.abs(survivors - k))])
                self.anchors[k] = (s, np.linalg.inv(old.get(s, new[s])) @ old[k])
        for k in up.added:
            self.anchors.pop(k, None)
        self.last_known.update(new)
        self.poses = new
        return up

    def pose(self, key):
        """Current camera-to-world pose of a keyframe, also after it was culled."""
        T = np.eye(4)
        for _ in range(len(self.anchors) + 1):
            if key in self.poses:
                return self.poses[key] @ T
            if key not in self.anchors:
                return None
            key, step = self.anchors[key]
            T = step @ T
        return None


class KeyframeSelector:
    """Picks keyframes from a pose stream by how far the camera moved."""

    def __init__(self, min_distance=0.05, min_angle_deg=5.0):
        self.min_distance, self.min_angle, self.last = min_distance, min_angle_deg, None

    def __call__(self, T):
        if self.last is not None:
            step = np.linalg.inv(self.last) @ T
            if (np.linalg.norm(step[:3, 3]) < self.min_distance
                    and rotation_angle_deg(step[:3, :3]) < self.min_angle):
                return False
        self.last = T
        return True


@dataclass
class Observation:
    """One detection in one keyframe."""
    keyframe: int                 # capture time, ns
    points: np.ndarray            # (N, 3) in the camera frame of that keyframe
    descriptor: np.ndarray = None  # unit vector or None
    label: str = ""
    score: float = 1.0
    area: int = 0                 # mask pixels
    truth_id: int = -1            # dataset object ID, used for scoring only
