"""Everything a visit's object map is built from, so any matcher can be run on it again."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .object_map import ObjectMap
from .observations import Observation


@dataclass
class Recording:
    K: tuple                       # intrinsics of the full image
    stamps: list                   # keyframes, ns
    poses: list                    # final keyframe poses in the world frame of the run
    depths: list                   # depth images thinned by `stride`, metres
    observations: list             # one list per keyframe
    stride: int = 2
    T_apartment_world: np.ndarray = field(default_factory=lambda: np.eye(4))
    info: dict = field(default_factory=dict)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        obs = [o for frame in self.observations for o in frame]
        np.savez_compressed(
            folder / "recording.npz",
            K=np.array(self.K), stride=self.stride, T_apartment_world=self.T_apartment_world,
            stamps=np.array(self.stamps, dtype=np.int64), poses=np.array(self.poses).reshape(-1, 4, 4),
            depth_mm=np.array([np.clip(np.nan_to_num(d) * 1000, 0, 65535) for d in self.depths]).astype(np.uint16),
            frame_counts=np.array([len(f) for f in self.observations], dtype=int),
            point_counts=np.array([len(o.points) for o in obs], dtype=int),
            points=np.concatenate([o.points for o in obs] or [np.zeros((0, 3))]).astype(np.float32),
            descriptors=np.array([o.descriptor for o in obs], dtype=np.float32),
            labels=np.array([o.label for o in obs], dtype=str), scores=np.array([o.score for o in obs]),
            areas=np.array([o.area for o in obs], dtype=int), truth=np.array([o.truth_id for o in obs], dtype=int))
        (folder / "recording.json").write_text(json.dumps(self.info, indent=2))

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        z = np.load(folder / "recording.npz")
        a = {k: z[k] for k in z.files}
        points = np.split(a["points"].astype(np.float64), np.cumsum(a["point_counts"])[:-1])
        frames, i = [], 0
        for s, n in zip(a["stamps"], a["frame_counts"]):
            frame = []
            for j in range(i, i + n):
                d = a["descriptors"][j].astype(np.float64)
                frame.append(Observation(int(s), points[j], d / np.linalg.norm(d), str(a["labels"][j]),
                                         float(a["scores"][j]), int(a["areas"][j]), int(a["truth"][j])))
            frames.append(frame)
            i += n
        return cls(tuple(a["K"]), [int(s) for s in a["stamps"]], list(a["poses"]),
                   list(a["depth_mm"].astype(np.float32) / 1000), frames, int(a["stride"]),
                   a["T_apartment_world"], json.loads((folder / "recording.json").read_text()))

    def build(self, matcher, config, keep=None):
        """Run the object mapping again with this matcher. `keep` selects keyframe indices."""
        m = ObjectMap(matcher, self.K, config)
        m.update_keyframes(self.stamps, self.poses)
        for i, (s, d, obs) in enumerate(zip(self.stamps, self.depths, self.observations)):
            if keep is None or i in keep:
                m.add_keyframe(s, obs, d, thinned=True)
        m.merge()
        return m

    def visit(self, matcher, config, keep=None):
        v = self.build(matcher, config, keep).export(self.T_apartment_world)
        v.info = dict(self.info)
        return v
