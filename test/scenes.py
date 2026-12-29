"""Build object maps of synthetic rooms with the same code the real pipeline uses."""
import numpy as np
from ov_objects.object_map import MapConfig, ObjectMap
from ov_objects.observations import Observation
from ov_objects.perception import lift_mask
from synthetic import K, render

S = 1_000_000_000


def observe(boxes, T, stamp, rng, noise=0.15):
    depth, ids = render(boxes, T)
    out = []
    for b in boxes:
        pts = lift_mask(depth, ids == b.id, K)
        if pts is None:
            continue
        d = b.descriptor + noise * rng.normal(size=len(b.descriptor)) / np.sqrt(len(b.descriptor))
        out.append(Observation(stamp, pts, d / np.linalg.norm(d), b.label, 1.0, int((ids == b.id).sum()), b.id))
    return depth, out


def build(boxes, cameras, matcher, seed=0, config=None):
    """Object map of one visit; the world frame is the first camera, as in vS-Graphs."""
    rng = np.random.default_rng(seed)
    m = ObjectMap(matcher, K, config or MapConfig())
    W = np.linalg.inv(cameras[0])
    stamps, poses = [], []
    for i, T in enumerate(cameras):
        stamps.append(i * S)
        poses.append(W @ T if i else np.eye(4))
        m.update_keyframes(stamps, poses)
        depth, obs = observe(boxes, T, i * S, rng)
        m.add_keyframe(i * S, obs, depth)
    m.merge()
    return m


def visit(boxes, cameras, matcher, seed=0, config=None):
    """The same, exported in the shared apartment frame."""
    return build(boxes, cameras, matcher, seed, config).export(T_apartment_world=cameras[0])
