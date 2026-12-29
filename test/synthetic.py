"""A tiny renderer for boxes in a room, so tests need no dataset and no GPU."""
from dataclasses import dataclass

import numpy as np

K = (160.0, 160.0, 160.0, 120.0)
SHAPE = (240, 320)
ROOM = (np.array([-4.0, -4.0, 0.0]), np.array([4.0, 4.0, 3.0]))  # z up


def unit(seed, like=None, noise=0.0, dim=32):
    """Made-up descriptor; `like` and `noise` give a similar one."""
    v = np.random.default_rng(seed).normal(size=dim)
    v /= np.linalg.norm(v)
    if like is not None:
        v = like + noise * v
        v /= np.linalg.norm(v)
    return v


@dataclass
class Box:
    id: int
    center: tuple
    size: tuple
    label: str
    descriptor: np.ndarray


def look(position, target):
    """Camera-to-world pose with x right, y down, z towards the target."""
    p, t = np.asarray(position, float), np.asarray(target, float)
    z = (t - p) / np.linalg.norm(t - p)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = p
    return T


_rendered = {}


def render(boxes, T):
    """Depth along the optical axis and object IDs (0 is the room). Results are reused."""
    key = (tuple((b.id, tuple(b.center), tuple(b.size)) for b in boxes), T.tobytes())
    if key not in _rendered:
        _rendered[key] = _render(boxes, T)
    depth, ids = _rendered[key]
    return depth.copy(), ids.copy()


def _render(boxes, T):
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    rays = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones(SHAPE)], -1) @ T[:3, :3].T
    rays = np.where(np.abs(rays) < 1e-9, 1e-9, rays)
    o = T[:3, 3]
    depth = np.maximum((ROOM[0] - o) / rays, (ROOM[1] - o) / rays).min(-1)
    ids = np.zeros(SHAPE, dtype=int)
    for b in boxes:
        c, h = np.asarray(b.center), np.asarray(b.size) / 2
        a1, a2 = (c - h - o) / rays, (c + h - o) / rays
        near, far = np.minimum(a1, a2).max(-1), np.maximum(a1, a2).min(-1)
        hit = (near < far) & (near > 0.05) & (near < depth)
        depth[hit], ids[hit] = near[hit], b.id
    return depth.astype(np.float32), ids


def orbit(target, radius=2.0, height=1.5, n=8, start=0.0, span=2 * np.pi):
    t = np.asarray(target, float)
    return [look(t + [radius * np.cos(a), radius * np.sin(a), height - t[2]], t)
            for a in start + np.arange(n) * span / n]
