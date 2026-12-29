#!/usr/bin/env python3
"""Choose the thresholds for recognising moved objects, from visit 1 only.

Every mapped object is described twice: from its leftmost and from its rightmost third of
viewpoints. That imitates seeing it again from elsewhere. Random moves, removals and
additions are then drawn, and each threshold is scored on them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.association import assign  # noqa: E402
from ov_objects.config import Config, default_folder  # noqa: E402
from ov_objects.object_map import MapObject  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402


def two_sides(obj, keyframes, views):
    """The same object as seen from the left and from the right."""
    center = (obj.box[0] + obj.box[1]) / 2
    cams = np.array([keyframes.pose(o.keyframe)[:3, 3] - center for o in obj.observations])
    # The world frame is a level camera frame (y down), so x and z span the floor.
    mean = np.arctan2(cams[:, 0].mean(), cams[:, 2].mean())
    angle = (np.arctan2(cams[:, 0], cams[:, 2]) - mean + np.pi) % (2 * np.pi) - np.pi
    order, third = np.argsort(angle), max(3, len(cams) // 3)
    sides = []
    for part in (order[:third], order[-third:]):
        s = MapObject(obj.id, obj.observations[part[0]], views)
        s.observations = [obj.observations[i] for i in part]
        s.touch()
        sides.append(s)
    return sides, np.degrees(angle[order[-third:]].mean() - angle[order[:third]].mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", type=Path, nargs="+")
    p.add_argument("--config", type=Path, default=default_folder())
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--trials", type=int, default=400)
    args = p.parse_args()
    cfg = Config(args.config, args.set)
    grid = {"label": ("moved_label", (0.2, 0.35, 0.5, 0.65, 0.8, 0.9)),
            "appearance": ("moved_similarity", (0.75, 0.8, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96))}
    for folder in args.recordings:
        rec = Recording.load(folder)
        m = rec.build(cfg.matcher("geometry"), cfg.map)
        pairs = [two_sides(o, m.keyframes, cfg.map.descriptor_views) for o in m.confirmed() if len(o.observations) >= 8]
        print(f"== {folder.name}: {len(pairs)} objects with 8 or more views, "
              f"median angle between the two sides {np.median([a for _, a in pairs]):.0f} deg")
        left, right = [s[0] for s, _ in pairs], [s[1] for s, _ in pairs]
        for mode, (name, values) in grid.items():
            like = np.array([[cfg.matcher(mode).likeness(a, b) for b in right] for a in left])
            print(f"  {mode}: same object {np.percentile(np.diag(like), [5, 25, 50]).round(2)} (5/25/50 %), "
                  f"best other object {np.percentile((like - 9 * np.eye(len(like))).max(1), [50, 75, 95]).round(2)} (50/75/95 %)")
            for v in values:
                rng, right_, wrong, spurious = np.random.default_rng(0), 0, 0, 0
                matcher = cfg.matcher(mode)
                setattr(matcher, name, v)
                for _ in range(args.trials):
                    pick = rng.permutation(len(left))[:17]
                    a, b = pick[:12], np.r_[pick[:8], pick[12:]]  # 8 moved, 4 removed, 5 new
                    d = rng.uniform(0.2, 4.0, (12, 13))
                    score = np.array([[like[i, j] - matcher.distance_weight * d[r, c] / matcher.distance_scale
                                       if like[i, j] >= v else 0 for c, j in enumerate(b)] for r, i in enumerate(a)])
                    for r, c in assign(score, 1e-9):
                        right_ += a[r] == b[c]
                        wrong += a[r] != b[c] and (r < 8 or c < 8)
                        spurious += r >= 8 and c >= 8
                t = args.trials
                print(f"    {name} {v:.2f}: correct {right_ / t:.2f} of 8, wrong pairs {(wrong + spurious) / t:.2f}, "
                      f"correct minus wrong {(right_ - wrong - spurious) / t:5.2f}")


if __name__ == "__main__":
    main()
