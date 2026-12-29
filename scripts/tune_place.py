#!/usr/bin/env python3
"""How far must an object move before its place no longer looks the same? Visit 1 only.

One half of the keyframes maps the object, the other half maps it again, shifted by a known
distance. The share of objects still called "same place" is printed for each threshold.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.changes import Place, same_place_score  # noqa: E402
from ov_objects.config import Config, default_folder  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", type=Path)
    p.add_argument("--config", type=Path, default=default_folder())
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    cfg = Config(args.config, args.set)
    rec = Recording.load(args.recording)
    block = np.arange(len(rec.stamps)) // 4 % 2
    a, b = (rec.visit(cfg.matcher("geometry"), cfg.map, set(np.nonzero(block == h)[0])) for h in (0, 1))
    rng = np.random.default_rng(0)
    pairs = []
    for x in a.objects:
        y = max((y for y in b.objects if y.truth_id == x.truth_id), key=lambda y: len(y.points), default=None)
        if y is not None and x.truth_id >= 0:
            pairs.append((Place(x.points, b, cfg.changes), y))
    thresholds = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    print(f"{len(pairs)} objects. Share still called 'same place' at threshold " + " ".join(f"{t:.1f} " for t in thresholds))
    for d in (0, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3):
        s = []
        for px, y in pairs:
            for angle in rng.uniform(0, 2 * np.pi, 1 if d == 0 else 3):
                # The apartment frame has z up, so the shift is horizontal.
                moved = y.points + d * np.array([np.cos(angle), np.sin(angle), 0])
                s.append(same_place_score(px, Place(moved, a, cfg.changes), cfg.changes.near))
        s = np.array(s)
        print(f"  shifted {100 * d:3.0f} cm: " + "  ".join(f"{np.mean(s >= t):.2f}" for t in thresholds) + f"   median {np.median(s):.2f}")


if __name__ == "__main__":
    main()
