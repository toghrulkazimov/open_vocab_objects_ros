#!/usr/bin/env python3
"""How trackable is the flat dataset? Count geometrically correct ORB matches between
consecutive frames, checked with the true poses and depth, against the rotation between them."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

F, CX, CY = 320.0, 320.0, 240.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--features", type=int, default=2500)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    report = {"features": args.features}
    for run in ("run1", "run2"):
        folder = args.dataset / run
        n = len(list(folder.glob("*_color.png")))

        def features(i):
            orb = cv2.ORB_create(args.features, 1.2, 8, fastThreshold=7)
            g = cv2.imread(str(folder / f"{i:06d}_color.png"), cv2.IMREAD_GRAYSCALE)
            k, d = orb.detectAndCompute(g, None)
            depth = cv2.imread(str(folder / f"{i:06d}_depth.tiff"), cv2.IMREAD_UNCHANGED)
            return np.array([q.pt for q in k]).reshape(-1, 2), d, depth, np.loadtxt(folder / f"{i:06d}_pose.txt")

        with ThreadPoolExecutor(8) as ex:
            fr = list(ex.map(features, range(n)))

        def pair(i):
            (ka, da, za, Ta), (kb, db, _, Tb) = fr[i], fr[i + 1]
            R = Ta[:3, :3].T @ Tb[:3, :3]
            ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            if da is None or db is None:
                return ang, 0
            good = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
                    if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            if not good:
                return ang, 0
            a, b = ka[[g.queryIdx for g in good]], kb[[g.trainIdx for g in good]]
            z = za[a[:, 1].round().astype(int).clip(0, 479), a[:, 0].round().astype(int).clip(0, 639)]
            X = np.stack([(a[:, 0] - CX) / F * z, (a[:, 1] - CY) / F * z, z, np.ones_like(z)], 1)
            Y = X @ (np.linalg.inv(Tb) @ Ta).T
            with np.errstate(all="ignore"):
                uv = np.stack([Y[:, 0] / Y[:, 2] * F + CX, Y[:, 1] / Y[:, 2] * F + CY], 1)
                ok = (Y[:, 2] > 0) & (np.linalg.norm(uv - b, axis=1) < 5)
            return ang, int(ok.sum())

        with ThreadPoolExecutor(8) as ex:
            res = np.array(list(ex.map(pair, range(n - 1))))
        rows = []
        for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 60)):
            m = res[(res[:, 0] >= lo) & (res[:, 0] < hi), 1]
            if len(m):
                rows.append({"rotation_deg": f"{lo}-{hi}", "pairs": len(m), "median_correct_matches": float(np.median(m)),
                             "min": int(m.min()), "pairs_below_30": int((m < 30).sum())})
        report[run] = rows
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
