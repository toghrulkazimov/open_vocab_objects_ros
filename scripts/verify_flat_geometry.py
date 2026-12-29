#!/usr/bin/env python3
"""Check pose direction, camera axes and depth type of the ETH flat dataset.

For pairs of overlapping frames, points of frame A are moved into frame B under
several hypotheses and compared with the depth measured by B. Only the correct
combination gives errors of a few millimetres.
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

FX = FY = 320.0
CX, CY = 320.0, 240.0


def load(run, i):
    d = cv2.imread(str(run / f"{i:06d}_depth.tiff"), cv2.IMREAD_UNCHANGED).astype(float)
    return d, np.loadtxt(run / f"{i:06d}_pose.txt"), cv2.imread(str(run / f"{i:06d}_color.png"))


def backproject(d, ray_depth):
    v, u = np.mgrid[0:d.shape[0]:4, 0:d.shape[1]:4]
    v, u = v.ravel(), u.ravel()
    z = d[v, u]
    ok = np.isfinite(z) & (z > 0.3) & (z < 8)
    u, v, z = u[ok], v[ok], z[ok]
    rays = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(z)], 1)
    if ray_depth:
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays * z[:, None], (u, v)


# Optical axes (z forward) versus body axes (x forward, y left, z up).
AXES = {
    "z-forward": np.eye(3),
    "x-forward": np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]),
}


def reprojection_error(a, b, inverse, axes, ray):
    (da, Ta, _), (db, Tb, _) = a, b
    if inverse:
        Ta, Tb = np.linalg.inv(Ta), np.linalg.inv(Tb)
    A = np.eye(4)
    A[:3, :3] = AXES[axes]
    Tba = np.linalg.inv(Tb @ A) @ (Ta @ A)
    X, _ = backproject(da, ray)
    Y = X @ Tba[:3, :3].T + Tba[:3, 3]
    Y = Y[Y[:, 2] > 0.3]
    u = np.round(Y[:, 0] / Y[:, 2] * FX + CX).astype(int)
    v = np.round(Y[:, 1] / Y[:, 2] * FY + CY).astype(int)
    ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    if ok.sum() < 500:
        return None
    expected = np.linalg.norm(Y[ok], axis=1) if ray else Y[ok, 2]
    return np.abs(expected - db[v[ok], u[ok]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    report = {}
    for run in ("run1", "run2"):
        folder = args.dataset / run
        n = len(list(folder.glob("*_color.png")))
        poses = [np.loadtxt(folder / f"{i:06d}_pose.txt") for i in range(n)]
        pairs = []
        for i in range(0, n - 12, 9):
            for j in range(i + 1, i + 12):
                R = poses[i][:3, :3].T @ poses[j][:3, :3]
                ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
                dist = np.linalg.norm(poses[i][:3, 3] - poses[j][:3, 3])
                if 10 < ang < 40 and dist > 0.1:
                    pairs.append((i, j))
                    break
        cache = {k: load(folder, k) for k in {x for q in pairs for x in q}}
        report[run] = {"pairs": len(pairs)}
        for inv, axes, ray in itertools.product((False, True), AXES, (False, True)):
            errs = [reprojection_error(cache[i], cache[j], inv, axes, ray) for i, j in pairs]
            errs = [e for e in errs if e is not None]
            key = f"{'world-to-camera' if inv else 'camera-to-world'}, {axes}, {'ray' if ray else 'planar'} depth"
            if errs:
                e = np.concatenate(errs)
                report[run][key] = {"median_m": round(float(np.median(e)), 4),
                                    "within_2cm": round(float((e < 0.02).mean()), 3),
                                    "pairs_used": len(errs)}
            else:
                report[run][key] = {"pairs_used": 0}
    (args.out / "geometry_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(16, 8), facecolor="white")
    for ax, run in zip(axs, ("run1", "run2")):
        folder = args.dataset / run
        n = len(list(folder.glob("*_color.png")))
        for i in range(0, n, 6):
            d, T, img = load(folder, i)
            X, (u, v) = backproject(d, False)
            W = X @ T[:3, :3].T + T[:3, 3]
            keep = (W[:, 2] > -0.9) & (W[:, 2] < 0.9)
            ax.scatter(W[keep, 0], W[keep, 1], s=0.05, c=img[v[keep], u[keep], ::-1] / 255.0)
        P = np.stack([np.loadtxt(folder / f"{i:06d}_pose.txt")[:3, 3] for i in range(n)])
        ax.plot(P[:, 0], P[:, 1], "r-", lw=1)
        ax.set_title(f"{run}: every 6th frame back-projected with the true poses (top view, metres)")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(args.out / "geometry_check.png", dpi=90)


if __name__ == "__main__":
    main()
