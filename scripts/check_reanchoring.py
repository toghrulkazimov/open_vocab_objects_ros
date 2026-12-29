#!/usr/bin/env python3
"""Do the mapped objects follow vS-Graphs when it corrects its keyframes?

Uses a live run with a true camera path. Every object is placed three times: with the pose each
keyframe had when it first appeared, with the latest keyframe list, and with the true poses.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.config import Config, default_folder  # noqa: E402
from ov_objects.geometry import pose_matrix, transform  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402


def align(source, target):
    """Rigid transform that brings the source points onto the target points."""
    a, b = source.mean(0), target.mean(0)
    U, _, Vt = np.linalg.svd((source - a).T @ (target - b))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, b - R @ a
    return T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="folder of a live run with vS-Graphs")
    p.add_argument("--truth-tum", type=Path, required=True)
    args = p.parse_args()
    rec, h = Recording.load(args.run), np.load(args.run / "keyframe_history.npz")
    truth = np.loadtxt(args.truth_tum)
    first = {}
    for s, q in zip(h["keyframe_stamp"], h["pose"]):
        first.setdefault(int(s), pose_matrix(q[:3], q[3:]))
    last_list = {int(s) for s in h["keyframe_stamp"][-int(h["list_size"][-1]):]}

    use, early, final, true = [], [], [], []
    for i, s in enumerate(rec.stamps):
        j, k = np.abs(truth[:, 0] - s * 1e-9).argmin(), min(first, key=lambda x: abs(x - s))
        if abs(truth[j, 0] - s * 1e-9) < 0.02 and abs(k - s) <= 1_000_000:
            use.append(i)
            early.append(first[k])
            final.append(rec.poses[i])
            true.append(pose_matrix(truth[j, 1:4], truth[j, 4:8]))
    centers = lambda poses: np.array([T[:3, 3] for T in poses])  # noqa: E731
    G = align(centers(final), centers(true))
    slot = {rec.stamps[i]: n for n, i in enumerate(use)}

    cfg = Config(default_folder())
    objects = rec.build(cfg.matcher("appearance"), cfg.map).confirmed()
    moved, e_early, e_final = [], [], []
    for o in objects:
        obs = [(x, slot[x.keyframe]) for x in o.observations if x.keyframe in slot]
        if not obs:
            continue
        at = [np.concatenate([transform(P[n], x.points) for x, n in obs]) for P in (early, final, true)]
        moved.append(np.linalg.norm((at[0] - at[1]).mean(0)))
        e_early.append(np.linalg.norm(transform(G, at[0]) - at[2], axis=1).mean())
        e_final.append(np.linalg.norm(transform(G, at[1]) - at[2], axis=1).mean())
    cm = lambda v, q: round(100 * float(np.percentile(v, q)), 1)  # noqa: E731
    result = {
        "keyframes_mapped": len(rec.stamps), "keyframes_with_truth": len(use),
        "keyframes_culled_by_vsgraphs": sum(all(abs(s - k) > 1_000_000 for k in last_list) for s in rec.stamps),
        "objects": len(moved),
        "object_shift_by_corrections_cm": {"median": cm(moved, 50), "max": cm(moved, 100)},
        "object_error_with_first_poses_cm": {"median": cm(e_early, 50), "max": cm(e_early, 100)},
        "object_error_after_reanchoring_cm": {"median": cm(e_final, 50), "max": cm(e_final, 100)}}
    (args.run / "reanchoring.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
