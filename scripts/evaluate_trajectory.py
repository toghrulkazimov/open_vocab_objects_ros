#!/usr/bin/env python3
"""Trajectory error of recorded vS-Graphs keyframes against the true poses (evo).

Two numbers are reported: the usual one, aligned over the full trajectory, and the
error when only the first keyframe is aligned, which is what the comparison uses.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from evo.core import metrics, sync
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface


def flat_truth(bag):
    """True poses stored in a converted flat bag."""
    from rosbags.highlevel import AnyReader
    t, xyz, wxyz = [], [], []
    with AnyReader([Path(bag)]) as reader:
        conns = [c for c in reader.connections if c.topic == "/flat/gt/pose"]
        for c, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, c.msgtype)
            p, q = m.pose.position, m.pose.orientation
            t.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            xyz.append([p.x, p.y, p.z])
            wxyz.append([q.w, q.x, q.y, q.z])
    return PoseTrajectory3D(np.array(xyz), np.array(wxyz), np.array(t))


def errors(ref, est):
    out = {}
    for name, rel in (("translation_m", metrics.PoseRelation.translation_part),
                      ("rotation_deg", metrics.PoseRelation.rotation_angle_deg)):
        ape = metrics.APE(rel)
        ape.process_data((ref, est))
        s = ape.get_all_statistics()
        out[name] = {k: round(float(s[k]), 4) for k in ("rmse", "median", "max")}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="folder written by run_visit.sh")
    p.add_argument("--truth-tum", type=Path, help="true trajectory in TUM format")
    p.add_argument("--truth-bag", type=Path, help="converted flat bag with /flat/gt/pose")
    p.add_argument("--max-diff", type=float, default=0.02)
    args = p.parse_args()
    ref = (file_interface.read_tum_trajectory_file(str(args.truth_tum)) if args.truth_tum
           else flat_truth(args.truth_bag))
    span = ref.timestamps[-1] - ref.timestamps[0]
    result = {}
    for name in ("keyframes_final", "camera_poses"):
        f = args.run / f"{name}.txt"
        if not f.exists() or f.stat().st_size == 0:
            result[name] = None
            continue
        est = file_interface.read_tum_trajectory_file(str(f))
        r, e = sync.associate_trajectories(ref, est, args.max_diff)
        full, first = copy.deepcopy(e), copy.deepcopy(e)
        full.align(r, correct_scale=False)
        first.align_origin(r)
        result[name] = {
            "poses": int(e.num_poses), "span_s": round(float(e.timestamps[-1] - e.timestamps[0]), 1),
            "truth_span_s": round(float(span), 1), "path_length_m": round(float(r.path_length), 2),
            "aligned_full_trajectory": errors(r, full), "aligned_first_pose": errors(r, first)}
    (args.run / "trajectory_error.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
