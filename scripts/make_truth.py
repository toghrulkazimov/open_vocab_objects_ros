#!/usr/bin/env python3
"""The list of truly changed objects, checked against the true masks, depth and poses.

Names come from changes.txt. Some objects are listed there in parts (an office chair is a
base and a seat) that share one ID in the images. Uses the recordings made with true masks.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.config import Config, default_folder  # noqa: E402
from ov_objects.geometry import EMPTY, SURFACE, look_at, overlap, thin, transform, voxel_downsample  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402

KINDS = {"# Moved Objects": "moved", "# New Objects": "new", "# Removed Objects": "removed"}


def read_changes(path):
    kind, out = None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("#"):
            kind = KINDS[line]
        elif line:
            out.append((line, kind))
    return out


def pixels_per_keyframe(bag, stamps):
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag)), ConverterOptions("", ""))
    reader.set_filter(StorageFilter(topics=["/flat/gt/masks"]))
    wanted, out = set(stamps), defaultdict(list)
    while reader.has_next():
        _, data, _ = reader.read_next()
        m = deserialize_message(data, Image)
        if m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec in wanted:
            for i, n in zip(*np.unique(np.frombuffer(m.data, np.uint8), return_counts=True)):
                out[int(i)].append(int(n))
    return out


def true_points(rec):
    """World points of every true object, grouped by ID only. No matching is involved."""
    groups = defaultdict(list)
    for T, observations in zip(rec.poses, rec.observations):
        for o in observations:
            groups[o.truth_id].append(transform(rec.T_apartment_world @ T, o.points))
    return {i: voxel_downsample(np.concatenate(p), 0.025) for i, p in groups.items()}


def share_seen(points, rec):
    """Share of the points that any depth image of the visit saw or looked through."""
    points = thin(points, 600)
    seen = np.zeros(len(points), bool)
    K = tuple(v / rec.stride for v in rec.K)
    for T, z in zip(rec.poses, rec.depths):
        state = look_at(points, z, K, rec.T_apartment_world @ T)
        seen |= (state == SURFACE) | (state == EMPTY)
    return float(seen.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, help="folder with flat/ and runs/")
    p.add_argument("--min-pixels", type=int, default=400)
    p.add_argument("--min-keyframes", type=int, default=3)
    args = p.parse_args()
    raw = args.data / "flat/raw/flat_dataset"
    rows = list(csv.DictReader(open(raw / "groundtruth_labels.csv")))
    ids = {r["Name"].strip(): int(r["InstanceID"]) for r in rows}
    names = defaultdict(list)
    for n, i in ids.items():
        names[i].append(n.removeprefix("SM_").replace("_", " "))
    scored = set(json.loads((args.data / "flat/bags/object_ids.json").read_text()))
    recs = [Recording.load(args.data / f"runs/visit{v}_truth") for v in (1, 2)]
    pixels = [pixels_per_keyframe(args.data / f"flat/bags/run{v}", r.stamps) for v, r in zip((1, 2), recs)]
    points = [true_points(r) for r in recs]
    near, need = Config(default_folder()).changes.near, Config(default_folder()).changes.min_observed

    grouped, notes = {}, []
    for name, kind in read_changes(raw / "changes.txt"):
        if name not in ids:
            notes.append(f"{name} ({kind}) has no ID of its own in groundtruth_labels.csv")
        else:
            grouped.setdefault(ids[name], (kind, []))[1].append(name)
    objects = []
    for i, (kind, members) in grouped.items():
        views = [sum(n >= args.min_pixels for n in px.get(i, [])) for px in pixels]
        a, b = (pt.get(i) for pt in points)
        row = {"id": i, "name": " + ".join(names[i]), "kind": kind, "keyframes_visit1": views[0], "keyframes_visit2": views[1]}
        if kind == "moved":
            row["observable"] = min(views) >= args.min_keyframes
            if a is not None and b is not None:
                row["center_shift_m"] = round(float(np.linalg.norm((a.min(0) + a.max(0) - b.min(0) - b.max(0)) / 2)), 2)
                row["overlap"] = round(max(overlap(a, b, near)), 2)
        else:
            own, other = (0, 1) if kind == "removed" else (1, 0)
            seen = share_seen(points[own][i], recs[other]) if i in points[own] else 0.0
            row["place_seen_in_other_visit"] = round(seen, 2)
            row["observable"] = views[own] >= args.min_keyframes and seen >= need
            if views[other]:
                notes.append(f"{row['name']} is listed as {kind} but its ID is also visible in visit {other + 1}")
        objects.append(row)
    # Cross-check: every other object should be where it was. The box size must agree between
    # the visits, otherwise a different part of the object was seen and the shift means nothing.
    measured = {r["id"]: r["kind"] for r in objects}
    for i in sorted(set(points[0]) & set(points[1]) & scored):
        a, b = points[0][i], points[1][i]
        shift = float(np.linalg.norm((a.min(0) + a.max(0) - b.min(0) - b.max(0)) / 2))
        same_size = bool((np.abs(np.ptp(a, 0) - np.ptp(b, 0)) < 0.05).all())
        views = [sum(n >= args.min_pixels for n in px.get(i, [])) for px in pixels]
        if not same_size or min(views) < args.min_keyframes:
            continue
        name = " + ".join(names[i])
        if i not in grouped and shift > 0.1:
            notes.append(f"{name} is not listed as changed, but moved by {shift:.2f} m")
            measured[i] = "moved"
            objects.append({"id": i, "name": name, "kind": "moved, not listed", "keyframes_visit1": views[0],
                            "keyframes_visit2": views[1], "observable": True, "center_shift_m": round(shift, 2),
                            "overlap": round(max(overlap(a, b, near)), 2)})
        elif measured.get(i) == "moved" and shift < 0.03 and max(overlap(a, b, near)) > 0.95:
            notes.append(f"{name} is listed as moved, but shifted by only {100 * shift:.0f} cm")
            del measured[i]
    for i in sorted(scored - set(grouped)):
        v = [sum(n >= args.min_pixels for n in px.get(i, [])) >= args.min_keyframes for px in pixels]
        if v[0] != v[1]:
            notes.append(f"{' + '.join(names[i])} is not listed as changed, but is visible enough only in visit {1 if v[0] else 2}")
    out = {"rule": f"observable: at least {args.min_pixels} true-mask pixels in at least {args.min_keyframes} keyframes. For new "
                   f"and removed objects, also {need:.0%} of the place seen in the other visit",
           "objects": objects, "notes": notes, "measured": measured, "names": {str(i): " + ".join(n) for i, n in names.items() if i in scored}}
    (args.data / "flat/truth.json").write_text(json.dumps(out, indent=2))
    for r in objects:
        print("{kind:17s} {id:3d} {name:45s} keyframes {keyframes_visit1:3d} {keyframes_visit2:3d}  observable {observable}".format(**r),
              {k: v for k, v in r.items() if k in ("center_shift_m", "overlap", "place_seen_in_other_visit")})
    print("\n".join(notes))


if __name__ == "__main__":
    main()
