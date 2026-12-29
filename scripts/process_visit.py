#!/usr/bin/env python3
"""Run the perception of one visit straight from a bag, without ROS, and save a recording.

Uses the same code as the live node. Keyframes come from a vS-Graphs run (--keyframes) or,
if tracking is impossible, from the TRUE poses in the bag (--true-poses).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.config import Config, default_folder  # noqa: E402
from ov_objects.geometry import pose_matrix  # noqa: E402
from ov_objects.observations import KeyframeSelector  # noqa: E402
from ov_objects.perception import draw_detections  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402

PRESETS = {
    "flat": dict(rgb="/flat/rgb/image_raw", depth="/flat/depth/image_raw", info="/flat/rgb/camera_info",
                 ids="/flat/gt/masks", pose="/flat/gt/pose"),
    "tum": dict(rgb="/camera/rgb/image_color", depth="/camera/depth/image", info="/camera/rgb/camera_info",
                ids=None, pose=None)}


def stamp(m):
    return m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec


def to_array(m):
    kind = {"32FC1": np.float32, "16UC1": np.uint16}.get(m.encoding, np.uint8)
    a = np.frombuffer(m.data, dtype=kind).reshape(m.height, m.step // np.dtype(kind).itemsize, -1)
    a = a[:, :m.width * (3 if m.encoding in ("rgb8", "bgr8") else 1)]
    a = a.reshape(m.height, m.width, -1).squeeze()
    if m.encoding == "rgb8":
        return a[..., ::-1].copy()
    return a.astype(np.float32) / 1000 if m.encoding == "16UC1" else a


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bag", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--preset", choices=PRESETS, default="flat")
    p.add_argument("--source", choices=("yoloe", "truth"), required=True)
    p.add_argument("--keyframes", type=Path, help="keyframes_final.txt of a recorded vS-Graphs run")
    p.add_argument("--true-poses", action="store_true")
    p.add_argument("--object-ids", type=Path, help="object_ids.json written by convert_flat.py")
    p.add_argument("--config", type=Path, default=default_folder())
    p.add_argument("--images", type=int, default=0, help="save every n-th detection image")
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE", help="override settings")
    args = p.parse_args()
    if bool(args.keyframes) == args.true_poses:
        p.error("give either --keyframes or --true-poses")
    config, topic = Config(args.config, args.set), PRESETS[args.preset]
    allowed = set(json.loads(args.object_ids.read_text())) if args.object_ids else None

    with AnyReader([args.bag]) as bag:
        def read(name):
            conns = [c for c in bag.connections if c.topic == name]
            for c, _, raw in bag.messages(connections=conns):
                m = bag.deserialize(raw, c.msgtype)
                yield stamp(m), m

        _, info = next(read(topic["info"]))
        K = (info.k[0], info.k[4], info.k[2], info.k[5])
        T_apartment_world = np.eye(4)
        if args.true_poses:
            select, wanted, first = KeyframeSelector(), {}, None
            for s, m in read(topic["pose"]):
                q, t = m.pose.orientation, m.pose.position
                T = pose_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
                if first is None:
                    first = T
                T = np.linalg.inv(first) @ T
                if select(T):
                    wanted[s] = T
            T_apartment_world = first
        else:
            rows = np.loadtxt(args.keyframes, ndmin=2)
            text = [line.split()[0] for line in open(args.keyframes)]
            wanted = {int(t.replace(".", "")): pose_matrix(r[1:4], r[4:8]) for t, r in zip(text, rows)}
        keys = np.array(sorted(wanted), dtype=np.int64)

        def collect(name, tolerance):
            """Nearest message to each keyframe stamp."""
            best = {}
            for s, m in read(name):
                i = int(np.argmin(np.abs(keys - s)))
                gap = abs(int(keys[i]) - s)
                if gap <= tolerance and (keys[i] not in best or gap < best[keys[i]][0]):
                    best[keys[i]] = (gap, to_array(m))
            return {k: v[1] for k, v in best.items()}

        rgb, depth = collect(topic["rgb"], 1_000_000), collect(topic["depth"], 20_000_000)
        ids = collect(topic["ids"], 1_000_000) if topic["ids"] else {}

    missing = [int(k) for k in keys if k not in rgb or k not in depth]
    perceive = config.perception(K, args.source, allowed)
    stride = config.map.depth_stride
    rec = Recording(K, [], [], [], [], stride, T_apartment_world)
    t0 = time.time()
    if args.images:
        (args.out / "images").mkdir(parents=True, exist_ok=True)
    for n, k in enumerate(k for k in keys if int(k) not in missing):
        obs, found = perceive(int(k), rgb[k], depth[k], ids.get(k))
        rec.stamps.append(int(k))
        rec.poses.append(wanted[int(k)])
        rec.depths.append(depth[k][::stride, ::stride].copy())
        rec.observations.append(obs)
        if args.images and n % args.images == 0:
            cv2.imwrite(str(args.out / "images" / f"{n:04d}.jpg"), draw_detections(rgb[k], found))
    dt = time.time() - t0
    rec.info = {"bag": args.bag.name, "source": args.source, "poses": "true" if args.true_poses else "vS-Graphs",
                "keyframes": len(rec.stamps), "keyframes_without_images": len(missing),
                "observations": sum(map(len, rec.observations)), "seconds_per_keyframe": round(dt / len(rec.stamps), 3),
                "detector": config.raw["models"]["detector"] if args.source == "yoloe" else None,
                "overrides": args.set}
    rec.save(args.out)
    print(json.dumps(rec.info))


if __name__ == "__main__":
    main()
