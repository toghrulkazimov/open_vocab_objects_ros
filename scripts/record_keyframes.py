#!/usr/bin/env python3
"""Record vS-Graphs keyframe poses, because its save services are not reachable.

Writes to the output folder:
  keyframes_final.txt   last keyframe list, TUM format (time tx ty tz qx qy qz qw)
  keyframe_history.npz  every distinct list, so a run can be replayed exactly
  camera_poses.txt      live camera pose per processed frame, TUM format
  recorder.json         counts and warnings
The file READY appears once every listed topic has enough subscribers.
"""
import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node


def stamp(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def row(p):
    q, t = p.orientation, p.position
    return [t.x, t.y, t.z, q.x, q.y, q.z, q.w]


class Recorder(Node):
    def __init__(self, args):
        super().__init__("keyframe_recorder")
        self.lists, self.stamps, self.cam = [], [], []
        self.received, self.resets = 0, 0
        self.last_message = None
        self.create_subscription(PathMsg, args.topic, self.on_list, 100)
        self.create_subscription(PoseStamped, args.camera_topic, self.on_cam, 100)

    def on_cam(self, m):
        self.cam.append([stamp(m.header)] + row(m.pose))

    def on_list(self, m):
        self.received += 1
        self.last_message = time.time()
        k = np.array([stamp(p.header) for p in m.poses], dtype=np.int64)
        x = np.array([row(p.pose) for p in m.poses], dtype=np.float64).reshape(-1, 7)
        if self.lists:
            pk, px = self.lists[-1]
            if len(pk) == len(k) and (pk == k).all() and np.array_equal(px, x):
                return
            if len(pk) > 3 and not np.isin(pk, k).any():
                self.resets += 1
                self.get_logger().error("keyframe list was reset: tracking was lost")
        self.lists.append((k, x))
        self.stamps.append(stamp(m.header))

    def save(self, out):
        if self.lists:
            k, x = self.lists[-1]
            with open(out / "keyframes_final.txt", "w") as f:
                for s, r in zip(k, x):
                    f.write(f"{s / 1e9:.9f} " + " ".join(f"{v:.9f}" for v in r) + "\n")
            np.savez_compressed(
                out / "keyframe_history.npz",
                list_stamp=np.array(self.stamps, dtype=np.int64),
                list_size=np.array([len(a) for a, _ in self.lists]),
                keyframe_stamp=np.concatenate([a for a, _ in self.lists]),
                pose=np.concatenate([b for _, b in self.lists]))
        with open(out / "camera_poses.txt", "w") as f:
            for r in self.cam:
                f.write(f"{r[0] / 1e9:.9f} " + " ".join(f"{v:.9f}" for v in r[1:]) + "\n")
        info = {"lists_received": self.received, "distinct_lists": len(self.lists),
                "final_keyframes": int(len(self.lists[-1][0])) if self.lists else 0,
                "camera_poses": len(self.cam), "list_resets": self.resets}
        (out / "recorder.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--topic", default="/vs_graphs/keyframe_list")
    p.add_argument("--camera-topic", default="/vs_graphs/camera_pose")
    p.add_argument("--wait-for", nargs="*", default=[], metavar="TOPIC=COUNT",
                   help="report READY once each topic has this many subscribers")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "READY").unlink(missing_ok=True)

    rclpy.init()
    node = Recorder(args)
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    wanted = [(t, int(c)) for t, c in (w.rsplit("=", 1) for w in args.wait_for)]
    ready = False
    while rclpy.ok() and not stop:
        rclpy.spin_once(node, timeout_sec=0.1)
        if not ready and all(node.count_subscribers(t) >= c for t, c in wanted):
            ready = True
            (args.out / "READY").write_text("ok\n")
            print("READY", flush=True)
    node.save(args.out)


if __name__ == "__main__":
    main()
