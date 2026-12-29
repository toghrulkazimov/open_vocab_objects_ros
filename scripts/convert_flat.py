#!/usr/bin/env python3
"""Convert the ETH flat dataset into one ROS 2 bag per visit.

Topics (equal stamps, one optical frame):
  /flat/rgb/image_raw      bgr8
  /flat/depth/image_raw    32FC1, metres along the optical axis
  /flat/rgb/camera_info
  /flat/gt/masks           mono8, true object ID per pixel (scoring and mask cutting only)
  /flat/gt/pose            true camera-to-world pose, z-forward optical axes
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.geometry import matrix_to_quaternion  # noqa: E402

FRAME = "camera"
# Frames start at this time, so stamps are far from zero and equal in both runs.
START_NS = 1_700_000_000 * 1_000_000_000
MAX_DEPTH = 50.0  # the simulator writes thousands of metres for the sky


def read_intrinsics(path):
    values = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            number = value.strip().split()[0] if value.strip() else ""
            try:
                values[key.strip()] = float(number)
            except ValueError:
                pass
    return {"w": int(values["Res_x"]), "h": int(values["Res_y"]), "fx": values["f_x"],
            "fy": values["f_y"], "cx": values["u"], "cy": values["v"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path, help="folder with run1, run2 and Intrinsics.txt")
    p.add_argument("out", type=Path)
    p.add_argument("--runs", nargs="+", default=["run1", "run2"])
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    intr_file = next(f for f in args.dataset.iterdir() if f.name.lower() == "intrinsics.txt")
    k = read_intrinsics(intr_file)
    store = get_typestore(Stores.ROS2_JAZZY)
    T = store.types
    Header, Time = T["std_msgs/msg/Header"], T["builtin_interfaces/msg/Time"]
    Image, Info = T["sensor_msgs/msg/Image"], T["sensor_msgs/msg/CameraInfo"]
    PoseStamped, Pose = T["geometry_msgs/msg/PoseStamped"], T["geometry_msgs/msg/Pose"]
    Point, Quat = T["geometry_msgs/msg/Point"], T["geometry_msgs/msg/Quaternion"]
    Roi = T["sensor_msgs/msg/RegionOfInterest"]
    args.out.mkdir(parents=True, exist_ok=True)
    # IDs whose masks may be cut out. Doors (class 14) are left to vS-Graphs. No names are kept.
    ids = [int(r["InstanceID"]) for r in csv.DictReader(open(args.dataset / "groundtruth_labels.csv"))
           if r["PanopticID"] == "1" and r["ClassID"] != "14"]
    (args.out / "object_ids.json").write_text(json.dumps(ids))

    for run in args.runs:
        src, dst = args.dataset / run, args.out / run
        if dst.exists():
            if not args.overwrite:
                raise SystemExit(f"{dst} exists, use --overwrite")
            shutil.rmtree(dst)
        rows = [(int(r["ImageID"]), int(r["TimeStamp"])) for r in csv.DictReader(open(src / "timestamps.csv"))]
        rows.sort(key=lambda r: r[1])
        if [i for i, _ in rows] != sorted(i for i, _ in rows):
            raise SystemExit("image IDs and timestamps disagree about the order")
        t0 = rows[0][1]
        with Writer(dst, version=9) as writer:
            def add(topic, msgtype):
                return writer.add_connection(topic, msgtype, typestore=store)
            c_rgb = add("/flat/rgb/image_raw", Image.__msgtype__)
            c_dep = add("/flat/depth/image_raw", Image.__msgtype__)
            c_inf = add("/flat/rgb/camera_info", Info.__msgtype__)
            c_msk = add("/flat/gt/masks", Image.__msgtype__)
            c_pos = add("/flat/gt/pose", PoseStamped.__msgtype__)
            for i, ts in rows:
                # Whole microseconds survive the trip through a double in vS-Graphs.
                t = START_NS + (ts - t0) // 1000 * 1000
                head = Header(stamp=Time(sec=t // 10**9, nanosec=t % 10**9), frame_id=FRAME)

                def image(a, enc):
                    a = np.ascontiguousarray(a)
                    return Image(header=head, height=a.shape[0], width=a.shape[1], encoding=enc,
                                 is_bigendian=0, step=a.strides[0], data=a.reshape(-1).view(np.uint8))

                bgr = cv2.imread(str(src / f"{i:06d}_color.png"), cv2.IMREAD_COLOR)
                dep = cv2.imread(str(src / f"{i:06d}_depth.tiff"), cv2.IMREAD_UNCHANGED).astype(np.float32)
                dep[~np.isfinite(dep) | (dep > MAX_DEPTH)] = 0.0
                seg = cv2.imread(str(src / f"{i:06d}_segmentation.png"), cv2.IMREAD_UNCHANGED)
                seg = (seg if seg.ndim == 2 else seg[..., 0]).astype(np.uint8)
                if any(a.shape[:2] != (k["h"], k["w"]) for a in (bgr, dep, seg)):
                    raise SystemExit(f"unexpected image size in frame {i}")
                P = np.loadtxt(src / f"{i:06d}_pose.txt")
                q = matrix_to_quaternion(P[:3, :3])
                info = Info(
                    header=head, height=k["h"], width=k["w"], distortion_model="plumb_bob",
                    d=np.zeros(5), k=np.array([k["fx"], 0, k["cx"], 0, k["fy"], k["cy"], 0, 0, 1.0]),
                    r=np.eye(3).reshape(-1),
                    p=np.array([k["fx"], 0, k["cx"], 0, 0, k["fy"], k["cy"], 0, 0, 0, 1.0, 0]),
                    binning_x=0, binning_y=0,
                    roi=Roi(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))
                pose = PoseStamped(header=Header(stamp=head.stamp, frame_id="apartment"), pose=Pose(
                    position=Point(*map(float, P[:3, 3])), orientation=Quat(*map(float, q))))
                for conn, msg in ((c_pos, pose), (c_msk, image(seg, "mono8")), (c_inf, info),
                                  (c_dep, image(dep, "32FC1")), (c_rgb, image(bgr, "bgr8"))):
                    writer.write(conn, t, store.serialize_cdr(msg, conn.msgtype))
        dur = (rows[-1][1] - t0) / 1e9
        meta = {"frames": len(rows), "duration_s": round(dur, 2),
                "mean_rate_hz": round((len(rows) - 1) / dur, 3), "intrinsics": k}
        (args.out / f"{run}.json").write_text(json.dumps(meta, indent=2))
        print(run, json.dumps(meta))


if __name__ == "__main__":
    main()
