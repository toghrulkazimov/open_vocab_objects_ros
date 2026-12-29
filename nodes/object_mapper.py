#!/usr/bin/env python3
"""Live object map on top of the vS-Graphs keyframe list.

The callbacks only store messages. One worker thread detects, lifts, describes and maps, so
the subscriptions never wait for the GPU. Nothing is sent back to vS-Graphs.
"""
import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped, Vector3
from nav_msgs.msg import Path as PathMsg
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from open_vocab_objects_ros.msg import MappedObject, MappedObjectArray
from open_vocab_objects_ros.srv import QueryObjects, SaveObjectMap
from ov_objects.changes import GONE, MOVED, NEW, NOT_REOBSERVED, UNCHANGED, compare_visits
from ov_objects.config import Config, default_folder
from ov_objects.geometry import backproject, pose_matrix, thin, transform
from ov_objects.object_map import ObjectMap
from ov_objects.perception import draw_detections
from ov_objects.recording import Recording
from ov_objects.search import rank

# One colour scheme for RViz, figures and the video. The word is always written as well.
STATUS_COLOR = {UNCHANGED: (0.60, 0.66, 0.74), MOVED: (1.00, 0.69, 0.13), NEW: (0.27, 0.80, 0.46),
                GONE: (0.94, 0.33, 0.31), NOT_REOBSERVED: (0.45, 0.48, 0.55)}
OBJECT_COLOR, FOUND_COLOR = (0.36, 0.68, 0.96), (0.98, 0.35, 0.85)
EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def matrix(pose):
    p, q = pose.position, pose.orientation
    return pose_matrix([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])


class ObjectMapper(Node):
    def __init__(self):
        super().__init__("object_mapper")
        get = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.source = get("source", "yoloe")            # yoloe, or truth for dataset masks
        self.mode = get("matcher", "appearance")        # geometry, label or appearance
        self.config = Config(get("config_folder", "") or default_folder())
        self.world = get("world_frame", "world")
        self.buffer_ns = int(get("buffer_seconds", 10.0) * 1e9)
        self.depth_gap_ns = int(get("max_depth_gap_ms", 20.0) * 1e6)
        self.output = get("output_folder", "")
        self.compare_every = get("compare_every", 25)   # keyframes between change updates
        ids_file = get("object_ids_file", "")
        self.allowed = set(json.loads(Path(ids_file).read_text())) if ids_file else None
        previous, stored = get("previous_map", ""), get("load_map", "")

        self.lock = threading.Lock()                    # guards the map
        self.inbox = threading.Lock()                   # guards the buffers
        self.rgb, self.depth, self.ids = {}, {}, {}
        self.newest = 0
        self.lists, self.known, self.pending = deque(), set(), []
        self.K = self.map = self.perceive = self.describer = None
        self.reference, self.T_apartment_world = {}, np.eye(4)
        self.done, self.dropped, self.colors = [], [], {}
        self.seconds = {"perception": 0.0, "mapping": 0.0, "publishing": 0.0}
        self.longest_queue = 0
        self.shown, self.last_publish, self.stale = {}, 0.0, False
        self.bridge = CvBridge()
        self.matcher = self.config.matcher(self.mode)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_objects = self.create_publisher(MappedObjectArray, "/ov_objects/objects", latched)
        self.pub_markers = self.create_publisher(MarkerArray, "/ov_objects/markers", latched)
        self.pub_changes = self.create_publisher(MarkerArray, "/ov_objects/changes", latched)
        self.pub_found = self.create_publisher(MarkerArray, "/ov_objects/query_result", latched)
        self.pub_scene = self.create_publisher(PointCloud2, "/ov_objects/scene", latched)
        self.pub_image = self.create_publisher(Image, "/ov_objects/detections_image", 2)
        services = MutuallyExclusiveCallbackGroup()
        self.create_service(QueryObjects, "/ov_objects/query", self.on_query, callback_group=services)
        self.create_service(SaveObjectMap, "/ov_objects/save_map", self.on_save, callback_group=services)

        self.previous = None
        if previous:
            self.previous = Recording.load(previous).visit(self.matcher, self.config.map)
            self.get_logger().info(f"previous visit: {len(self.previous.objects)} objects from {previous}")
        self.running = True
        if stored:
            rec = Recording.load(stored)
            self.K, self.T_apartment_world = rec.K, rec.T_apartment_world
            self.map = rec.build(self.matcher, self.config.map)
            self.load_describer()
            self.publish_map(self.get_clock().now().to_msg())
            self.get_logger().info(f"loaded {len(self.map.confirmed())} objects from {stored}, search only")
            self.worker = None
            return
        self.create_subscription(Image, get("rgb_topic", "/camera/rgb/image_color"), self.on_rgb, 100)
        self.create_subscription(Image, get("depth_topic", "/camera/depth/image"), self.on_depth, 100)
        self.create_subscription(CameraInfo, get("camera_info_topic", "/camera/rgb/camera_info"), self.on_info, 10)
        self.create_subscription(PathMsg, get("keyframe_topic", "/vs_graphs/keyframe_list"), self.on_keyframes, 100)
        ids_topic, pose_topic = get("object_ids_topic", ""), get("reference_pose_topic", "")
        if ids_topic:
            self.create_subscription(Image, ids_topic, self.on_ids, 100)
        self.needs_ids = bool(ids_topic)
        if pose_topic:
            self.create_subscription(PoseStamped, pose_topic, self.on_reference, 100)
        self.needs_reference = bool(pose_topic)
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    # Input: store and return ------------------------------------------------
    def keep(self, table, msg):
        t = ns(msg.header)
        with self.inbox:
            table[t] = msg
            self.newest = max(self.newest, t)
            # The images of a keyframe that still waits are kept, however far mapping is behind.
            waiting = [s for s, _ in self.pending]
            for old in [k for k in table if k < self.newest - self.buffer_ns]:
                if not any(abs(old - s) <= self.depth_gap_ns for s in waiting):
                    del table[old]

    def on_rgb(self, m):
        self.keep(self.rgb, m)

    def on_depth(self, m):
        self.keep(self.depth, m)

    def on_ids(self, m):
        self.keep(self.ids, m)

    def on_info(self, m):
        self.K = self.K or (m.k[0], m.k[4], m.k[2], m.k[5])

    def on_reference(self, m):
        with self.inbox:
            if len(self.reference) < 200:
                self.reference[ns(m.header)] = matrix(m.pose)

    def on_keyframes(self, m):
        stamps = [ns(p.header) for p in m.poses]
        with self.inbox:
            fresh = [s for s in stamps if all(s + d not in self.known for d in (0, -1, 1))
                     and not any(abs(s - k) <= 1_000_000 for k in self.known)] if set(stamps) - self.known else []
            self.known.update(fresh)
            self.pending += [(s, time.monotonic()) for s in fresh]
            self.longest_queue = max(self.longest_queue, len(self.pending))
            # A list that introduced a keyframe must be applied, or its pose could be lost.
            if self.lists and not self.lists[-1][1]:
                self.lists.pop()
            self.lists.append((m, bool(fresh)))

    # Worker -----------------------------------------------------------------
    @staticmethod
    def nearest(table, stamp, limit):
        k = min(table, key=lambda t: abs(t - stamp), default=None)
        return table[k] if k is not None and abs(k - stamp) <= limit else None

    def next_frame(self):
        """The oldest waiting keyframe whose images have arrived."""
        with self.inbox:
            for item in self.pending:
                s, _ = item
                rgb = self.nearest(self.rgb, s, 1_000_000)
                depth = self.nearest(self.depth, s, self.depth_gap_ns)
                ids = self.nearest(self.ids, s, 1_000_000) if self.needs_ids else None
                late = s < self.newest - self.buffer_ns
                # A nearer depth image may still be on its way.
                settled = late or (self.depth and max(self.depth) >= s)
                if rgb and depth and settled and (ids or not self.needs_ids):
                    self.pending.remove(item)
                    return s, rgb, depth, ids
                if late:
                    self.pending.remove(item)
                    self.dropped.append(s)
                    self.get_logger().error(f"keyframe {s} DROPPED: its images were not received")
                    return None
        return None

    def apply_lists(self):
        with self.inbox:
            lists, self.lists = self.lists, deque()
        for m, _ in lists:
            stamps, poses = [ns(p.header) for p in m.poses], [matrix(p.pose) for p in m.poses]
            with self.lock:
                self.map.update_keyframes(stamps, poses)
        return bool(lists)

    def load_describer(self):
        from ov_objects.perception import SiglipDescriber, limit_gpu_memory
        limit_gpu_memory(self.config.raw["models"]["gpu_memory_fraction"])
        self.describer = SiglipDescriber(self.config.raw["models"]["descriptor"])

    def work(self):
        try:
            while self.running and self.K is None:
                time.sleep(0.05)
            if not self.running:
                return
            self.perceive = self.config.perception(self.K, self.source, self.allowed)
            self.describer = self.perceive.describer
            self.map = ObjectMap(self.matcher, self.K, self.config.map)
            self.get_logger().info("models loaded, mapping")
            while self.running:
                moved = self.apply_lists()
                item = self.next_frame()
                if item is None:
                    if (moved or self.stale) and self.done:
                        self.publish_throttled()
                    time.sleep(0.01)
                    continue
                self.map_keyframe(*item)
        except Exception as e:  # noqa: BLE001  a dead worker must not look like an empty room
            self.get_logger().fatal(f"mapping stopped: {type(e).__name__}: {e}")
            raise

    def map_keyframe(self, stamp, rgb, depth, ids):
        t0 = time.monotonic()
        bgr = self.bridge.imgmsg_to_cv2(rgb, "bgr8")
        z = self.bridge.imgmsg_to_cv2(depth)
        z = z.astype(np.float32) / 1000 if z.dtype == np.uint16 else z
        ids = self.bridge.imgmsg_to_cv2(ids) if ids else None
        observations, found = self.perceive(stamp, bgr, z, ids)
        t1 = time.monotonic()
        self.apply_lists()
        with self.lock:
            if stamp not in self.map.keyframes.last_known:
                stamp = self.map.keyframes.key(stamp) or stamp
            self.map.add_keyframe(stamp, observations, z)
            if stamp not in self.map.depths:
                self.dropped.append(stamp)
                self.get_logger().error(f"keyframe {stamp} DROPPED: it has no pose")
                return
        if not self.done:
            self.align(stamp)
        self.done.append((stamp, observations))
        t2 = time.monotonic()
        self.publish_throttled(rgb.header.stamp)
        if self.pub_image.get_subscription_count():
            self.pub_image.publish(self.bridge.cv2_to_imgmsg(draw_detections(bgr, found), "bgr8", rgb.header))
        self.colors[stamp] = bgr[::8, ::8].copy()
        if len(self.done) % 10 == 0:
            self.publish_scene(rgb.header.stamp)
        if self.previous and len(self.done) % self.compare_every == 0:
            self.publish_changes(rgb.header.stamp)
        for name, spent in zip(self.seconds, (t1 - t0, t2 - t1, time.monotonic() - t2)):
            self.seconds[name] += spent

    def align(self, first):
        """T_apartment_slam = T_true_camera(t0) * inverse(T_slam_camera(t0))."""
        if not self.needs_reference:
            return
        with self.inbox:
            T = self.nearest(self.reference, first, 20_000_000)
        if T is None:
            self.get_logger().error("no reference pose for the first keyframe: visits cannot be compared")
            return
        self.T_apartment_world = T @ np.linalg.inv(self.map.keyframes.pose(first))

    # Services ---------------------------------------------------------------
    def on_query(self, request, response):
        if self.map is None or self.describer is None:
            response.message = "the map is not ready yet"
            return response
        prompt = self.config.raw["search"]["prompt"]
        vector = self.describer.text([prompt.format(request.text)])[0]
        with self.lock:
            hits = rank(vector, self.map.confirmed(), request.top_k or 5)
            for o, score in hits:
                lo, hi = o.box
                response.ids.append(o.id)
                response.labels.append(o.label)
                response.scores.append(score)
                response.positions.append(Point(**dict(zip("xyz", map(float, (lo + hi) / 2)))))
            markers = [m for i, (o, s) in enumerate(hits) for m in self.box_markers(
                "found", i, o.box, FOUND_COLOR, f'{i + 1}. {o.label}', 0.03 if i == 0 else 0.015)]
        response.success = bool(hits)
        response.message = f"{len(hits)} results, ranked by similarity (not probabilities)"
        self.send(self.pub_found, "found", markers, self.get_clock().now().to_msg())
        return response

    def on_save(self, request, response):
        folder = request.folder or self.output
        if not folder or not self.done:
            response.message = "nothing to save" if folder else "no folder given"
            return response
        for _ in range(600):  # let the queue run empty, nothing may be lost
            with self.inbox:
                if not self.pending:
                    break
            time.sleep(0.1)
        with self.lock:
            keys = [k for k, _ in self.done]
            m = self.map
            m.merge()
            rec = Recording(self.K, keys, [m.keyframes.pose(k) for k in keys], [m.depths[k] for k in keys],
                            [o for _, o in self.done], self.config.map.depth_stride, self.T_apartment_world, {
                "source": self.source, "matcher": self.mode, "keyframes": len(keys),
                "keyframes_dropped": len(self.dropped), "keyframes_waiting": len(self.pending),
                "keyframe_list_resets": m.keyframes.resets, "valid": m.keyframes.resets == 0 and not self.dropped,
                "observations": sum(len(o) for _, o in self.done), "objects": len(m.confirmed()),
                "seconds_per_keyframe": {k: round(v / len(keys), 4) for k, v in self.seconds.items()},
                "longest_queue": self.longest_queue,
                "keyframe_topic": self.get_parameter("keyframe_topic").value,
                "detector": self.config.raw["models"]["detector"] if self.source == "yoloe" else None})
            rec.save(folder)
            objects = len(m.confirmed())
        self.publish_map(self.get_clock().now().to_msg())
        if self.previous:
            self.publish_changes(self.get_clock().now().to_msg())
        response.success, response.objects = True, objects
        response.message = json.dumps(rec.info)
        self.get_logger().info(f"saved to {folder}: {response.message}")
        return response

    # Output -----------------------------------------------------------------
    def publish_throttled(self, stamp=None):
        """At most twice per second. Building markers costs more than mapping a keyframe."""
        if time.monotonic() - self.last_publish > 0.5:
            self.publish_map(stamp or self.get_clock().now().to_msg())
            self.stale = False
        else:
            self.stale = True

    def publish_map(self, stamp):
        self.last_publish = time.monotonic()
        out, markers = MappedObjectArray(), []
        out.header.frame_id, out.header.stamp = self.world, stamp
        with self.lock:
            for o in self.map.confirmed():
                lo, hi = o.box
                c, s = (lo + hi) / 2, hi - lo
                out.objects.append(MappedObject(
                    id=o.id, label=o.label, label_share=float(o.label_votes.get(o.label, 0.0)), views=o.views,
                    center=Point(x=c[0], y=c[1], z=c[2]), size=Vector3(x=s[0], y=s[1], z=s[2])))
                markers += self.box_markers("objects", o.id, o.box, OBJECT_COLOR, o.label)
                markers.append(self.points_marker("objects", o.id, o.points, OBJECT_COLOR))
        self.pub_objects.publish(out)
        self.send(self.pub_markers, "objects", markers, stamp)

    def publish_scene(self, stamp):
        """The keyframe images as a coloured cloud, only to see the objects in context."""
        if not self.pub_scene.get_subscription_count():
            return
        points, colors = [np.zeros((0, 3))], [np.zeros((0, 3), np.uint8)]
        with self.lock:
            for k, bgr in self.colors.items():
                T = self.map.keyframes.pose(k)
                if T is None:
                    continue
                z, step = self.map.depths[k], 8 // self.config.map.depth_stride
                z = z[::step, ::step][: bgr.shape[0], : bgr.shape[1]]
                ok = (z > 0.3) & (z < 4.0)
                p = transform(T, backproject(z, ok, [v / 8 for v in self.K]))
                below = p[:, 1] > T[1, 3] - 0.5  # y points down: cut the ceiling, it hides the room
                points.append(p[below])
                colors.append(bgr[ok][below])
        points, colors = np.concatenate(points), np.concatenate(colors)
        cells = np.floor(points / 0.03).astype(np.int64) @ (1, 1 << 20, 1 << 40)
        _, first = np.unique(cells, return_index=True)
        data = np.zeros(len(first), dtype=[("xyz", "f4", 3), ("rgb", "u1", 4)])
        data["xyz"], data["rgb"][:, :3] = points[first], colors[first]
        m = PointCloud2(height=1, width=len(data), point_step=16, row_step=16 * len(data), is_dense=True)
        m.header.frame_id, m.header.stamp = self.world, stamp
        m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate(("x", "y", "z", "rgb"))]
        m.data = data.tobytes()
        self.pub_scene.publish(m)

    def publish_changes(self, stamp):
        with self.lock:
            now = self.map.export(self.T_apartment_world)
        changes = compare_visits(self.previous, now, self.matcher, self.config.changes)
        back = np.linalg.inv(self.T_apartment_world)
        old, new = {o.id: o for o in self.previous.objects}, {o.id: o for o in now.objects}
        markers = []

        def box(o):
            p = transform(back, o.points)
            return p.min(0), p.max(0), p

        for i, c in enumerate(changes):
            if c.status in (UNCHANGED, NOT_REOBSERVED):
                continue
            color, word = STATUS_COLOR[c.status], c.status.upper()
            if c.first is not None:
                lo, hi, p = box(old[c.first])
                text = f"GONE: {old[c.first].label}" if c.status == GONE else "was here"
                markers += self.box_markers("changes", 2 * i, (lo, hi), color, text, 0.012, 0.6)
                markers.append(self.points_marker("changes", 2 * i, p, color, 0.5))
            if c.second is not None:
                lo2, hi2, _ = box(new[c.second])
                markers += self.box_markers("changes", 2 * i + 1, (lo2, hi2), color, f"{word}: {new[c.second].label}", 0.025)
            if c.status == MOVED:
                m = self.marker("changes_arrow", i, Marker.ARROW, color, 1.0)
                m.points = [Point(**dict(zip("xyz", map(float, x)))) for x in ((lo + hi) / 2, (lo2 + hi2) / 2)]
                m.scale.x, m.scale.y, m.scale.z = 0.03, 0.08, 0.12
                markers.append(m)
        self.send(self.pub_changes, "changes", markers, stamp)
        self.get_logger().info("changes so far: " + ", ".join(
            f"{sum(c.status == s for c in changes)} {s}" for s in STATUS_COLOR))

    def marker(self, name, i, kind, color, alpha):
        m = Marker(ns=name, id=int(i), type=kind, action=Marker.ADD)
        m.header.frame_id = self.world
        m.pose.orientation.w = 1.0
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=alpha)
        return m

    def box_markers(self, name, i, box, color, text, width=0.012, alpha=1.0):
        lo, hi = box
        corners = [[(lo, hi)[b >> a & 1][a] for a in range(3)] for b in range(8)]
        m = self.marker(name + "_box", i, Marker.LINE_LIST, color, alpha)
        m.scale.x = width
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for e in EDGES for p in (corners[e[0]], corners[e[1]])]
        t = self.marker(name + "_label", i, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0), alpha)
        t.text, t.scale.z = text, 0.12
        # In the world frame of vS-Graphs the y axis points down, so "above" is minimum y.
        t.pose.position = Point(x=float(lo[0] + hi[0]) / 2, y=float(lo[1]) - 0.08, z=float(lo[2] + hi[2]) / 2)
        return [m, t]

    def points_marker(self, name, i, points, color, alpha=0.9):
        m = self.marker(name + "_points", i, Marker.POINTS, color, alpha)
        m.scale.x = m.scale.y = 0.02
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in thin(points, 400)]
        return m

    def send(self, publisher, group, markers, stamp):
        """Publish with stable IDs and delete markers that are no longer there."""
        now = {(m.ns, m.id) for m in markers}
        for name, i in self.shown.get(group, set()) - now:
            m = Marker(ns=name, id=i, action=Marker.DELETE)
            m.header.frame_id = self.world
            markers.append(m)
        self.shown[group] = now
        for m in markers:
            m.header.stamp = stamp
        publisher.publish(MarkerArray(markers=markers))


def main():
    rclpy.init()
    node = ObjectMapper()
    executor = MultiThreadedExecutor(4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.running = False
        if node.worker:
            node.worker.join(timeout=5)


if __name__ == "__main__":
    main()
