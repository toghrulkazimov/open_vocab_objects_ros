#!/usr/bin/env python3
"""Stand-in for vS-Graphs when it cannot track a sequence.

Republishes TRUE camera poses in the form of the vS-Graphs keyframe list: a growing
nav_msgs/Path relative to the first camera. Results made with this node do not measure SLAM.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node

from ov_objects.geometry import matrix_to_quaternion, pose_matrix, rotation_angle_deg


class TrueKeyframes(Node):
    def __init__(self):
        super().__init__("gt_keyframes")
        self.distance = self.declare_parameter("min_distance", 0.05).value
        self.angle = self.declare_parameter("min_angle_deg", 5.0).value
        self.frame = self.declare_parameter("world_frame", "world").value
        source = self.declare_parameter("pose_topic", "/flat/gt/pose").value
        target = self.declare_parameter("keyframe_topic", "/ov_objects/gt_keyframe_list").value
        self.path = Path()
        self.path.header.frame_id = self.frame
        self.first_inv = self.last = None
        self.pub = self.create_publisher(Path, target, 10)
        self.create_subscription(PoseStamped, source, self.on_pose, 100)
        self.get_logger().warn("publishing TRUE poses instead of vS-Graphs keyframes")

    def on_pose(self, m):
        p, q = m.pose.position, m.pose.orientation
        T = pose_matrix([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        if self.first_inv is None:
            self.first_inv = np.linalg.inv(T)
        T = self.first_inv @ T
        if self.last is not None:
            step = np.linalg.inv(self.last) @ T
            if np.linalg.norm(step[:3, 3]) < self.distance and rotation_angle_deg(step[:3, :3]) < self.angle:
                return
        self.last = T
        out = PoseStamped()
        out.header.stamp, out.header.frame_id = m.header.stamp, self.frame
        out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, T[:3, 3])
        o = out.pose.orientation
        o.x, o.y, o.z, o.w = map(float, matrix_to_quaternion(T[:3, :3]))
        self.path.header.stamp = m.header.stamp
        self.path.poses.append(out)
        self.pub.publish(self.path)


def main():
    rclpy.init()
    node = TrueKeyframes()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
