"""The object layer alone. It listens to a running vS-Graphs, or to true poses."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, NotEqualsSubstitution, OrSubstitution, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

TEXT = {
    "source": ("yoloe", "yoloe: detected masks. truth: dataset masks, for evaluation"),
    "matcher": ("appearance", "geometry, label or appearance"),
    "rgb_topic": ("/camera/rgb/image_color", ""),
    "depth_topic": ("/camera/depth/image", ""),
    "camera_info_topic": ("/camera/rgb/camera_info", ""),
    "keyframe_topic": ("/vs_graphs/keyframe_list", ""),
    "object_ids_topic": ("", "dataset masks, for scoring only"),
    "object_ids_file": ("", "object_ids.json written by convert_flat.py"),
    "reference_pose_topic": ("", "true pose that places the first camera in the shared frame"),
    "previous_map": ("", "saved first visit to compare with"),
    "load_map": ("", "saved map to search, without mapping"),
    "output_folder": ("", "where save_map writes"),
    "config_folder": ("", "folder with objects.yaml and vocabulary.yaml"),
}


def generate_launch_description():
    args = [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in TEXT.items()]
    args += [DeclareLaunchArgument("use_sim_time", default_value="true"),
             DeclareLaunchArgument("true_poses", default_value="false",
                                   description="use TRUE poses instead of vS-Graphs keyframes"),
             DeclareLaunchArgument("true_pose_topic", default_value="/flat/gt/pose"),
             DeclareLaunchArgument("launch_rviz", default_value="false")]
    sim = {"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}
    text = {k: ParameterValue(LaunchConfiguration(k), value_type=str) for k in TEXT}
    true_poses = IfCondition(LaunchConfiguration("true_poses"))
    # Without vS-Graphs (true poses, or a saved map) nobody else publishes world -> map, and RViz would show nothing.
    alone = IfCondition(OrSubstitution(LaunchConfiguration("true_poses"),
                                       NotEqualsSubstitution(LaunchConfiguration("load_map"), "")))
    return LaunchDescription(args + [
        Node(package="open_vocab_objects_ros", executable="object_mapper.py", name="object_mapper",
             output="screen", parameters=[sim, text]),
        Node(package="open_vocab_objects_ros", executable="gt_keyframes.py", name="gt_keyframes",
             output="screen", condition=true_poses,
             parameters=[sim, {"pose_topic": LaunchConfiguration("true_pose_topic"),
                               "keyframe_topic": LaunchConfiguration("keyframe_topic")}]),
        # vS-Graphs publishes this transform itself: a map frame with z up.
        Node(package="tf2_ros", executable="static_transform_publisher", name="world_to_map", condition=alone,
             arguments=["--frame-id", "world", "--child-frame-id", "map",
                        "--qx", "0.5", "--qy", "-0.5", "--qz", "0.5", "--qw", "0.5"]),
        Node(package="rviz2", executable="rviz2", name="rviz_objects", condition=IfCondition(LaunchConfiguration("launch_rviz")),
             arguments=["-d", PathJoinSubstitution([FindPackageShare("open_vocab_objects_ros"), "config", "objects.rviz"])],
             parameters=[sim]),
    ])
