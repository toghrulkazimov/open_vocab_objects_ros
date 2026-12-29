"""vS-Graphs (RGB-D) and the object layer together. vS-Graphs is used as it is."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    c = LaunchConfiguration
    shared = {"rgb": "/camera/rgb/image_color", "depth": "/camera/depth/image", "info": "/camera/rgb/camera_info"}
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in shared.items()]
    args += [DeclareLaunchArgument("sensor_config", default_value="TUM3", description="camera file of vS-Graphs"),
             DeclareLaunchArgument("settings_file", description="full path of a camera file, instead of sensor_config",
                                   default_value=[FindPackageShare("vs_graphs"), "/config/RGB-D/", c("sensor_config"), ".yaml"]),
             DeclareLaunchArgument("vsgraphs_rviz", default_value="false", description="the RViz layout of vS-Graphs"),
             DeclareLaunchArgument("launch_rviz", default_value="false", description="the RViz layout of the object layer")]

    def include(package, file, arguments):
        # A group keeps the arguments of one launch file from changing the other one.
        return GroupAction([IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(package), "launch", file])),
            launch_arguments=arguments.items())])

    return LaunchDescription(args + [
        include("vs_graphs", "rgbd.launch.py", {
            "rgb_image_topic": c("rgb"), "depth_image_topic": c("depth"), "rgb_camera_info_topic": c("info"),
            "settings_file": c("settings_file"), "launch_rviz": c("vsgraphs_rviz")}),
        include("open_vocab_objects_ros", "objects.launch.py", {
            "rgb_topic": c("rgb"), "depth_topic": c("depth"), "camera_info_topic": c("info"),
            "launch_rviz": c("launch_rviz")}),
    ])
