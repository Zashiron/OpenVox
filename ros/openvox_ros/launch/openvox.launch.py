"""ros2 launch openvox_ros openvox.launch.py [config_file:=/path/openvox.toml] [ros_audio:=true]"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("openvox_ros"), "config", "openvox.yaml")
    args = [
        DeclareLaunchArgument("config_file", default_value=""),
        DeclareLaunchArgument("listen", default_value="true"),
        DeclareLaunchArgument("ros_audio", default_value="false"),
    ]
    node = Node(
        package="openvox_ros",
        executable="openvox_node",
        name="openvox",
        output="screen",
        parameters=[params, {
            "config_file": LaunchConfiguration("config_file"),
            "listen": LaunchConfiguration("listen"),
            "ros_audio": LaunchConfiguration("ros_audio"),
        }],
    )
    return LaunchDescription(args + [node])
