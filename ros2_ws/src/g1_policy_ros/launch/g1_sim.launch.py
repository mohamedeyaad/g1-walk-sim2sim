"""Start the MuJoCo G1 sim and the walking policy.

  ros2 launch g1_policy_ros g1_sim.launch.py policy:=/abs/path/g1_policy.onnx
  options: viewer:=false  extra_delay_ms:=40

Then drive it from another terminal:
  ros2 run teleop_twist_keyboard teleop_twist_keyboard
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
  params = os.path.join(get_package_share_directory("g1_policy_ros"),
                        "config", "g1_policy.yaml")
  policy = LaunchConfiguration("policy")
  viewer = LaunchConfiguration("viewer")
  delay = LaunchConfiguration("extra_delay_ms")
  return LaunchDescription([
      DeclareLaunchArgument("policy", description="absolute path to the .onnx policy"),
      DeclareLaunchArgument("viewer", default_value="true"),
      DeclareLaunchArgument("extra_delay_ms", default_value="0.0"),
      Node(package="g1_policy_ros", executable="sim_node", name="sim_node",
           output="screen",
           parameters=[params, {
               "viewer": ParameterValue(viewer, value_type=bool),
               "extra_delay_ms": ParameterValue(delay, value_type=float)}]),
      Node(package="g1_policy_ros", executable="policy_node", name="policy_node",
           output="screen", parameters=[params, {"policy_path": policy}]),
  ])
