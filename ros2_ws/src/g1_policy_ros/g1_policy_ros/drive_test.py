"""Headless check of the full ROS loop: stand, walk at a fixed /cmd_vel, stop.

  ros2 run g1_policy_ros drive_test --ros-args -p vx:=0.8 -p walk_s:=15.0

Prints the measured walking speed, yaw rate and whether the robot fell, using
/g1/odom, and the sensor->motor latency reported by sim_node.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64


class DriveTest(Node):

  def __init__(self):
    super().__init__("drive_test")
    self.vx_cmd = self.declare_parameter("vx", 0.8).value
    self.stand_s = self.declare_parameter("stand_s", 3.0).value
    self.walk_s = self.declare_parameter("walk_s", 15.0).value
    self.settle_s = self.declare_parameter("settle_s", 2.0).value
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
    self.create_subscription(Odometry, "/g1/odom", self.on_odom, qos)
    self.create_subscription(Float64, "/g1/actuation_latency",
                             lambda m: self.lat.append(m.data), 10)
    self.t0 = None
    self.vx, self.wz, self.lat = [], [], []
    self.min_z, self.fell_at = 9.0, None
    self.done = False
    self.create_timer(0.05, self.tick)

  def elapsed(self):
    return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

  def on_odom(self, m):
    if self.t0 is None:
      self.t0 = self.get_clock().now()
      return
    t = self.elapsed()
    z = m.pose.pose.position.z
    if z < 0.4 and self.fell_at is None:
      self.fell_at = round(t, 2)
    if self.stand_s + self.settle_s < t < self.stand_s + self.walk_s:
      self.vx.append(m.twist.twist.linear.x)
      self.wz.append(m.twist.twist.angular.z)

  def tick(self):
    if self.t0 is None:
      return
    t = self.elapsed()
    cmd = Twist()
    if self.stand_s < t < self.stand_s + self.walk_s:
      cmd.linear.x = self.vx_cmd
    self.pub.publish(cmd)
    if t > self.stand_s + self.walk_s + 1.0:
      self.done = True


def main():
  rclpy.init()
  n = DriveTest()
  while rclpy.ok() and not n.done:
    rclpy.spin_once(n, timeout_sec=0.1)
  vx, wz = np.array(n.vx), np.array(n.wz)
  lat = np.array(n.lat) * 1000
  print(f"command vx={n.vx_cmd} m/s | fell: {n.fell_at} | "
        f"vx mean {vx.mean():.2f} m/s (rmse {np.sqrt(np.mean((vx - n.vx_cmd) ** 2)):.2f}) | "
        f"yaw-rate rmse {np.sqrt(np.mean(wz ** 2)):.2f} rad/s | "
        f"latency mean {lat.mean():.1f} ms, p95 {np.percentile(lat, 95):.1f} ms, "
        f"max {lat.max():.1f} ms")
  n.destroy_node()
  rclpy.try_shutdown()


if __name__ == "__main__":
  main()
