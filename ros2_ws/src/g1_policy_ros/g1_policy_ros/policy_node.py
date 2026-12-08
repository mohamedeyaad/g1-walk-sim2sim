"""Walking policy as a ROS 2 controller.

Subscribes:  /cmd_vel (geometry_msgs/Twist)        velocity command
             /g1/joint_states (sensor_msgs/JointState)
             /g1/imu (sensor_msgs/Imu)              pelvis orientation + gyro
             /g1/odom (nav_msgs/Odometry)           pelvis velocity (body frame)
Publishes:   /g1/joint_commands (sensor_msgs/JointState, position = targets)

Only needs numpy + onnxruntime: no simulator code, so the same node can drive
a real robot whose driver publishes these topics.
"""
import numpy as np
import onnxruntime as ort
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState


def gravity_in_body(qx, qy, qz, qw):
  """World gravity direction [0, 0, -1] expressed in the body frame (R^T g)."""
  # Third row of R (world z axis in body coordinates), negated.
  return -np.array([2 * (qx * qz - qw * qy),
                    2 * (qy * qz + qw * qx),
                    1 - 2 * (qx * qx + qy * qy)])


class PolicyNode(Node):

  def __init__(self):
    super().__init__("policy_node")
    p = self.declare_parameter
    self.joint_names = list(p("joint_names", [""]).value)
    self.default_q = np.array(p("default_pose", [0.0]).value)
    path = p("policy_path", "").value
    self.rate = p("rate_hz", 50.0).value
    self.action_scale = p("action_scale", 0.5).value
    gait_freq = p("gait_frequency", 1.5).value
    self.cmd_timeout = p("cmd_timeout_s", 0.5).value
    self.limits = np.array([p("max_vx", 1.0).value, p("max_vy", 0.5).value,
                            p("max_wz", 1.0).value])
    if not path:
      raise RuntimeError("policy_path parameter is required")
    if len(self.default_q) != len(self.joint_names):
      raise RuntimeError("default_pose and joint_names lengths differ")

    self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    n = len(self.joint_names)
    self.last_action = np.zeros(n, np.float32)
    self.phase = np.array([0.0, np.pi])
    self.phase_dt = 2 * np.pi * gait_freq / self.rate
    self.command = np.zeros(3)
    self.last_cmd_time = None
    self.joints = self.imu = self.odom = None

    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
    self.create_subscription(JointState, "/g1/joint_states", self.on_joints, qos)
    self.create_subscription(Imu, "/g1/imu", lambda m: setattr(self, "imu", m), qos)
    self.create_subscription(Odometry, "/g1/odom", lambda m: setattr(self, "odom", m), qos)
    self.pub = self.create_publisher(JointState, "/g1/joint_commands", qos)
    self.create_timer(1.0 / self.rate, self.step)
    self.get_logger().info(f"Loaded {path} ({n} joints, {self.rate:.0f} Hz)")

  def on_cmd(self, msg):
    cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
    self.command = np.clip(cmd, -self.limits, self.limits)
    self.last_cmd_time = self.get_clock().now()

  def on_joints(self, msg):
    if self.joints is None:  # map incoming order to policy order once
      idx = {n: i for i, n in enumerate(msg.name)}
      self.order = np.array([idx[n] for n in self.joint_names])
    self.joints = msg

  def step(self):
    if self.joints is None or self.imu is None or self.odom is None:
      return  # waiting for the first sensor messages
    now = self.get_clock().now()
    if (self.last_cmd_time is None
        or (now - self.last_cmd_time).nanoseconds * 1e-9 > self.cmd_timeout):
      self.command[:] = 0.0

    q = np.asarray(self.joints.position)[self.order]
    dq = np.asarray(self.joints.velocity)[self.order]
    o = self.imu.orientation
    w = self.imu.angular_velocity
    v = self.odom.twist.twist.linear
    obs = np.hstack([
        [v.x, v.y, v.z],
        [w.x, w.y, w.z],
        gravity_in_body(o.x, o.y, o.z, o.w),
        self.command,
        q - self.default_q,
        dq,
        self.last_action,
        np.cos(self.phase), np.sin(self.phase),
    ]).astype(np.float32)[None]

    action = self.sess.run(["continuous_actions"], {"obs": obs})[0][0]
    self.last_action = action.copy()
    self.phase = np.fmod(self.phase + self.phase_dt + np.pi, 2 * np.pi) - np.pi

    out = JointState()
    # Stamp with the sensor time this action was computed from, so the sim
    # can measure sensor-to-actuation latency.
    out.header.stamp = self.joints.header.stamp
    out.name = self.joint_names
    out.position = (self.default_q + self.action_scale * action).tolist()
    self.pub.publish(out)


def main():
  rclpy.init()
  node = PolicyNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
  main()
