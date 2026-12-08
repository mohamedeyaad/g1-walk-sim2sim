"""MuJoCo G1 simulation that behaves like a robot driver.

Publishes:   /g1/joint_states (sensor_msgs/JointState)
             /g1/imu (sensor_msgs/Imu)        pelvis orientation + gyro
             /g1/odom (nav_msgs/Odometry)     pelvis pose; twist in body frame
             /g1/actuation_latency (std_msgs/Float64)  sensor -> motor time, s
Subscribes:  /g1/joint_commands (sensor_msgs/JointState, position = targets)
Services:    /g1/reset (std_srvs/Trigger)

Physics runs at 500 Hz and follows the wall clock; state is published and the
newest command applied at sim_rate_hz. On a real robot, this node is what the
robot's driver replaces.
"""
import collections
import time

import mujoco
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64
from std_srvs.srv import Trigger

SIM_DT = 0.002
FALL_HEIGHT = 0.4


def load_model():
  from mujoco_playground._src import mjx_env
  from mujoco_playground._src.locomotion.g1 import g1_constants
  from mujoco_playground._src.locomotion.g1.base import get_assets
  mjx_env.ensure_menagerie_exists()  # downloads the G1 meshes once
  model = mujoco.MjModel.from_xml_path(
      g1_constants.FEET_ONLY_FLAT_TERRAIN_XML.as_posix(), assets=get_assets())
  model.opt.timestep = SIM_DT
  return model


class SimNode(Node):

  def __init__(self):
    super().__init__("sim_node")
    p = self.declare_parameter
    self.joint_names = list(p("joint_names", [""]).value)
    self.default_q = np.array(p("default_pose", [0.0]).value)
    rate = p("sim_rate_hz", 200.0).value
    self.extra_delay = p("extra_delay_ms", 0.0).value / 1000.0
    self.cmd_timeout = p("command_timeout_s", 0.1).value
    viewer = p("viewer", True).value

    self.model = load_model()
    self.data = mujoco.MjData(self.model)
    names = [self.model.joint(i).name for i in range(1, self.model.njnt)]
    if names != self.joint_names:
      raise RuntimeError("joint_names parameter doesn't match the model")
    self.imu_site = self.model.site("imu_in_pelvis").id

    self.pending = collections.deque()  # (apply_at_wall_time, targets, stamp)
    self.latencies = []
    self.fallen_logged = False

    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    self.pub_js = self.create_publisher(JointState, "/g1/joint_states", qos)
    self.pub_imu = self.create_publisher(Imu, "/g1/imu", qos)
    self.pub_odom = self.create_publisher(Odometry, "/g1/odom", qos)
    self.pub_lat = self.create_publisher(Float64, "/g1/actuation_latency", 10)
    self.create_subscription(JointState, "/g1/joint_commands", self.on_command, qos)
    self.create_service(Trigger, "/g1/reset", self.on_reset)
    self.create_timer(1.0 / rate, self.tick)
    self.create_timer(5.0, self.report)

    self.viewer = None
    if viewer:
      from mujoco import viewer as mj_viewer  # only needed with a display
      self.viewer = mj_viewer.launch_passive(self.model, self.data)
      self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
      self.viewer.cam.trackbodyid = self.model.body("pelvis").id
      self.viewer.cam.distance = 3.0
    self.viewer_period = 1.0 / 60.0  # redraw at 60 Hz, not every sim tick
    self.last_view = 0.0
    self.overruns = 0
    self.reset()  # start the real-time clock only now that everything is up
    self.get_logger().info(
        f"G1 sim running: state at {rate:.0f} Hz, extra delay "
        f"{self.extra_delay * 1000:.0f} ms, viewer {'on' if viewer else 'off'}")

  def reset(self):
    mujoco.mj_resetDataKeyframe(self.model, self.data,
                                self.model.keyframe("knees_bent").id)
    self.data.ctrl[:] = self.default_q
    mujoco.mj_forward(self.model, self.data)
    self.t0_wall = time.monotonic()
    self.last_cmd_wall = None
    self.fallen_logged = False

  def on_reset(self, _req, res):
    self.reset()
    self.pending.clear()
    res.success, res.message = True, "robot reset to standing pose"
    return res

  def on_command(self, msg):
    targets = np.asarray(msg.position, dtype=float)
    if len(targets) != self.model.nu:
      return
    self.pending.append((time.monotonic() + self.extra_delay, targets,
                         Time.from_msg(msg.header.stamp)))

  def tick(self):
    now_wall = time.monotonic()
    # Apply the newest command whose (artificial) delay has passed.
    applied = None
    while self.pending and self.pending[0][0] <= now_wall:
      applied = self.pending.popleft()
    if applied is not None:
      self.data.ctrl[:] = applied[1]
      self.last_cmd_wall = now_wall
      lat = (self.get_clock().now() - applied[2]).nanoseconds * 1e-9
      self.latencies.append(lat)
      self.pub_lat.publish(Float64(data=lat))
    elif (self.last_cmd_wall is None
          or now_wall - self.last_cmd_wall > self.cmd_timeout):
      self.data.ctrl[:] = self.default_q  # no controller: hold the pose

    # Advance physics to the wall clock. If we fall more than 20 ms behind
    # (a stall), drop the backlog instead of fast-forwarding: a burst of
    # physics with no new commands would act like a huge actuation delay.
    behind = (now_wall - self.t0_wall) - self.data.time
    if behind > 0.02:
      self.t0_wall += behind - SIM_DT
      self.overruns += 1
      behind = SIM_DT
    n = int(behind / SIM_DT)
    if n > 0:
      mujoco.mj_step(self.model, self.data, nstep=n)
    if self.data.qpos[2] < FALL_HEIGHT and not self.fallen_logged:
      self.get_logger().warn(
          f"Robot fell at t={self.data.time:.1f} s (call /g1/reset)")
      self.fallen_logged = True

    self.publish_state()
    if self.viewer is not None and now_wall - self.last_view >= self.viewer_period:
      if not self.viewer.is_running():
        raise SystemExit
      self.viewer.sync()
      self.last_view = now_wall

  def publish_state(self):
    d = self.data
    stamp = self.get_clock().now().to_msg()

    js = JointState()
    js.header.stamp = stamp
    js.name = self.joint_names
    js.position = d.qpos[7:].tolist()
    js.velocity = d.qvel[6:].tolist()
    self.pub_js.publish(js)

    quat = np.empty(4)  # w, x, y, z
    mujoco.mju_mat2Quat(quat, d.site_xmat[self.imu_site])
    gyro = d.sensor("gyro_pelvis").data
    imu = Imu()
    imu.header.stamp, imu.header.frame_id = stamp, "pelvis"
    imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z = quat
    imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = gyro
    acc = d.sensor("accelerometer_pelvis").data
    imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = acc
    self.pub_imu.publish(imu)

    od = Odometry()
    od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "odom", "pelvis"
    pos = od.pose.pose.position
    pos.x, pos.y, pos.z = d.qpos[:3]
    ori = od.pose.pose.orientation
    ori.w, ori.x, ori.y, ori.z = d.qpos[3:7]
    lin = d.sensor("local_linvel_pelvis").data  # body frame, like an estimator
    t = od.twist.twist
    t.linear.x, t.linear.y, t.linear.z = lin
    t.angular.x, t.angular.y, t.angular.z = gyro
    self.pub_odom.publish(od)

  def report(self):
    if not self.latencies:
      return
    lat = np.array(self.latencies) * 1000
    self.latencies.clear()
    self.get_logger().info(
        f"sensor->motor latency over {len(lat)} commands: mean {lat.mean():.1f} ms, "
        f"p95 {np.percentile(lat, 95):.1f} ms, max {lat.max():.1f} ms"
        + (f" | {self.overruns} sim stalls >20 ms skipped" if self.overruns else ""))
    self.overruns = 0


def main():
  rclpy.init()
  node = SimNode()
  try:
    rclpy.spin(node)
  except (KeyboardInterrupt, SystemExit):
    pass
  finally:
    if node.viewer is not None:
      node.viewer.close()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
  main()
