"""Run an exported G1 ONNX walking policy in plain (CPU) MuJoCo.

Sim-to-sim check: the policy was trained in MJX on GPU. Here it runs in the
standard C MuJoCo at a fixed 50 Hz control rate, the way it would run on a
robot computer.

Interactive viewer:
  python sim2sim/run_g1_onnx.py --policy policies/g1_flat_200m.onnx
  Drive with the keys in the TERMINAL (keep it focused, not the viewer):
    w/s or ↑/↓  forward speed ±0.1 m/s    a/d or ←/→  turn ±0.2 rad/s
    q/e         sideways ±0.1 m/s         space  stop     r  reset robot

Headless evaluation (prints metrics, optional video):
  python sim2sim/run_g1_onnx.py --policy policies/g1_flat_200m.onnx \
      --headless --vx 0.8 --seconds 20 --video sim2sim.mp4

Baseline without the policy (compare with the runs above):
  python sim2sim/run_g1_onnx.py --no-policy hold     # motors hold standing pose
  python sim2sim/run_g1_onnx.py --no-policy limp     # motors off

Stress test: --action-delay N delays every action by N control ticks (20 ms
each), like a slow controller or bus.
"""

import argparse
import collections
import json
import time

import mujoco
import numpy as np
import onnxruntime as ort
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import g1_constants
from mujoco_playground._src.locomotion.g1.base import get_assets

CTRL_DT = 0.02  # policy rate: 50 Hz
SIM_DT = 0.002  # physics rate: 500 Hz
ACTION_SCALE = 0.5
GAIT_FREQ = 1.5  # Hz; training samples 1.25–1.5
SETTLE_S = 2.0  # ignore the first seconds when scoring tracking
FALL_HEIGHT = 0.4  # pelvis below this (m) counts as a fall


class OnnxWalker:
  """Builds the 103-dim observation, runs the policy, writes joint targets."""

  def __init__(self, model, policy_path: str, action_delay: int = 0):
    self.sess = ort.InferenceSession(
        policy_path, providers=["CPUExecutionProvider"])
    self.default_q = model.keyframe("knees_bent").qpos[7:].copy()
    self.imu_site = model.site("imu_in_pelvis").id
    self.n_substeps = int(round(CTRL_DT / SIM_DT))
    self.command = np.zeros(3)
    self.action_delay = action_delay
    self.reset()

  def reset(self):
    self.last_action = np.zeros_like(self.default_q, dtype=np.float32)
    self.phase = np.array([0.0, np.pi])
    self.phase_dt = 2 * np.pi * GAIT_FREQ * CTRL_DT
    self.queue = collections.deque(
        [self.last_action.copy()] * self.action_delay)

  def obs(self, model, data) -> np.ndarray:
    gravity = data.site_xmat[self.imu_site].reshape(3, 3).T @ [0, 0, -1]
    return np.hstack([
        data.sensor("local_linvel_pelvis").data,
        data.sensor("gyro_pelvis").data,
        gravity,
        self.command,
        data.qpos[7:] - self.default_q,
        data.qvel[6:],
        self.last_action,
        np.cos(self.phase), np.sin(self.phase),
    ]).astype(np.float32)

  def control_step(self, model, data):
    action = self.sess.run(
        ["continuous_actions"], {"obs": self.obs(model, data)[None]})[0][0]
    if self.action_delay:
      self.queue.append(action)
      action = self.queue.popleft()
    # The policy observes the action that was actually applied, matching the
    # training environment (including the delay-randomized one).
    self.last_action = action.copy()
    data.ctrl[:] = self.default_q + ACTION_SCALE * action
    self.phase = np.fmod(self.phase + self.phase_dt + np.pi, 2 * np.pi) - np.pi


class NoPolicy(OnnxWalker):
  """Baseline without the learned policy.

  hold: motors keep the standing pose (what a naive controller would do).
  limp: motors switched off (a ragdoll).
  """

  def __init__(self, model, mode: str):
    self.default_q = model.keyframe("knees_bent").qpos[7:].copy()
    self.n_substeps = int(round(CTRL_DT / SIM_DT))
    self.command = np.zeros(3)
    self.action_delay = 0
    if mode == "limp":
      # Position actuator: force = kp*ctrl - kp*q - kd*qdot. Zero it all.
      model.actuator_gainprm[:, 0] = 0.0
      model.actuator_biasprm[:, 1:3] = 0.0
    self.reset()

  def control_step(self, model, data):
    data.ctrl[:] = self.default_q


def make_controller(model, args):
  if args.no_policy:
    return NoPolicy(model, args.no_policy)
  if not args.policy:
    raise SystemExit("--policy is required unless you use --no-policy")
  return OnnxWalker(model, args.policy, args.action_delay)


def load_model():
  # The G1 meshes come from MuJoCo Menagerie, which Playground downloads on
  # first use (git clone, once).
  mjx_env.ensure_menagerie_exists()
  model = mujoco.MjModel.from_xml_path(
      g1_constants.FEET_ONLY_FLAT_TERRAIN_XML.as_posix(), assets=get_assets())
  model.opt.timestep = SIM_DT
  data = mujoco.MjData(model)
  return model, data


def reset_robot(model, data, walker):
  mujoco.mj_resetDataKeyframe(model, data, model.keyframe("knees_bent").id)
  data.ctrl[:] = walker.default_q
  mujoco.mj_forward(model, data)
  walker.reset()


def run_headless(args):
  model, data = load_model()
  walker = make_controller(model, args)
  walker.command = np.array([args.vx, args.vy, args.wz])
  reset_robot(model, data, walker)

  renderer = None
  if args.video:
    renderer = mujoco.Renderer(model, height=480, width=640)
    frames = []

  n_ctrl = int(args.seconds / CTRL_DT)
  vx, vy, wz, fell_at = [], [], [], None
  t0 = time.perf_counter()
  for k in range(n_ctrl):
    walker.control_step(model, data)
    mujoco.mj_step(model, data, nstep=walker.n_substeps)
    lin = data.sensor("local_linvel_pelvis").data
    vx.append(lin[0]); vy.append(lin[1])
    wz.append(data.sensor("gyro_pelvis").data[2])
    if renderer is not None and k % 2 == 0:
      renderer.update_scene(data, camera="track")
      frames.append(renderer.render())
    if data.qpos[2] < FALL_HEIGHT:
      fell_at = round(k * CTRL_DT, 2)
      break
  wall = time.perf_counter() - t0

  s = int(SETTLE_S / CTRL_DT)
  vx_s, vy_s, wz_s = map(lambda a: np.array(a[s:]), (vx, vy, wz))
  ok = len(vx_s) > 0
  results = {
      "command": [args.vx, args.vy, args.wz],
      "action_delay_ticks": args.action_delay,
      "fell_at_s": fell_at,
      "vx_mean": float(vx_s.mean()) if ok else None,
      "vx_rmse": float(np.sqrt(np.mean((vx_s - args.vx) ** 2))) if ok else None,
      "vy_rmse": float(np.sqrt(np.mean((vy_s - args.vy) ** 2))) if ok else None,
      "yaw_rate_rmse": float(np.sqrt(np.mean((wz_s - args.wz) ** 2))) if ok else None,
      "realtime_factor": round(len(vx) * CTRL_DT / wall, 1),
  }
  print(json.dumps(results, indent=2))
  if args.out:
    with open(args.out, "w") as f:
      json.dump(results, f, indent=2)

  if renderer is not None:
    import mediapy as media
    media.write_video(args.video, frames, fps=1 / (2 * CTRL_DT))
    print("Saved", args.video)


def keyboard_thread(walker, pending_reset, stop):
  """Reads keys from the terminal (not the viewer window, which already uses
  arrows/space/backspace for its own functions)."""
  import select
  import sys
  import termios
  import tty

  if not sys.stdin.isatty():
    print("stdin is not a terminal: keyboard control disabled")
    return
  fd = sys.stdin.fileno()
  old = termios.tcgetattr(fd)
  tty.setcbreak(fd)
  arrows = {"A": "w", "B": "s", "C": "d", "D": "a"}  # ESC [ A..D
  try:
    while not stop.is_set():
      if not select.select([sys.stdin], [], [], 0.1)[0]:
        continue
      k = sys.stdin.read(1)
      if k == "\x1b" and sys.stdin.read(1) == "[":
        k = arrows.get(sys.stdin.read(1), "")
      c = walker.command
      if k == "w": c[0] = min(c[0] + 0.1, 1.5)
      elif k == "s": c[0] = max(c[0] - 0.1, -1.5)
      elif k == "a": c[2] = min(c[2] + 0.2, 3.0)
      elif k == "d": c[2] = max(c[2] - 0.2, -3.0)
      elif k == "q": c[1] = min(c[1] + 0.1, 0.8)
      elif k == "e": c[1] = max(c[1] - 0.1, -0.8)
      elif k == " ": c[:] = 0.0
      elif k == "r": pending_reset[0] = True
      else: continue
      print(f"\rcommand  vx={c[0]:+.1f} m/s  vy={c[1]:+.1f} m/s  "
            f"wz={c[2]:+.1f} rad/s   ", end="", flush=True)
  finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)


def run_viewer(args):
  import threading

  import mujoco.viewer

  model, data = load_model()
  walker = make_controller(model, args)
  reset_robot(model, data, walker)
  pending_reset, stop = [False], threading.Event()

  print(__doc__.split("Headless")[0].split("robot computer.")[1])
  kb = threading.Thread(
      target=keyboard_thread, args=(walker, pending_reset, stop), daemon=True)
  kb.start()

  with mujoco.viewer.launch_passive(model, data) as v:
    v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    v.cam.trackbodyid = model.body("pelvis").id
    v.cam.distance = 3.0
    try:
      while v.is_running():
        tick = time.perf_counter()
        with v.lock():
          if pending_reset[0]:
            reset_robot(model, data, walker)
            pending_reset[0] = False
          walker.control_step(model, data)
          mujoco.mj_step(model, data, nstep=walker.n_substeps)
        v.sync()
        time.sleep(max(0.0, CTRL_DT - (time.perf_counter() - tick)))
    finally:
      stop.set()
      kb.join(timeout=1)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--policy", help="path to g1_policy.onnx")
  p.add_argument("--no-policy", choices=["hold", "limp"],
                 help="baseline without the policy: hold the standing pose, or motors off")
  p.add_argument("--headless", action="store_true")
  p.add_argument("--vx", type=float, default=0.8)
  p.add_argument("--vy", type=float, default=0.0)
  p.add_argument("--wz", type=float, default=0.0)
  p.add_argument("--seconds", type=float, default=20.0)
  p.add_argument("--action-delay", type=int, default=0,
                 help="delay actions by N control ticks (20 ms each)")
  p.add_argument("--video", help="save an mp4 (headless only)")
  p.add_argument("--out", help="save metrics json (headless only)")
  args = p.parse_args()
  run_headless(args) if args.headless else run_viewer(args)
