# g1-walk-sim2sim

[![walk test](https://github.com/mohamedeyaad/g1-walk-sim2sim/actions/workflows/walk-test.yml/badge.svg)](https://github.com/mohamedeyaad/g1-walk-sim2sim/actions/workflows/walk-test.yml)

Train a walking policy for the Unitree G1 humanoid in MuJoCo (MJX + Brax PPO),
then take it through the steps a real deployment needs: export, sim-to-sim
transfer at a fixed control rate, ROS 2 integration, robustness testing and a
one-command Docker setup.

> 🚧 Work in progress. Results below are filled in as each stage is done.

[![Video: G1 walking policy and the latency fix](https://img.youtube.com/vi/j2aR_vc8qaA/maxresdefault.jpg)](https://youtu.be/j2aR_vc8qaA)

![G1 walking at 0.8 m/s in plain CPU MuJoCo](media/walk.gif)

*The 200M-step policy walking at a commanded 0.8 m/s, running in plain CPU
MuJoCo at 50 Hz (sim-to-sim, not the training simulator).*

## Roadmap

- [x] **1. Train** – velocity-tracking (joystick) policy in MuJoCo Playground (Colab / Kaggle GPU)
- [x] **2. Export** – policy → ONNX, checked against the JAX policy
- [x] **3. Sim-to-sim** – run the ONNX policy in plain CPU MuJoCo at 50 Hz
- [x] **4. Stress test** – found the policy falls with 40 ms action latency; fixed it with action-delay randomization
- [x] **5. ROS 2** – policy as a ROS 2 controller node + MuJoCo sim node, driven via `/cmd_vel`
- [x] **6. Docker** – `docker compose up` launches sim + policy (headless)

## Quick start: training

Open [`notebooks/01_train_g1_joystick.ipynb`](notebooks/01_train_g1_joystick.ipynb)
in Google Colab (GPU runtime) or Kaggle (GPU T4 x2, Internet on; ~30 free GPU
hours/week, and "Save & Run All" keeps running with the tab closed) and run all cells.

| Setting | Default | Notes |
|---|---|---|
| `ENV_NAME` | `G1JoystickFlatTerrain` | `G1JoystickRoughTerrain` once flat works |
| `NUM_TIMESTEPS` | 200M (Playground default) | `50_000_000` for a quick first look |
| `NUM_ENVS` | 8192 | drop to 4096 on out-of-memory |
| `SAVE_TO_DRIVE` | off | turn on for long runs so a disconnect doesn't lose them |
| `ACTION_DELAY_MAX` | 0 | action-delay randomization: 0..N ticks of 20 ms per environment (2 = 0–40 ms) |
| `RESUME_FROM` | none | a checkpoint folder to continue from, or `"latest"` (newest checkpoint in attached Kaggle datasets / your Drive folder); trains `NUM_TIMESTEPS` more |

Each run writes to its own folder:

```
config.json       env + PPO settings (reproducibility)
metrics.csv       every logged metric, incl. each reward term
checkpoints/      Brax checkpoints (resume / fine-tune)
params.pkl        final policy parameters
g1_policy.onnx    exported policy: input "obs" [1,103] → output "continuous_actions" [1,29]
eval.json         tracking RMSE + falls under pushes
tracking.png      commanded vs measured velocity
walk.mp4          rollout video
```

Copy `g1_policy.onnx` into [`policies/`](policies/) renamed after the run
(e.g. `g1_flat_200m.onnx`) and log the run in [`NOTES.md`](NOTES.md).

## Sim-to-sim: run the policy in plain MuJoCo

Uses the same `.venv` as the [ROS 2 section](#ros-2-the-policy-as-a-controller)
(the setup there works with or without ROS installed):

```bash
source .venv/bin/activate

# Viewer; drive with keys in the terminal (w/s speed, a/d turn, q/e sideways, space stop, r reset)
python sim2sim/run_g1_onnx.py --policy policies/g1_flat_200m.onnx

# Metrics + video
python sim2sim/run_g1_onnx.py --policy policies/g1_flat_200m.onnx --headless --vx 0.8 --video sim2sim.mp4

# Baselines without the policy, and a latency stress test
python sim2sim/run_g1_onnx.py --no-policy hold     # motors hold the standing pose
python sim2sim/run_g1_onnx.py --no-policy limp     # motors off
python sim2sim/run_g1_onnx.py --policy policies/g1_flat_200m.onnx --headless --action-delay 2
```

## Results

Training eval (MJX, `notebooks/01`, fixed 0.8 m/s command for tracking; random pushes for robustness):

| Run | Steps | Hardware / time | vx RMSE | Yaw-rate RMSE | Falls / 10 pushed episodes |
|---|---|---|---|---|---|
| g1_flat_50m | 53M | Colab T4, 35 min | 0.20 | 0.60 | 6/10 |
| g1_flat_200m | 205M (resumed from 50M) | + Kaggle 2×T4, 56 min | **0.07** | 0.36 | **1/10** |
| g1_flat_200m_delay40 (seeds 0 / 1 / 2) | +100M with 0–40 ms delay randomization | + Kaggle 2×T4, ~35 min each | 0.16 / 0.14 / 0.11 | 0.28 / 0.37 / 0.37 | 3 / 2 / 1 of 10 |

Sim-to-sim (plain CPU MuJoCo at 50 Hz, `sim2sim/run_g1_onnx.py`, 20 s, command 0.8 m/s).
The last column is 3 seeds of the same fine-tuning run: mean (range).

| Test | No policy | 50M | 200M | 200M + delay randomization (3 seeds) |
|---|---|---|---|---|
| Walk, no delay | falls in 0.4 s (motors off) / 1.2 s (holding pose) | 0.57 m/s mean (RMSE 0.23) | **0.80 m/s** (RMSE 0.03) | 0.73 m/s (0.70–0.75) |
| Yaw wobble, no delay (RMSE, rad/s) | – | – | 0.30 | 0.25 (0.14–0.31) |
| Zero command, 20 s | – | drifts 2.4 m, turns 51° | **0.03 m, 0°** | 0.04 m, 2–7° |
| + 20 ms action delay | – | falls at 11.6 s | no fall | no fall (3/3) |
| + 40 ms action delay | – | falls at 2.5 s | falls at 4.4 s | **no fall (3/3)**, 0.75 m/s (0.71–0.78) |
| + 60 ms action delay | – | falls at 1.6 s | falls at 1.7 s | **no fall (3/3)**, 0.69 m/s (0.65–0.71) |

### Latency: the sim-to-real fix

![Both policies with 40 ms action delay](media/latency_40ms.gif)

The 200M policy was trained with zero actuation delay and falls with 40 ms.
Fine-tuning it for 100M steps with a random 0–40 ms action delay per
environment (`ACTION_DELAY_MAX = 2`) removes the falls up to **60 ms**, beyond
the trained range, in **all 3 seeds**. The trade-off: it walks 6–12% slower
than commanded at no delay (0.70–0.75 vs 0.80 m/s), and in the training sim
push falls are 1–3/10 (200M: 1/10).

## ROS 2: the policy as a controller

Two nodes, split the way a real robot is:

```
teleop_twist_keyboard ──/cmd_vel──►  policy_node  ──/g1/joint_commands──►  sim_node (MuJoCo)
                                         ▲                                     │
                                         └── /g1/joint_states, /g1/imu, /g1/odom ┘
```

- **`policy_node`** – the controller. Builds the observation from the sensor
  topics and `/cmd_vel`, runs the ONNX policy at 50 Hz, publishes joint
  position targets. Depends only on numpy + onnxruntime, no simulator code.
- **`sim_node`** – stands in for the robot driver. Runs MuJoCo in real time
  (500 Hz physics), publishes joint states, IMU and odometry at 200 Hz, applies
  the newest joint targets, and reports the measured sensor→motor latency on
  `/g1/actuation_latency`. `extra_delay_ms` adds artificial actuation delay;
  `/g1/reset` (std_srvs/Trigger) puts the robot back on its feet.

**Setup** (once). The nodes need ROS *and* MuJoCo/onnxruntime in the same
Python, so use a venv that also sees the ROS packages, and build with that
venv's Python (an apt-installed `colcon` would otherwise build the nodes for
the system Python). Without ROS 2 Jazzy installed, skip the first `source`
line and the last line: the venv then serves the sim-to-sim script only.

```bash
cd g1-walk-sim2sim
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install "playground==0.2.0" "jax==0.9.2" "mujoco==3.16.0" "mujoco-mjx==3.16.0" \
    onnxruntime mediapy setuptools colcon-common-extensions
cd ros2_ws && python -m colcon build
```

**Run** (in every new terminal, first: `source /opt/ros/jazzy/setup.bash`,
`source .venv/bin/activate`, `source ros2_ws/install/setup.bash`):

```bash
ros2 launch g1_policy_ros g1_sim.launch.py policy:=$(realpath policies/g1_flat_200m_delay40.onnx)

# second terminal: drive it (i/, = forward/back, j/l = turn, k = stop)
ros2 run teleop_twist_keyboard teleop_twist_keyboard

# put it back on its feet
ros2 service call /g1/reset std_srvs/srv/Trigger

# or a scripted check: stand 3 s, walk 15 s at 0.8 m/s, print speed + latency
ros2 run g1_policy_ros drive_test
```

Launch options: `viewer:=false` (headless), `extra_delay_ms:=40` (latency test).

**Results through the ROS loop** (`drive_test`, 0.8 m/s command; measured
headless on a Linux machine; loop latency depends on the machine, and the
viewer adds some):

| Policy | Extra delay | Measured sensor→motor latency | Result |
|---|---|---|---|
| 200M | 0 ms | ~5 ms | walks, 0.80 m/s (RMSE 0.03) |
| 200M | 40 ms | ~45–50 ms | **falls** within a few seconds, even while standing |
| 200M + delay randomization (seed 0) | 40 ms | ~45–50 ms | **walks**, 0.71 m/s (RMSE 0.10–0.11) |
| laptop (WSL2), viewer off: 200M + delay randomization (seed 0) | 0 ms | mean 4.9 ms, p95 5.0 ms | walks, 0.70 m/s (RMSE 0.10) |
| laptop (WSL2), **Docker** (`docker compose`), headless: 200M + delay randomization (seed 0) | 0 ms | p95 5 or 10 ms depending on the run (timer phase, see below); one startup stall | walks, 0.70 m/s (RMSE 0.10) |
| laptop (WSL2), viewer on: 200M + delay randomization (seed 0) | 0 ms | mean ~10 ms, p95 ~30 ms, 3–4 stalls/s | walks, 0.72 m/s (RMSE 0.09) |
| laptop (WSL2), viewer on: 200M | 0 ms | mean ~14 ms, p95 ~33 ms, stalls | walks, 0.82 m/s (RMSE 0.05) |

Same picture as the direct sim-to-sim tests: the latency fix carries over to a
real ROS 2 control loop.

The policy runs on its own 50 Hz timer, so its phase against the 200 Hz sim is set
at startup: a run gets either one sim tick (5 ms) or two (10 ms). Both walk; the
policy was trained with 0–40 ms.

On a laptop the loop is exactly one 5 ms sim tick, until the MuJoCo viewer is
drawn in the same process: then timing jitter reaches ~30 ms at p95. Both
policies walk through it, but `sim_node` skips stalls longer than 20 ms
instead of simulating them, so this does not show what real-world jitter would
do. Next step: move visualization into its own node.

**What a real G1 would still need.** The policy node is decoupled from the
simulator, but it is not hardware-ready:

- a bridge between these topics and Unitree's low-level interface
  (`unitree_sdk2` / `unitree_ros2`: per-motor position + kp/kd)
- motor gains matching the simulated actuators
- a base-velocity estimator: the policy observes pelvis linear velocity, which
  the sim measures perfectly but a real robot has to estimate (IMU + leg
  kinematics). Alternative: retrain without that observation
- safety: e-stop, soft start into the standing pose, damping mode on faults

## Docker: one command, no ROS install

Needs Docker with Compose on Linux (host networking). Two images from
[`docker/Dockerfile`](docker/Dockerfile):

- **`g1-walk/policy`**: ROS 2 Jazzy + onnxruntime + the policies. Only what a
  robot computer would need.
- **`g1-walk/sim`**: adds MuJoCo + Playground and the G1 model (downloaded at
  build time, so it starts offline).

```bash
docker compose up --build          # sim + policy, headless (first build takes a while)
docker compose run --rm test       # second terminal: 15 s walk test, speed + latency
docker compose down
```

Options: `POLICY=g1_flat_200m.onnx` (any file in `policies/`) and
`EXTRA_DELAY_MS=40.0` (write it as a decimal), e.g.
`POLICY=g1_flat_200m.onnx EXTRA_DELAY_MS=40.0 docker compose up`.

**CI:** [`walk-test.yml`](.github/workflows/walk-test.yml) builds both images on
every push and runs this walk test twice, with 0 and +40 ms extra delay. It fails
if the robot falls or averages under 0.6 m/s (command 0.8 m/s).

Topics are on the host network, so if ROS 2 is installed on the host you can
drive the robot from there (`ros2 run teleop_twist_keyboard teleop_twist_keyboard`).

## Policy interface

| | |
|---|---|
| Control rate | 50 Hz (sim at 500 Hz) |
| Observation (103) | pelvis linear vel (3), gyro (3), gravity in pelvis frame (3), command [vx, vy, wz] (3), joint pos − default (29), joint vel (29), last action (29), gait phase cos/sin (4) |
| Action (29) | joint position targets: `default_pose + 0.5 * action` |

## Environment versions

Pinned in the notebook: `playground==0.2.0`, `jax==0.9.2`, `mujoco==3.16.0`.
JAX 0.10+ removed `jax.device_put_replicated`, which Brax 0.14.2's PPO still
calls, so training fails with newer JAX.

## Credits

Built on [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
(Apache-2.0); the G1 model comes from the Playground/[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
assets.
