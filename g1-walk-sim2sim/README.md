# g1-walk-sim2sim

Train a walking policy for the Unitree G1 humanoid in MuJoCo (MJX + Brax PPO),
then take it through the steps a real deployment needs: export, sim-to-sim
transfer at a fixed control rate, ROS 2 integration, robustness testing and a
one-command Docker setup.

> 🚧 Work in progress. Results below are filled in as each stage is done.

<!-- Replace with a GIF from notebooks/01 → walk.mp4 -->
<!-- ![G1 walking](media/walk.gif) -->

## Roadmap

- [ ] **1. Train** – velocity-tracking (joystick) policy in MuJoCo Playground on a Colab GPU
- [ ] **2. Export** – policy → ONNX, checked against the JAX policy
- [ ] **3. Sim-to-sim** – run the ONNX policy in plain CPU MuJoCo at 50 Hz
- [ ] **4. Stress test** – add action latency, sensor noise and pushes; measure what breaks
- [ ] **5. ROS 2** – policy as a ROS 2 node / ros2_control controller, commanded via `cmd_vel`
- [ ] **6. Docker** – `docker compose up` launches sim + policy

## Quick start: training

Open [`notebooks/01_train_g1_joystick.ipynb`](notebooks/01_train_g1_joystick.ipynb)
in Google Colab with a GPU runtime and run all cells.

| Setting | Default | Notes |
|---|---|---|
| `ENV_NAME` | `G1JoystickFlatTerrain` | `G1JoystickRoughTerrain` once flat works |
| `NUM_TIMESTEPS` | 200M (Playground default) | `50_000_000` for a quick first look |
| `NUM_ENVS` | 8192 | drop to 4096 on out-of-memory |
| `SAVE_TO_DRIVE` | off | turn on for long runs so a disconnect doesn't lose them |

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

Copy `g1_policy.onnx` into [`policies/`](policies/) and log the run in
[`NOTES.md`](NOTES.md).

## Results

| Run | Steps | Train time | vx RMSE @ 0.8 m/s | Yaw-rate RMSE | Falls / 10 pushed episodes |
|---|---|---|---|---|---|
| – | – | – | – | – | – |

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
