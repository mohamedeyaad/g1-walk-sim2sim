# Engineering notes

A running log, one entry per run or experiment. Record the reasons for each
decision as well as the results.

## Template

### YYYY-MM-DD · run name

- **Goal:** what this run is testing
- **Changed:** settings / reward weights vs. the previous run
- **Result:** eval.json numbers, reward curve shape, what the video shows
- **Why I think it happened:** which reward terms in metrics.csv moved
- **Next:** what to try because of this

---

## Log

### 2026-12-04 · setup

- Repo created. Training notebook verified end to end on CPU with tiny
  settings (smoke test): training, checkpoint, ONNX export (max error vs JAX
  2e-6), evaluation and video all run.
- Found a version clash: Brax 0.14.2 PPO calls `jax.device_put_replicated`,
  which JAX 0.10+ removed. Pinned `jax==0.9.2`.

### 2026-12-04 · g1_flat_50m

- **Goal:** first GPU run; check the pipeline works and that learning progresses
- **Changed:** nothing; Playground defaults, 50M steps, 8192 envs, Colab T4 (35 min, ~26k steps/s)
- **Result:** alternating gait with foot lift, no fall in the 20 s tracking test.
  vx settles ~0.6 m/s for a 0.8 command (vx_rmse 0.20), body twists ±1 rad/s
  each step (yaw_rmse 0.60), 6/10 falls under pushes
- **Why I think it happened:** undertrained. Eval episode length was still
  rising steeply (47 → 450 steps) and ~93% of training-eval episodes still
  ended in a fall
- **Next:** resume from the 50M checkpoint to 200M before changing any reward

### 2026-12-04 · sim-to-sim of the 50M policy

- **Goal:** check the ONNX export and observation layout by running the policy
  in plain CPU MuJoCo at 50 Hz (no JAX/MJX)
- **Result:** transfers. Same behaviour as in MJX: no fall, 0.57 m/s mean for
  a 0.8 command. Baselines without the policy fall in 0.4 s (motors off) and
  1.2 s (holding the standing pose)
- **Found:**
  - at zero command it keeps stepping (by design: the gait clock never stops)
    but drifts 2.4 m and turns 51° in 20 s
  - 40 ms of action delay → falls after 3 s. Latency is the main
    sim-to-real risk
- **Next:** re-measure both on the 200M policy. If drift stays above ~0.5 m /
  20 s, raise `stand_still` or freeze the gait clock at zero command. Latency
  fix: train with randomized action delay

### 2026-12-04 · g1_flat_200m

- **Goal:** finish training to Playground's tuned budget before changing any reward
- **Changed:** nothing in the task; resumed from the last 50M checkpoint
  (52.9M) for 152.5M more steps → 205M total. Moved from Colab (free GPU quota
  ran out) to Kaggle 2×T4: 56 min, ~45k steps/s
- **Result (MJX eval):** vx_rmse 0.20 → 0.07, yaw_rmse 0.60 → 0.36,
  push falls 6/10 → 1/10
- **Result (sim-to-sim):** 0.80 m/s mean for a 0.8 command; zero-command drift
  2.4 m → 0.03 m. Survives 20 ms action delay, still falls at 40 ms (5.0 s) and
  60 ms (2.8 s)
- **Why I think it happened:** the 50M flaws (speed bias, yaw wobble, drift)
  were undertraining, as expected; no reward change needed for them. The
  training curve flattens from ~130M (eval episode length ~770 of 1000,
  reward ~15), so more steps alone won't buy much
- **Next:** latency is the remaining sim-to-real gap → train with randomized
  action delay (0–40 ms) and compare against this run with the same tests

#### Setup lessons
- Kaggle mounts datasets at `/kaggle/input/datasets/<user>/<name>/`; the notebook now
  finds checkpoints with a glob instead of a hard-coded path
- Free Colab GPU quota is unpublished and ran out after one ~1 h session;
  Kaggle gives a fixed ~30 GPU-h/week

### 2026-12-05 · action-delay randomization (code)

- Added `ACTION_DELAY_MAX` to the notebook: a `DelayedJoystick` env that keeps
  a short action buffer and applies each action 0..N control ticks late
  (delay sampled per environment). Verified: with a fixed 2-tick delay the
  motors receive the action from 2 steps earlier; random delays are evenly
  spread over 0/20/40 ms
- Eval now also runs a latency sweep (0/20/40/60 ms) → `eval.json`
- Changed `sim2sim/run_g1_onnx.py --action-delay` so the policy observes the
  action actually applied, matching the training env. Re-measured the latency
  rows of the README table with this (same conclusion: 200M survives 20 ms,
  falls at 40 ms after 4.4 s)
- **Planned run:** fine-tune from 200M with `ACTION_DELAY_MAX = 2`, 100M steps;
  success = no fall at 40 ms in sim-to-sim without losing tracking at 0 ms

### 2026-12-05 · g1_flat_200m_delay40

- **Goal:** make the policy survive realistic actuation latency (200M falls at 40 ms)
- **Changed:** fine-tuned the 200M policy for 100M steps with
  `ACTION_DELAY_MAX = 2` (random 0/20/40 ms delay per environment). Kaggle 2×T4, 35 min
- **Result (sim-to-sim):** no falls at 20, 40 **and 60 ms** (60 ms is outside
  the trained range). Yaw wobble at 0 ms halved (0.30 → 0.14). Zero-command
  drift still ~0.04 m
- **Cost:** walks slower than commanded, 0.70 m/s for 0.8 at every delay
  (200M: 0.80). MJX eval: vx_rmse 0.07 → 0.16, push falls 1/10 → 3/10
- **Why I think it happened:** with uncertain delay, fast and aggressive steps
  are risky, so the policy trades speed for stability. The training curve is
  noisy and flat after ~50M (eval episode length 650–730), so more steps of
  the same setup probably won't recover the speed
- **Caveat:** one seed
- **Next:**
  - 2 more seeds to confirm
  - try to recover tracking: narrower delay range (0–20 ms), or keep 0–40 ms
    and raise the `tracking_lin_vel` weight
  - check push robustness in sim-to-sim too (add a push test to the script)

### 2026-12-08 · delay randomization, seeds 1 and 2

- **Goal:** check the seed-0 latency result isn't luck
- **Changed:** only `SEED` (1, 2). Same 200M checkpoint, same settings
- **Result:** all 3 seeds survive 20/40/60 ms in sim-to-sim and in the MJX
  latency sweep; zero-command drift 0.04 m in all. Speed at no delay
  0.70 / 0.73 / 0.75 m/s. MJX push falls 3 / 2 / 1 of 10
- **Correction:** seed 0's halved yaw wobble (0.14) didn't repeat: seeds 1–2
  are at 0.31, same as the 200M policy. Dropped that claim
- **Takeaway:** "delay randomization removes the latency falls" holds across
  seeds; the speed cost is 6–12%, not a fixed 12%

### 2026-12-08 · ROS 2 controller (roadmap step 5)

- **Goal:** run the policy the way a robot would: a controller node talking to
  a "driver" over ROS 2 topics, commanded with `/cmd_vel`
- **Built:** `ros2_ws/src/g1_policy_ros` with `policy_node` (ONNX, 50 Hz, no
  simulator dependency), `sim_node` (MuJoCo in real time, publishes
  joint states / IMU / odometry at 200 Hz, measures sensor→motor latency,
  optional extra delay, reset service), a launch file and `drive_test`
- **Design choices:**
  - two nodes so the sim can be swapped for a real driver without touching the policy
  - policy observation uses the IMU orientation for gravity and the odometry
    twist (body frame) for velocity — on hardware these come from the IMU and
    a state estimator
  - commands carry the stamp of the sensor message they were computed from, so
    the sim can measure the full loop latency
  - safety timeouts: no `/cmd_vel` for 0.5 s → stand still; no joint command
    for 0.1 s → sim holds the default pose
- **Result (tested headless, ROS 2 Jazzy):** 200M walks at 0.80 m/s through
  ROS with ~5 ms loop latency. With 40 ms extra delay (~45 ms measured) it
  falls; the delay-trained policy walks at 0.71 m/s
- **Bugs hit:**
  - node-specific YAML parameters override launch arguments, so `policy_path`,
    `viewer` and `extra_delay_ms` are launch-only
  - `import mujoco.viewer` inside a method made `mujoco` a local name
- **Not tested here:** the MuJoCo viewer window (no display in my test setup)

### 2026-12-08 · ROS 2 on my laptop (WSL2, viewer on)

- First run: robot fell at t=1.5 s. Cause: sim clock started before the viewer
  window opened, then the sim fast-forwarded the missed time with no new
  commands (a huge effective delay). Fixed: start the clock after the viewer,
  skip stalls >20 ms instead of fast-forwarding, redraw the viewer at 60 Hz
- After the fix (delay-trained policy, `drive_test`): no fall, 0.72 m/s
  (RMSE 0.09); loop latency mean ~10 ms (was ~17 ms), p95 ~30 ms, 3–4 timing
  stalls >20 ms per second
- Setup lesson: apt `colcon` builds nodes for the system Python; use a venv
  with `--system-site-packages` and `python -m colcon build`
- Viewer off on the same laptop: mean 4.9 ms, p95 5.0 ms, max 5.2 ms, so the
  viewer (drawn in the sim process) causes all the jitter, not WSL
- 200M (no delay training) with viewer on: also walks, 0.82 m/s (RMSE 0.05).
  Caveat: sim_node skips stalls >20 ms without simulating them, so the robot
  doesn't feel the worst hiccups; a real robot would
- Next: visualization in a separate node subscribing to the state topics

## 2026-12-08 – Docker
- One Dockerfile, two targets: `policy` (ROS 2 + onnxruntime, what a robot computer
  needs) and `sim` (adds MuJoCo + Playground; menagerie downloaded at build time).
  Same venv-with-system-site-packages setup as the README, so colcon builds the
  nodes for the venv Python.
- compose: `network_mode: host` + `ipc: host` (Fast DDS shared memory between
  containers). viewer off. `test` service (profile) runs drive_test.
- Tried a separate viewer node earlier today, reverted: kept the viewer in sim_node,
  measure latency with `viewer:=false`.
- Container commands checked outside Docker (same ros2 run lines): 0.71 m/s.
  Image build not possible here (no Docker Hub access); built on the laptop (WSL2):
  delay40 walks 0.70 m/s, latency mean 5.9 ms, p95 5.0 ms, max 775 ms (startup only).

## 2026-12-08 – CI walk test
- GitHub Actions: build images, `docker compose up -d`, wait for sim + policy,
  `docker compose run --rm test`. Matrix: extra delay 0 and 40 ms (delay40 policy).
  Fails on a fall or vx mean < 0.6 m/s. Result line goes to the job summary.
- Pass/fail parsing checked locally on real outputs (pass, fall, slow, no data).
  First run on GitHub runners not seen yet.
