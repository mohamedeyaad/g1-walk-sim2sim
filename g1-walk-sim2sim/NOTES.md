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
