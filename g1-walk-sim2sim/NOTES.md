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
