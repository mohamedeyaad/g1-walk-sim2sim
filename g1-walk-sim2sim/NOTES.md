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
