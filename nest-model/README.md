# nest-model

A real NEST simulation of the same D1/D2 opponent, dopamine-gated,
three-factor credit rule as `spiking-model/`, built to confirm the
split-signal result survives contact with a standard spiking simulator
NEST, not just the lightweight custom LIF toy. Backs the paper's
Results #3 confirmation paragraph (the "we also ran a full spiking
network in the NEST simulator" paragraph), not the headline
fraction-of-seeds-learned figure -- that is still `spiking-model/`'s,
the only spiking model ever run as a joint-count sweep.

**This is a separate network from the full-scale NEST production model**
that backs our other, already-submitted paper (that codebase lives
outside this repo entirely). `nest_actor.py` was built fresh and
independently here: new parameters, no shared code, no shared trained
result. It is also deliberately smaller and simpler than that production
network (5 neurons per population, no cortex population, no camera), and
it is tested here only at the fixed two-joint task, n_links=2, not swept
across joint counts the way `rate-model/` and `spiking-model/` are. See
`nest_actor.py`'s own docstring and the paper's Methods
(Section "Neuron Model and Its Simplifications" / "Two Models as a
Rising-Realism Ladder") for the full story.

## Structure

- **Library code** (top level): `nest_actor.py` (the actor itself --
  per-joint D1/D2 `iaf_psc_alpha` populations wired through
  `stdp_dopamine_synapse` + a shared `volume_transmitter`, plus an
  EMA-tracked dopaminergic baseline `b`, `update_baseline_ema()`).
  `env.py`, `credit.py`, `arm.py` are copied verbatim from
  `spiking-model/` (same convention `rate-model/`/`spiking-model/`
  already use to stay self-contained, not an import across model
  directories) -- same abstract arm, same task, same
  `joint_error_direction` per-joint geometry signal.

- **`experiments/nest_gate.py`** -- the GATE test: does the actor learn
  at all, at the fixed two-joint task, before trusting it with anything
  further. `run_episode()`/`run_gate()`, cfg-driven.

- **`experiments/n_exp1_nest_calibrate.py`** -- the one bounded, one-round
  calibration pass run after the gate first floored (one-factor-at-a-time
  over `w_init`/STDP `A_plus`/`A_minus`/`reward_scale`, 200 episodes, 1
  calibration seed, scalar credit only), then a confirmation run (10
  seeds both conditions, 600 episodes each) that is this network's
  ground truth for the paper's Result 3 claim. Run directly:

  ```
  python experiments/n_exp1_nest_calibrate.py --checkpoint-dir runs/<run>/checkpoints
  ```

  `--checkpoint-dir` saves every (condition, seed)'s final weights + EMA
  baseline state via `nest_checkpoints.py` (`np.savez`, not pickle), so
  the confirmation run is a reproducible, inspectable record, not a
  thrown-away one.

- **Checkpoints and replay (SO-101 demo only).**
  `experiments/so101_kinematic.py` (the real-SO-101-geometry demo, NOT a
  paper result -- see its own docstring) also saves checkpoints. Reload
  one and render a frozen-policy demo video, with NO retraining (weights
  loaded via `set_weights()`, plasticity frozen via `freeze_plasticity()`
  before the rollout):

  ```
  python make_demo_video.py --checkpoint runs/<run>/checkpoints/vector_seed11.npz --out runs/<run>/videos
  ```

  Renders the real SO-101 arm (`pybullet_render.py`) composited with a
  live D1/D2/DA spike raster per joint (`spike_video.py`).

- **Checkpoints and replay (GATE/confirm task -- the real Result 3 data).**
  `replay_checkpoint.py` is the counterpart for `nest_gate_confirm`
  checkpoints (the abstract 2-joint task `n_exp1_nest_calibrate.py` actually
  trains on, above): same frozen-replay discipline (`set_weights()` +
  `freeze_plasticity()`, no retraining), rendering a plain 2D arm panel
  next to the same D1/D2/DA spike-raster boxes, same layout the SO-101
  demo uses:

  ```
  python replay_checkpoint.py runs/<run>/checkpoints/vector_seed9.npz --video runs/<run>/videos
  ```

  Between these two, every checkpoint this repo produces has a video
  path: `make_demo_video.py` for `so101_kinematic` checkpoints,
  `replay_checkpoint.py` for `nest_gate_confirm` ones.

## What's NOT here (yet)

No `configs/`/`run.py` CLI layer like `rate-model/`/`spiking-model/` --
every run so far (the gate, the calibration grid, the 10-seed
characterization behind the paper's Table, the dead-DA-population fix,
the EMA-baseline fix) was driven by short ad hoc scripts, not a
config-driven sweep. A full joint-count sweep (2-6 joints) in NEST,
matching the other two models' own sweeps, is the next real step, named
as future work in the paper's Conclusions.

`runs/` (once created) would be gitignored, same as the other two model
directories -- generated output, not checked in.
