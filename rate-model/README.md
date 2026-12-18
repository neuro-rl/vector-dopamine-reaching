# rate-model

Fast, non-spiking rate policy. Backs the paper's Results #1 (rate-policy
scaling with joint count) and #2 (Poisson readout robustness), plus the
real-SO-101-geometry kinematic demo and the zero-gravity physics check.

Structure (a small `experiments/{configs,runs}` + `run.py` pattern):

- **Library code** (top level, shared by everything below): `env.py`,
  `arm.py` (abstract planar arm), `policy.py`, `credit.py`, `train.py`,
  `env_pybullet.py` (real PyBullet physics, gravity is a parameter),
  `env_so101_kinematic.py` (pure-numpy real-geometry kinematics, no
  physics at all), `so101_arm.py` + `urdf_kin.py` (the real SO-101
  kinematics both of those build on), `pybullet_render.py` (video for
  the no-physics kinematic env), `checkpoints.py` (save/load trained
  weights).
- **`configs/`** — one file per experiment, a plain `CONFIG` dict +
  `KIND` string. All hyperparameters live here, not in code.
- **`experiments/`** — one function per `KIND`, the actual sweep logic.
  Takes a `cfg` dict, returns a results dict. Never hardcodes
  hyperparameters itself.
- **`run.py`** — the CLI. Loads a config, dispatches to the matching
  `experiments/` function, writes `runs/<timestamp>_<config-name>/{out.log,result.json}`
  (plus `video/` where the config renders one, `checkpoints/` for
  `so101_kinematic` and `physics_training` runs). Run from inside this
  directory:

  ```
  python run.py --config configs/rate_scaling.py
  python run.py --config configs/so101_kinematic.py --smoke   # sanity check only, not a result
  python run.py --config configs/physics_zero_gravity.py      # real PyBullet physics, gravity=0, real torque
  python run.py --config configs/physics_full_gravity.py      # same code, gravity=-9.81 -- the original diagnostic
  ```

- **Checkpoints and replay.** `so101_kinematic` and `physics_training`
  runs save every trained seed's weights to `runs/<run>/checkpoints/
  <condition>_seed<N>.npz` (via `checkpoints.py`, `np.savez` not pickle —
  no arbitrary code execution on load). Each checkpoint is self-contained
  (weights + every env parameter used to produce it, including the
  target pool for `physics_training`), so it can be reloaded and reused
  without the original run's config, and with NO retraining:

  ```
  python replay_checkpoint.py runs/<run>/checkpoints/vector_seed0.npz --eval
  python replay_checkpoint.py runs/<run>/checkpoints/vector_seed0.npz --video out/
  ```

`runs/` is gitignored — it's generated output, not checked in.
