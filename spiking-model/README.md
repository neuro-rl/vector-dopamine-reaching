# spiking-model

Lightweight spiking (LIF) D1/D2-opponent dopamine-gated policy -- no
critic, no learned value function anywhere, a deliberate choice (see the
paper's Methods). This is the
"spiking network" the paper means in Methods/Figure 1/Figure 5 and
Results #3 (fraction of seeds learned vs joint count) — the only spiking
model ever run as a joint-count sweep (see this repo's top-level
README on why that's this, not `model/`).

Structure (same shape as `rate-model/`, see its own README):

- **Library code** (top level): `arm.py`, `env.py`, `lif_actor.py`,
  `credit.py`, `train_continuous.py`, `checkpoints.py` (save/load a
  trained actor's weights).

  Within each 50 ms control window (`lif_actor.py`'s `simulate_window`),
  membrane potential and the pre/post STDP traces start at zero every
  window -- they do not carry state from the previous window. The
  eligibility trace `c` is different: it's accumulated across the whole
  episode in `train_continuous.py`'s `run_episode` (`c = c * step_decay +
  elig_window`), decaying once per window, not once per 1 ms bin. This is
  a model choice (not an oversight), and it's the one that was run for
  every result in the paper.
- **`configs/s_exp1_fragility_sweep.py`** — the one config, all hyperparameters.
- **`experiments/s_exp1_fragility_sweep.py`** — the sweep logic, takes a `cfg`
  dict, returns a results dict.
- **`run.py`** — the CLI:

  ```
  python run.py --config configs/s_exp1_fragility_sweep.py
  python run.py --config configs/s_exp1_fragility_sweep.py --smoke   # sanity check only
  ```

- **Checkpoints and replay.** Every trained (variant, n_links, seed) cell
  saves its actor's weights (`w` + the fixed D1/D2 `pref` sign array) to
  `runs/<run>/checkpoints/<variant>_n<links>_seed<N>.npz` via
  `checkpoints.py` (`np.savez`, not pickle). Reload one and run a frozen
  evaluation and/or render a demo video from it, with NO retraining (no
  `apply_update` call anywhere on this path):

  ```
  python replay_checkpoint.py runs/<run>/checkpoints/vector_n2_seed0.npz --eval
  python replay_checkpoint.py runs/<run>/checkpoints/vector_n2_seed0.npz --video out/
  ```

  By default `--eval` uses the checkpoint's own seed (`meta["seed"]`), the
  same seed `frozen_eval` used when the checkpoint was first written, so a
  plain `--eval` reproduces the checkpoint's own recorded `frozen_succ`.
  Pass `--eval-seed <N>` to evaluate under a different, independent seed
  instead.

  `--video` currently only works for `fragility_sweep` (abstract-arm)
  checkpoints -- `so101_kinematic_spiking` checkpoints support `--eval`
  only for now, since no PyBullet+spike-raster video compositor exists
  here yet (see `nest-model/spike_video.py` for the pattern to port if
  that's ever needed).

- **`scripts/`** — direct-computation diagnostics, not experiments (see
  its own README). `s_exp2_compute_mechanism_data.py` (F-I curve and
  biological-time-vs-step figure data) is no longer cited in the paper
  and has been deleted (recoverable from git history).

`runs/` is gitignored — it's generated output, not checked in.
