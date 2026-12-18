# Mechanism-data scripts

`s_exp2_compute_mechanism_data.py` (S-exp2) computed the raw data behind
two F-I-curve/biological-time figures -- not cited in the paper (see
`EXPERIMENTS.md`), and since deleted (recoverable from git history if
ever needed again). The `data/fi_curve.csv` and `data/biotime_vs_steps.csv`
files below are leftover output, kept but no longer regenerated as part
of the live figure pipeline.

- `data/fi_curve.csv` -- a single neuron's output firing rate versus
  input drive, using the exact parameters the real network trains
  with (`train_continuous.py`'s own defaults), not separately chosen
  ones.
- `data/biotime_vs_steps.csv` -- simulated biological time versus arm
  control step (exact and linear by construction: each control step is
  one `T * dt` ms simulation window).
