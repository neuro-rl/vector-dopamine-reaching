# vector-dopamine-reaching

Code behind the paper **"A Model-Dependence Trade in Per-Joint Credit for
Multi-Joint Reaching."**

**Borislav Markov** — [ORCID 0009-0001-9785-367X](https://orcid.org/0009-0001-9785-367X)
Institute of Information and Communication Technologies, Bulgarian Academy of
Sciences, Sofia, Bulgaria — borisslav.markov@iict.bas.bg

Archived version used for the paper: https://doi.org/10.5281/zenodo.25384952

## What this is about

A simulated arm with two to six joints has to reach a target. The question is
how to turn one scalar reward (hit or miss) into a learning signal for each
joint separately. One option is to give every joint the same scalar reward and
let it sort itself out. The other is to use the arm's own geometry (its
Jacobian) to split the reward into a direction for each joint — a richer
signal, but one that depends on the model of the arm being right.

This repo compares scalar reward learning against two geometry-derived credit
rules (a deterministic one and a squared-noise one), and against a direct
Jacobian-transpose controller with no learning at all, across a 2-to-6-joint
planar reach. The same question is then asked again in a network of spiking
neurons with a dopamine-gated D1/D2 opponent learning rule, and once more in a
real NEST simulation, to see whether the result survives contact with spikes.

<p align="center">
  <img src="docs/images/so101_arm_reach.png" width="420" alt="SO-101 arm reaching a target">
  <img src="docs/images/spiking_arm_raster.png" width="420" alt="Spiking policy reaching in 2D, with D1/D2 spike rasters per joint">
</p>
<p align="center">
  <em>Left: the real SO-101 arm geometry reaching for a target (rate policy,
  physics-engine rollout). Right: the spiking (LIF) policy reaching in 2D — the
  star is the target, the right-hand panels are that episode's D1/D2 spikes
  for each joint.</em>
</p>

## What's here

- **rate-model/** — fast, non-spiking rate policy. Backs the paper's scaling
  results (Section 4.1) and the model-mismatch decomposition, plus a
  real-SO-101-geometry kinematic demo (see `assets/` below). Config-driven:
  `configs/` + `run.py` + `runs/` — see `rate-model/README.md` for the exact
  structure and how to run each experiment.

- **spiking-model/** — lightweight spiking (LIF) D1/D2-opponent dopamine-gated
  policy (no critic, no learned value function — see the paper's Methods for
  why that's deliberate). This is the spiking network described in the
  Methods architecture figure and behind the spiking fraction-learned result
  (Section 4's exploratory spiking evaluation) — the only spiking model run
  as a full joint-count sweep. Same `configs/` + `run.py` structure as
  `rate-model/` — see `spiking-model/README.md`.

- **nest-model/** — a real NEST simulation of the same D1/D2 opponent credit
  rule, built independently (its own parameters, no shared code or trained
  result) to confirm the result survives contact with a standard spiking
  simulator. Tested at the fixed two-joint task only, reported as a single
  confirmation paragraph, not a headline figure — see `nest-model/README.md`.

- **assets/** — the real SO-101 arm's URDF (`so101_new_calib.urdf`) and mesh
  files, used by `rate-model/so101_arm.py`'s `SO101PlanarArm` for
  real-geometry kinematics (forward kinematics + Jacobian). **These files are
  third-party, not ours** — see `assets/NOTICE.md` for their actual upstream
  source and license (Apache 2.0, full text included alongside).

- **[EXPERIMENTS.md](EXPERIMENTS.md)** — one table, every experiment across
  all three models: which are live and cited in the paper, which are
  superseded precursors kept for the narrative, which were archived, and
  which were deleted outright. Start there for "does this script still
  matter"; the table below is for "how do I run the ones that do."

## Running the experiments behind each paper result

All commands run from inside the named model directory, in the `snn310`
micromamba env (`micromamba run -n snn310 python ...`, omitted below for
brevity). Config-driven experiments (`run.py --config ...`) write a fresh
timestamped `runs/<YYYYMMDD-HHMMSS>_<config-stem>/` directory every time
they're run — the timestamps below point at the runs actually behind the
numbers currently in the paper; rerunning produces a new timestamp with
(seed-for-seed) the same numbers on the exact environment below, except where
noted — see "Reproducibility" for what that qualification means and why.

| Paper result | Command | Produced output | Notes |
|---|---|---|---|
| Table `tab:constant-length` — scaling with joint count, variable and constant arm length | `cd rate-model && python run.py --config configs/rate_scaling.py` (scalar/squared, variable length), `configs/r_exp2_constant_length.py` (scalar/squared, constant length), `configs/r_exp24_constant_length_deterministic.py` (deterministic rule), `configs/r_exp3_direct_controller.py` and `experiments/direct_controller_constant_length.py` (direct-controller reference lines) | `runs/<ts>_<config-stem>/result.json` | 2–6 joints × 10 seeds, 600 episodes, frozen (greedy, noise-off) rollout. One cell (constant length, 6 joints, squared rule) is not bit-reproducible run to run — a frozen copy of the original run is kept at `runs/20261203-100300_r_exp2_constant_length_frozen_paper_source/` so that cell stays traceable. |
| Model-mismatch decomposition (Section 4.2, Table `tab:mismatch-length`, Figure `fig:mismatch-decomposition`, Appendix Table `tab:direct-comparison`) | `cd rate-model && python run.py --config configs/r_exp5_jacobian_state_decomposition.py` | `runs/<ts>_r_exp5.../result.json` (`results.part_a/b0/b/c`) | Decomposes model error into Jacobian error and Cartesian state-estimation error, for both learned policies and direct controllers. |
| Same decomposition, deterministic (primary) rule | `cd rate-model && python run.py --config configs/r_exp22_deterministic_mismatch.py` | `runs/<ts>_r_exp22.../result.json` | Narrower grid (3/5 joints, 30 seeds) repeating E8's protocol for the deterministic rule. |
| Appendix calibrated-controller comparison | `cd rate-model && python run.py --config configs/r_exp4_proportional_controller_check.py` | `runs/<ts>_r_exp4.../result.json` | A better-tuned proportional controller, to check the direct-control baseline isn't just undertuned. |
| Table `tab:shuffle` — shuffle ablation | `cd rate-model && python run.py --config configs/r_exp6_shuffled_credit.py` (squared rule), `configs/r_exp23_shuffled_credit_deterministic.py` (deterministic rule) | `runs/<ts>_r_exp6.../result.json`, `runs/<ts>_r_exp23.../result.json` | Each joint's credit is shuffled across joints; confirms correct per-joint routing matters, not just having *some* geometric signal. |
| Table `tab:deterministic`, Figure `fig:lambda-gate`, Table `tab:lambda-spread` — noise sensitivity of the squared rule | `cd rate-model && python run.py --config configs/r_exp7_squared_noise_ablation.py` (squared/deterministic/signed-noise variants), `configs/r_exp8_action_noise_only.py` (action-noise-only variant), `configs/r_exp21_lambda_gate.py` (dose-response sweep, 1140 runs) | `runs/<ts>_<config-stem>/result.json` | Isolates whether the squared rule's extra noise comes from the action or from the credit update itself. |
| Table `tab:spiking-frozen` — spiking fraction-learned | `cd spiking-model && python run.py --config configs/s_exp1_fragility_sweep.py` | `runs/<ts>_fragility_sweep/{result.json,checkpoints/}` | 2–6 joints × scalar/geometric × 10 seeds, 600 episodes, frozen eval. |
| NEST confirmation paragraph (exploratory spiking evaluation) | `cd nest-model && python experiments/n_exp1_nest_calibrate.py --checkpoint-dir runs/<ts>_nest_gate_confirm/checkpoints 2>&1 \| tee runs/<ts>_nest_gate_confirm/out.log` | `runs/<ts>_nest_gate_confirm/{out.log,checkpoints/}` | No `run.py` wrapper in this model dir. 10 seeds, fixed two-joint task, 600 episodes. Reports training-time peak vs. tail, **not** a frozen rollout — see the paper's own caveat in Section 4. |
| Discussion, "Limitations and Physical Dynamics" (prose only, no table) | `cd rate-model && python run.py --config configs/physics_full_gravity.py`, `physics_zero_gravity.py`, `physics_no_torque_limit.py` | `runs/<ts>_physics_*/result.json` | Real PyBullet physics (mass, inertia, gravity), real SO-101 geometry and torque limit; isolates gravity's and torque's contribution. |

A few other experiments (a signed-noise control, an early sigma-sweep, some
model-assisted-credit variants) were run but didn't make it into the final
paper, and are kept in the repo as-is; see
**[EXPERIMENTS.md](EXPERIMENTS.md)** for the complete map of every script,
live or not.

## Regenerating the paper's figure data

This repo only computes/extracts; the (private) paper repo only plots, from
CSVs copied over verbatim — see that repo's `paper/figures/README.md` for the
plotting side.

| Paper figure/table | Regenerate the CSV from this repo | Copy to paper repo's `paper/figures/data/` |
|---|---|---|
| `fig:mismatch-decomposition` | from the repo root: `python paper/figures/gather_from_runs.py` (reads `MISMATCH_DECOMP_RUN`) | `mismatch_decomposition.csv` |
| `fig:lambda-gate` / `tab:lambda-spread` | `cd rate-model && python gather_lambda_gate_figure_data.py` | written directly to the paper repo's `data/` — no copy step |
| `tab:spiking-frozen` | `python paper/figures/gather_from_runs.py` (reads `RUN_DIRS["fragility_sweep"]`) | `spiking_fraction.csv` |

`gather_from_runs.py`'s `RUN_DIRS` dict (top of the file) says which run
directory backs each figure — point an entry at a fresh run's directory, then
re-run the command to refresh the CSV. After copying, diff the new CSV against
its previous committed version before trusting the paper's prose still matches
it.

## Statistical tests: exact vs. Monte Carlo

Every paired comparison in `rate-model`'s `stats_*.py` scripts is a permutation
test on the Wilcoxon signed-rank statistic (Pratt's method for zeros/ties), not
scipy's normal-approximation `wilcoxon` — but which ones fully enumerate the
sign-flip permutations (exact) versus estimate the p-value from a large random
sample of them (Monte Carlo) depends on the sample size:

- **Exact** (10 seeds, 2¹⁰ = 1024 enumerated) — `paired_exact_test` in
  `stats_r_exp5_r_exp6_r_exp2.py`, used by that script, `stats_r_exp4_check.py`,
  `stats_r_exp23_r_exp24_phase4.py`, and `stats_pratt_fix.py`.
- **Exact** (30 seeds, dynamic-programming convolution over the bounded
  doubled-rank sum, not brute-force enumeration — 2³⁰ would be infeasible) —
  `exact_signed_rank_test` in `stats_r_exp21_lambda_gate.py`, used for the
  one-sample lambda-trend test (the paper's "exact one-sample Wilcoxon").
- **Monte Carlo** (30 seeds, 100,000 random sign-flip draws) — `paired_test_mc`
  in `stats_r_exp21_lambda_gate.py`, also used by
  `stats_r_exp22_deterministic_mismatch.py`'s pointwise squared-vs-deterministic
  comparisons. Full enumeration at n=30 isn't attempted for this one (the
  dynamic-programming trick above only applies to the one-sample case).

## Environment

Every number in the paper traces to a run under the `snn310` micromamba
environment, exported in full at [`environment.yml`](environment.yml). The
versions that matter most for reproducing a specific result:

| Package | Version |
|---|---|
| Python | 3.12.13 |
| NumPy | 2.5.1 |
| SciPy | 1.18.1 |
| NEST | 3.10.0 |
| PyBullet | 3.2.7 |

`micromamba env create -n snn310 -f environment.yml` recreates it. See
"Reproducibility" below for what changes, and what doesn't, if you train on a
different environment instead.

## Reproducibility

Every seed-for-seed / bit-identical claim in this README and in
[EXPERIMENTS.md](EXPERIMENTS.md) holds on the exact environment above
(`environment.yml`) — that is what "reproduces" means throughout both files.
Fresh training on different library versions (a different NumPy, SciPy, or
PyBullet release) can change the outcome of individual seeds, because training
itself is sensitive to floating-point rounding — the one already-documented
example is the `constant_length, n_links=6, variant=vector` cell (E5 above),
which is not bit-reproducible even on this exact environment, let alone a
different one. The archived result files under each model's `runs/` (and the
derived `stats_*/result.json` / CSV files built from them) are the actual
source of every number printed in the paper — not a fresh retraining run, on
this environment or any other.

## License

MIT — see `LICENSE`. The SO-101 arm assets under `assets/` are third-party
(Apache 2.0) — see `assets/NOTICE.md`.
