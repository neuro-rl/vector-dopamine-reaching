# Every experiment in this repo

One table, every experiment that has ever fed the paper or been seriously tried,
across `rate-model/`, `spiking-model/`, `nest-model/`. IDs (`R-exp#`/`S-exp#`/`N-exp#`)
match the comment labels in the paper repo's `paper.tex` (`% EXPERIMENT: ...` lines
immediately before the subsection/paragraph/table each one backs) — comment-only,
they don't change anything rendered. For how to actually *run* a given experiment
(commands, produced output paths), see the "Every experiment behind the paper" table
further down this README, and each model directory's own `README.md`.

**Status legend**

- **Live** — currently cited in `paper.tex`, numbers in the paper trace to this script.
- **Live (precursor)** — not itself a cited result, but the paper's own prose narrates
  what it found (its flaw, or its diagnosis) as part of the methods story. Deleting the
  code would leave that narrative pointing at nothing, so it stays.
- **Demo/utility** — not a results-bearing experiment at all, kept for its own sake.
- **Repo-only (not reported)** — was Live; run, and still exists exactly where it was,
  but the paper no longer reports its specific numbers (trimmed to shorten the
  manuscript). Folded into one qualitative sentence, or dropped, in `paper.tex`.

Superseded/abandoned experiments that were removed outright are not listed here;
git history is their record.

## rate-model

| ID | Script | Status | Backs |
|---|---|---|---|
| R-exp1 | `configs/rate_scaling.py` | Live | Scaling sweep, Table `tab:constant-length` (variable-length columns), Figure `fig:rate-scaling` |
| R-exp14 | `configs/poisson_readout.py` | Repo-only (not reported) | Was the "Readout noise" paragraph, cut to shorten the manuscript |
| R-exp15 | `configs/insulation_control.py` | Repo-only (not reported) | Was the "Readout noise" paragraph's corrupted-geometry control, cut alongside R-exp14 |
| R-exp18 | `configs/physics_full_gravity.py` | Live | "Limits, Including the Physics Boundary" |
| R-exp19 | `configs/physics_zero_gravity.py` | Live | "Limits, Including the Physics Boundary" |
| R-exp20 | `configs/physics_no_torque_limit.py` | Live | "Limits, Including the Physics Boundary" |
| — | `configs/so101_kinematic.py` | Demo/utility | Real-SO-101-geometry kinematic demo, not a results-bearing experiment |
| R-exp3 | `configs/r_exp3_direct_controller.py` | Live | Direct controller reference line, Table `tab:constant-length`'s Direct ctrl. column |
| R-exp16 | `configs/r_exp16_model_mismatch.py` | Live (precursor) | The confound (uniform link-length scale) its own flaw discovered, which motivates E8's decomposition; narrated directly in "The Model-Mismatch Decomposition" |
| R-exp6 | `configs/r_exp6_shuffled_credit.py` | Live | Shuffle ablation, Table `tab:shuffle` |
| R-exp7 | `configs/r_exp7_squared_noise_ablation.py` | Live | Table `tab:deterministic` (squared/primary columns); also produces the signed-noise control, no longer individually tabulated (its $\mathbb{E}[\Delta w_k]=0$ fact and near-zero result are now one sentence each in Methods/Results instead) |
| R-exp8 | `configs/r_exp8_action_noise_only.py` | Live | Table `tab:deterministic` (action-noise-only column) |
| R-exp2 | `configs/r_exp2_constant_length.py` | Live | Table `tab:constant-length` (scalar/squared columns, both sweeps) |
| R-exp13 | `configs/r_exp13_gate_factorial.py` | Repo-only (not reported) | Removed from the paper. Script and results kept. |
| R-exp5 | `configs/r_exp5_jacobian_state_decomposition.py` | Live | Model-mismatch decomposition: Table `tab:mismatch-length`, Figure `fig:mismatch-decomposition`, Appendix A Table `tab:direct-comparison` |
| R-exp4 | `configs/r_exp4_proportional_controller_check.py` | Live | Calibrated-controller comparison, Appendix A |
| R-exp21 | `configs/r_exp21_lambda_gate.py` | Live | "Noise Sensitivity of the Squared Rule", a promoted main result (1140 runs: lambda dose-response, coupling/shape controls, sigma robustness) |
| R-exp22 | `configs/r_exp22_deterministic_mismatch.py` | Live | Model-mismatch decomposition's primary-rule rerun paragraph (narrower grid, 3/5 joints) |
| R-exp23 | `configs/r_exp23_shuffled_credit_deterministic.py` | Live | Shuffle ablation's primary-rule rerun paragraph (full joint sweep) |
| R-exp24 | `configs/r_exp24_constant_length_deterministic.py` | Live | Table `tab:constant-length`'s primary-rule columns |
| R-exp25 | `experiments/direct_controller_constant_length.py` | Live | Table `tab:constant-length`'s Direct ctrl. (const.) column; not `run.py`-wired (no training, so no config/smoke-test entry needed), reuses R-exp3's `direct_controller_factory` |
| R-exp9 | `test_reward_split_credit.py` | Repo-only (not reported) | Removed from the paper (3 seeds, no archived output). Scripts kept. No `run.py` wrapper -- console-only output. |
| R-exp10 | `test_model_assisted_credit.py` | Repo-only (not reported) | Removed from the paper (3 seeds, no archived output). Scripts kept. |
| R-exp11 | `test_model_assisted_autobeta.py` | Repo-only (not reported) | Removed from the paper (3 seeds, no archived output). Scripts kept. |
| R-exp12 | `test_model_assisted_autobeta_shared.py` | Repo-only (not reported) | Removed from the paper (3 seeds, no archived output). Scripts kept. |
| R-exp17 | `compute_credit_variance.py` | Repo-only (not reported) | fig:variance removed from the paper |

## spiking-model

| ID | Script | Status | Backs |
|---|---|---|---|
| S-exp1 | `configs/s_exp1_fragility_sweep.py` | Live | Table `tab:spiking-frozen`, spiking fraction-learned |

## nest-model

| ID | Script | Status | Backs |
|---|---|---|---|
| N-exp1 | `experiments/n_exp1_nest_calibrate.py` | Live | "Exploratory Spiking-Network Evaluation", NEST paragraph (calibration grid, training-time tail success) |
| N-exp2 | `frozen_eval.py` | Live | Same paragraph, frozen-evaluation numbers (geometric vs. scalar success, paired test) |
| — | `experiments/nest_gate.py` | Live (precursor) | Diagnostic gate `n_exp1_nest_calibrate.py` was staged behind; not a separately cited result |
| — | `so101_arm.py` / `so101_kinematic.py` | Demo/utility | Kinematic demo, not a results-bearing experiment |

## Totals

19 live (16 `R-exp`, 1 `S-exp`, 2 `N-exp`) + 2 live precursors (R-exp16,
`nest_gate.py`) + 8 repo-only/not-reported (R-exp9-15, R-exp17) + 2 demo/utility
scripts = 31 experiments and utilities currently in the repo. Everything
superseded or abandoned has been removed outright; git history is its record.
