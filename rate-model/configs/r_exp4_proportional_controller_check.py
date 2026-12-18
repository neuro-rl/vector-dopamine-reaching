"""Revision round, Step 2 -- robustness check on the central reason-to-
learn claim ("one optional control, run it, it
protects the central claim"). Moved from the standalone
r_exp4_proportional_controller_check.py into the configs/+
experiments/+run.py convention; logic unchanged, see
experiments/r_exp4_proportional_controller_check.py for the sweep
itself (reuses E8's build_rows/make_row_arms/rich_measure) and the
original script's docstring (preserved there) for the full rationale.
Grid values duplicated from r_exp5_jacobian_state_decomposition.py's
own config, not imported, per the config convention.
"""
KIND = "r_exp4_proportional_controller_check"

CONFIG = dict(
    n_links=(3, 5),
    seeds=list(range(10)),
    n_eval_episodes=150,
    action_limit=1.0,
    radii=(0.05, 0.15, 0.30),
    nonuniform_severities=(0.01, 0.02, 0.05, 0.10, 0.25, 0.50),
    angle_offsets=(0.01, 0.02, 0.05, 0.1, 0.3),
    k_grid=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0),
    calib_seeds=list(range(10)),  # same seeds as the main grid -- no held-out set needed,
                                   # since calibration only ever looks at the EXACT condition
)
