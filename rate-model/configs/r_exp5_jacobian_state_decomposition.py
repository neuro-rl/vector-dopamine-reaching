"""Revision round, Step 1 -- Jacobian/state mismatch decomposition
("the experiment that matters"). Moved from the
standalone r_exp5_jacobian_state_decomposition.py into the
configs/+experiments/+run.py convention; logic unchanged, see
experiments/r_exp5_jacobian_state_decomposition.py for the sweep
itself (parts A/B0/B/C) and the original script's docstring (preserved
there) for the full rationale, including the analytical proof that a
uniform link-length scale cancels in jac_only.
"""
KIND = "r_exp5_jacobian_state_decomposition"

CONFIG = dict(
    n_links=(3, 5),
    n_links_part_c=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    n_eval_episodes=150,
    sigma=0.4, eta=0.1, baseline_alpha=0.05, action_limit=1.0,
    radii=(0.05, 0.15, 0.30),
    nonuniform_severities=(0.01, 0.02, 0.05, 0.10, 0.25, 0.50),
    angle_offsets=(0.01, 0.02, 0.05, 0.1, 0.3),
    uniform_scales=(0.5, 0.75, 0.9, 1.1, 1.25, 1.5),  # E2's own grid, sanity check only
    n_samples_part_b0=2000,
)
