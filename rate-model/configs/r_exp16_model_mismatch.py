"""E2 -- Model-mismatch sweep (essential, "the big
one"). Moved from the standalone r_exp16_model_mismatch.py into the
configs/+experiments/+run.py convention; logic unchanged, see
experiments/r_exp16_model_mismatch.py for the sweep itself and the
original script's docstring (preserved there) for the full rationale,
including the ANGLE_OFFSETS magnitude-choice caveat.
"""
KIND = "r_exp16_model_mismatch"

CONFIG = dict(
    n_links=(3, 5),
    seeds=list(range(10)),
    n_episodes=600,
    sigma=0.4, eta=0.1, baseline_alpha=0.05, action_limit=1.0,
    length_scales=(0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5),
    angle_offsets=(-0.3, -0.1, 0.0, 0.1, 0.3),
)
