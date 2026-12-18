"""E4b -- completes E4's third ablation variant, reviewer-flagged as
missing a full joint-count grid. Moved from the standalone
r_exp8_action_noise_only.py into the configs/+experiments/+run.py
convention; same constants as r_exp7_squared_noise_ablation.py
(duplicated here, not imported, per the config convention that all
hyperparameters live in the config file), see
experiments/r_exp8_action_noise_only.py for the sweep itself and
the original script's docstring (preserved there) for the full
rationale.
"""
KIND = "r_exp8_action_noise_only"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    checkpoints=(100, 200, 300, 400, 500, 600),
    sigma=0.4, eta=0.1, action_limit=1.0,
)
