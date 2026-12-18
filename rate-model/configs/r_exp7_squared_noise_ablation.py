"""E4 -- Squared-noise ablation: what is the rate model actually doing
(essential). Moved from the standalone
r_exp7_squared_noise_ablation.py into the configs/+experiments/+
run.py convention; logic unchanged, see
experiments/r_exp7_squared_noise_ablation.py for the sweep itself
and the original script's docstring (preserved there) for the full
rationale. E4b (configs/r_exp8_action_noise_only.py) adds the one
variant this config does not cover.
"""
KIND = "r_exp7_squared_noise_ablation"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    checkpoints=(100, 200, 300, 400, 500, 600),
    sigma=0.4, eta=0.1, action_limit=1.0,
)
