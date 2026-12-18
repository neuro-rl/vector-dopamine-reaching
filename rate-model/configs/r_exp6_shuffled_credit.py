"""E3 -- Shuffled-credit ablation: is the routing real (essential).
Moved from the standalone r_exp6_shuffled_credit.py
into the configs/+experiments/+run.py convention; logic unchanged, see
experiments/r_exp6_shuffled_credit.py for the sweep itself and the
original script's docstring (preserved there) for the full rationale.
"""
KIND = "r_exp6_shuffled_credit"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    sigma=0.4, eta=0.1, baseline_alpha=0.05, action_limit=1.0,
)
