"""E13 -- deterministic-rule shuffle ablation.
See experiments/r_exp23_shuffled_credit_deterministic.py. Same
protocol as configs/r_exp6_shuffled_credit.py (n_links, seeds,
n_episodes, eta, action_limit copied verbatim); sigma/baseline_alpha
dropped since the deterministic update uses neither.
"""
KIND = "r_exp23_shuffled_credit_deterministic"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    eta=0.1, action_limit=1.0,
)
