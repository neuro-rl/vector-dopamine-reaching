"""E14 -- deterministic-rule scaling, constant and variable arm length.
See experiments/r_exp24_constant_length_deterministic.py. Same protocol
as configs/r_exp2_constant_length.py (n_links, seeds, n_episodes,
eta, action_limit, total_length copied verbatim); sigma/baseline_alpha
dropped since the deterministic update uses neither.
"""
KIND = "r_exp24_constant_length_deterministic"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    eta=0.1, action_limit=1.0,
    total_length=2.0,
)
