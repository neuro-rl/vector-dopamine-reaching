"""E5 -- Constant-total-length scaling: remove the confound (essential).
Moved from the standalone r_exp2_constant_length.py
into the configs/+experiments/+run.py convention; logic unchanged, see
experiments/r_exp2_constant_length.py for the sweep itself and the
original script's docstring (preserved there) for the full rationale.
This is one of the two confirmatory families (with E3) behind the
paper's statistical tables, and feeds Figure 2's constant-length series.
"""
KIND = "r_exp2_constant_length"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    sigma=0.4, eta=0.1, baseline_alpha=0.05,
    total_length=2.0,  # anchored to n_links=2 * link_length=1.0, the original sweep's n=2 case
)
