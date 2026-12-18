"""E6 -- Gate factorial: is the settling benefit credit-specific
(essential). Moved from the standalone
r_exp13_gate_factorial.py into the configs/+experiments/+run.py
convention; logic unchanged, see experiments/r_exp13_gate_factorial.py
for the sweep itself and the original script's docstring (preserved
there) for the full rationale. n_episodes=6000 (not 600) -- matches the
settling convention test_gate_joint_sweep_10seed.py already locked in.
"""
KIND = "r_exp13_gate_factorial"

CONFIG = dict(
    n_links=(3, 5, 6),
    seeds=list(range(10)),
    n_episodes=6000,
    sigma=0.4, eta=0.1, baseline_alpha=0.05, action_limit=1.0,
    d_stop=0.5,
)
