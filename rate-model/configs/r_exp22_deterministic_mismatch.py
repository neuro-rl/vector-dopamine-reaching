"""E12 -- deterministic vs squared rule, model-mismatch decomposition.
See experiments/r_exp22_deterministic_mismatch.py for the full
rationale and scope. sigma/eta/action_limit/radii are copied verbatim
from configs/r_exp5_jacobian_state_decomposition.py (same arm
geometry, training budget, and eval protocol); nonuniform_severities
and angle_offsets are a smaller, targeted list (not E8's full
exploratory grid), and seeds is 30 (E8's own archived run used 10).
"""
KIND = "r_exp22_deterministic_mismatch"

CONFIG = dict(
    n_links=(3, 5),
    seeds=list(range(30)),
    n_episodes=600,
    n_eval_episodes=150,
    sigma=0.4, eta=0.1, action_limit=1.0,
    radii=(0.05, 0.15, 0.30),
    nonuniform_severities=(0.01, 0.10, 0.50),
    angle_offsets=(0.0, 0.01, 0.05, 0.1),
)
