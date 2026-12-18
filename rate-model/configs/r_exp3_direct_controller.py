"""E1 -- Direct Jacobian controller, the reference line (essential,
no training). Moved from the standalone r_exp3_direct_controller.py
into the configs/+experiments/+run.py convention used by every other
experiment; logic unchanged, see experiments/r_exp3_direct_controller.py
for the sweep itself and the original script's docstring (preserved
there) for the full rationale.
"""
KIND = "r_exp3_direct_controller"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    sigma=0.4, eta=0.1, baseline_alpha=0.05, action_limit=1.0,
    d_stop=0.5,  # locked value, same as Table tab:gate
)
