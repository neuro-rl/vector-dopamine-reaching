"""E11 -- Generalized lambda-gate. See experiments/r_exp21_lambda_gate.py
for the gate family, the three parts, and the Part 1 coupling-fact
verification; that file's docstring has the full rationale.

sigma=0.4 is the paper's calibrated operating point (same sigma/eta
pair as E3/E4/E4b's own CONFIG). n_eval_episodes=200 uses the existing
budgets of 600 training and 200 evaluation episodes (E10 and the rest
of this battery default to 150 -- this experiment uses 200
deliberately, not because it's this repo's usual default).
"""
KIND = "r_exp21_lambda_gate"

CONFIG = dict(
    lambdas=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
    n_links_part2=(3, 4, 5, 6),
    n_links_part3=(4, 5),
    n_links_part4=(4, 5),
    sigmas_part4=(0.1, 0.2, 0.4, 0.8),
    sigma=0.4,
    seeds=list(range(30)),
    n_episodes=600,
    n_eval_episodes=200,
    eta=0.1, action_limit=1.0,
    total_length=2.0,
)
