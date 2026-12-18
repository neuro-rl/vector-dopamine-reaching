"""Paper Results #1: rate-policy scaling with joint count. Scalar
REINFORCE ("intended") vs per-joint vector credit ("vector"/"vector_pinv"),
over n_links=2..6, plain LinearGaussianPolicy (no readout noise -- see
poisson_readout.py for that). 10 seeds, 600 episodes, same eta for both
conditions (not separately calibrated here -- both learn at this eta;
contrast with so101_kinematic.py, where they genuinely needed separate
etas). Same numbers as the original standalone script, config now
separate from the sweep code (experiments/credit_scaling.py).
"""
KIND = "credit_scaling"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    variants=("intended", "vector", "vector_pinv"),
    hp=dict(sigma=0.4, eta=0.1, baseline_alpha=0.05),
    last_n=100,
)
