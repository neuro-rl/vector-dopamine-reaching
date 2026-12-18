"""Paper Results #2 (part 1): the Poisson-readout robustness bridge.
Same sweep as rate_scaling.py, but policy_cls=PoissonReadoutPolicy
(rate_gain=5.0, reused verbatim from the earlier pilot, not re-tuned here
-- re-calibrating would confound the readout-noise question with a
second free parameter).
"""
from policy import PoissonReadoutPolicy

KIND = "credit_scaling"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    variants=("intended", "vector"),
    hp=dict(sigma=0.4, eta=0.1, baseline_alpha=0.05,
            policy_cls=PoissonReadoutPolicy, policy_kwargs=dict(rate_gain=5.0)),
    last_n=100,
)
