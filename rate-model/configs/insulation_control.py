"""Paper Results #2 (part 2): the insulation-mechanism control. Same
Poisson-readout-policy condition as poisson_readout.py, but
credit_variant="vector_noisy_outcome" -- dvec is now computed from a
Poisson-corrupted hand-position reading instead of the clean body state.
Tests whether vector's robustness to readout noise comes specifically
from reading clean geometry. The two reference rows below are
poisson_readout.py's OWN completed-run numbers (same seeds/HP), carried
over for direct comparison, not re-run here -- see
experiments/credit_scaling.py's reference-printing support.
"""
from policy import PoissonReadoutPolicy

KIND = "credit_scaling"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    variants=("vector_noisy_outcome",),
    hp=dict(sigma=0.4, eta=0.1, baseline_alpha=0.05,
            policy_cls=PoissonReadoutPolicy, policy_kwargs=dict(rate_gain=5.0)),
    last_n=100,
    # frozen-eval numbers from runs/20261202-233108_poisson_readout
    # (post methodology fix -- see this repo's top-level README), replacing
    # the old training-tail reference numbers.
    reference={
        "scalar_under_noise": {2: 52.7, 3: 29.9, 4: 15.4, 5: 6.2, 6: 1.3},
        "vector_clean_dvec_under_noise": {2: 72.8, 3: 29.5, 4: 38.7, 5: 26.3, 6: 13.8},
    },
)
