"""One episode / one full (n_links, seed) training run."""
import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import (REINFORCECredit, VectorCredit, joint_error_direction,
                     joint_error_direction_noisy_outcome)


def run_episode(env, policy, learner, credit_variant="intended"):
    """credit_variant: "intended" (default, rung 1/2's behavior) credits
    xi, the known noise-free Gaussian exploration deviation -- blind to
    any readout corruption downstream (e.g. PoissonReadoutPolicy's decode
    noise). "realized" and "realized_normalized" both credit (a - mu)
    instead, the EXECUTED action minus the noiseless readout -- includes
    whatever the readout actually did, same realized-minus-noiseless-
    readout convention as the real codebase's action_deviation; the two
    differ only in whether the learner (REINFORCECredit) then normalizes
    that deviation by its own running per-joint variance (see credit.py's
    normalize_deviation, set via train()'s credit_variant dispatch
    below). "vector" (the project's scaling-claim test)
    replaces the shared-scalar advantage entirely with a per-joint one
    (credit.VectorCredit) built from the arm's own Jacobian at q BEFORE
    this step's action. "vector_pinv" is the same mechanism with
    joint_error_direction's method="pinv" (resolved-rate / pseudo-
    inverse) instead of the default "transpose" -- see credit.py's
    docstring for why this is expected to be less biased. "vector_noisy_
    outcome" (insulation-mechanism check) is "vector" but
    dvec is computed from a Poisson-corrupted hand-position reading
    (credit.joint_error_direction_noisy_outcome) instead of the clean
    body state -- tests whether vector's robustness to Poisson readout
    noise (experiment_vector_credit_poisson.py) comes specifically from
    reading clean geometry."""
    q, target = env.reset()
    for _ in range(env.max_steps):
        phi = policy.features(q, target)
        a, mu, xi = policy.act(phi)
        if credit_variant in ("vector", "vector_pinv", "vector_noisy_outcome"):
            if credit_variant == "vector_noisy_outcome":
                dvec = joint_error_direction_noisy_outcome(env.arm, q, target, env.rng)
            else:
                method = "pinv" if credit_variant == "vector_pinv" else "transpose"
                dvec = joint_error_direction(env.arm, q, target, method=method)
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, xi, dvec)  # xi, not (a-mu) -- see credit.VectorCredit
        else:
            (q, target), r, done, success, info = env.step(a)
            deviation = xi if credit_variant == "intended" else (a - mu)  # "realized"/"realized_normalized"
            learner.update(policy, phi, deviation, r)
        if done:
            break
    final_d = info["d_now"]
    return final_d, success


def train(n_links, seed, n_episodes, sigma=0.4, eta=0.05, baseline_alpha=0.05,
          action_limit=1.0, policy_cls=LinearGaussianPolicy, policy_kwargs=None,
          credit_variant="intended", dev_var_alpha=0.02, return_policy=False, **env_kwargs):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, **env_kwargs)
    feature_dim = 2 * n_links + 2
    policy = policy_cls(n_links, feature_dim, sigma, action_limit, rng, **(policy_kwargs or {}))
    if credit_variant in ("vector", "vector_pinv", "vector_noisy_outcome"):
        learner = VectorCredit(eta)
    else:
        learner = REINFORCECredit(eta, baseline_alpha,
                                  normalize_deviation=(credit_variant == "realized_normalized"),
                                  dev_var_alpha=dev_var_alpha)
    final_ds = np.empty(n_episodes)
    successes = np.empty(n_episodes, dtype=bool)
    for ep in range(n_episodes):
        final_ds[ep], successes[ep] = run_episode(env, policy, learner, credit_variant)
    if return_policy:
        return final_ds, successes, policy
    return final_ds, successes


def frozen_eval(policy, n_links, seed, n_episodes=150, **env_kwargs):
    """Noise-off greedy rollout of a trained policy, same convention as
    test_model_assisted_credit.py/test_vector_proximity_gate.py/
    physics_training.py's own frozen_eval (fresh RNG stream, offset from
    the training seed so eval episodes are never the ones trained on)."""
    rng = np.random.default_rng(900 + seed)
    env = PlanarReacherEnv(n_links, rng=rng, **env_kwargs)
    final_ds = np.empty(n_episodes)
    successes = np.empty(n_episodes, dtype=bool)
    for ep in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a = policy.act_frozen(phi)
            (q, target), r, done, success, info = env.step(a)
            if done:
                break
        final_ds[ep], successes[ep] = info["d_now"], success
    return final_ds, successes
