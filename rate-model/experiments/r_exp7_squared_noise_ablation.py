"""E4 -- Squared-noise ablation: what is the rate model actually doing
(essential). Three rate variants at the joint sweep,
same env/policy/task as every other script in this battery:

  squared       dW_k = eta * dvec_k * xi_k^2 / sigma^2 * phi   (current VectorCredit, as shipped)
  deterministic dW_k = eta * dvec_k * phi                      (no exploration noise at all: a = clip(mu))
  signed        dW_k = eta * dvec_k * xi_k / sigma^2 * phi     (plain signed noise, not squared)

Decided interpretation, BEFORE running: if
deterministic matches or beats squared, rate learning is supervised
regression onto the Jacobian direction and the squared noise is only
variance -- honest, and it means the squared form is justified only as
the spiking analogue (where exploration is intrinsic and there is no
deterministic version). If squared clearly beats deterministic, the
exploration term is doing real work and we investigate why.

Records learning curves (checkpointed success, not just the final
number) plus final frozen success/held-fraction via the shared harness.
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import joint_error_direction, VectorCredit
from phase2_harness import measure


class DeterministicCredit:
    """dW_k = eta * dvec_k * phi -- no exploration noise anywhere."""
    def __init__(self, eta):
        self.eta = eta

    def update(self, policy, phi, dvec):
        policy.w += (self.eta * dvec)[:, None] * phi[None, :]


class SignedNoiseCredit:
    """dW_k = eta * dvec_k * xi_k / sigma^2 * phi -- linear in xi, not squared."""
    def __init__(self, eta):
        self.eta = eta

    def update(self, policy, phi, deviation, dvec):
        policy.w += (self.eta * dvec * deviation / (policy.sigma ** 2))[:, None] * phi[None, :]


def train(n_links, seed, variant, n_episodes, checkpoints, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    if variant == "deterministic":
        learner = DeterministicCredit(eta)
    elif variant == "signed":
        learner = SignedNoiseCredit(eta)
    else:
        learner = VectorCredit(eta)

    succ_curve = []
    successes_window = []
    ckpt_idx = 0
    for ep in range(1, n_episodes + 1):
        q, target = env.reset()
        success = False
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            dvec = joint_error_direction(env.arm, q, target)
            if variant == "deterministic":
                mu = policy.w @ phi
                a = np.clip(mu, -action_limit, action_limit)
                (q, target), r, done, success, info = env.step(a)
                learner.update(policy, phi, dvec)
            else:
                a, mu, xi = policy.act(phi)
                (q, target), r, done, success, info = env.step(a)
                if variant == "signed":
                    learner.update(policy, phi, xi, dvec)
                else:
                    learner.update(policy, phi, xi, dvec)
            if done:
                break
        successes_window.append(success)
        if ckpt_idx < len(checkpoints) and ep == checkpoints[ckpt_idx]:
            succ_curve.append(float(np.mean(successes_window[-100:])) * 100.0)
            ckpt_idx += 1
    return policy, succ_curve


def policy_factory(policy):
    def factory(env):
        def act_fn(q, target):
            phi = LinearGaussianPolicy.features(q, target)
            return policy.act_frozen(phi)
        return act_fn
    return factory


def run_r_exp7_squared_noise_ablation(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    checkpoints = cfg["checkpoints"]
    sigma, eta, action_limit = cfg["sigma"], cfg["eta"], cfg["action_limit"]

    t0 = time.time()
    rows = []
    curves = []
    for n_links in n_links_list:
        for variant in ("squared", "deterministic", "signed"):
            for seed in seeds:
                policy, curve = train(n_links, seed, variant, n_episodes, checkpoints, sigma, eta, action_limit)
                m = measure(n_links, seed, policy_factory(policy))
                rows.append(dict(n_links=n_links, variant=variant, seed=seed, **m))
                curves.append(dict(n_links=n_links, variant=variant, seed=seed, succ_curve=curve))
            sel = [r for r in rows if r["n_links"] == n_links and r["variant"] == variant]
            print(f"n_links={n_links} variant={variant:14s} frozen_succ={np.mean([r['succ'] for r in sel]):5.1f}% "
                  f"held={np.nanmean([r['held_frac'] for r in sel]):.3f}  ({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return dict(rows=rows, curves=curves)
