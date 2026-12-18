"""E3 -- Shuffled-credit ablation: is the routing real (essential).
Computes the geometric per-joint dvec exactly as
usual each step, then permutes which joint receives which value --
ONE fixed random permutation drawn per (n_links, seed) at the start of
training, applied every step of that run (not redrawn per step). Same
magnitudes/distribution as correct-routing geometric credit, destroys
only the joint-k <-> dvec_k correspondence. Training only; evaluation
is the normal frozen rollout (shuffling is irrelevant at eval -- there
is no credit signal being delivered once training stops).

Decided interpretation, BEFORE running: if
shuffled collapses toward scalar, the correct geometric routing is what
matters and the mechanism is confirmed. If shuffled still beats scalar
by a lot, the benefit is not the correct routing but something else,
probably structured low-variance noise, and the central claim has to
be rewritten.
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import REINFORCECredit, VectorCredit, joint_error_direction
from phase2_harness import measure


def non_trivial_permutation(n_links, rng):
    """A fixed random permutation of range(n_links), redrawn until it
    actually moves every index (n_links==2 has only one such permutation,
    the swap; guards against drawing the identity by chance at n_links>=3)."""
    if n_links == 1:
        return np.array([0])
    while True:
        perm = rng.permutation(n_links)
        if not np.array_equal(perm, np.arange(n_links)):
            return perm


def train_scalar(n_links, seed, n_episodes, sigma, eta, baseline_alpha, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    learner = REINFORCECredit(eta, baseline_alpha)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, xi, r)
            if done:
                break
    return policy


def train_geometric(n_links, seed, shuffle, n_episodes, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    learner = VectorCredit(eta)
    perm = non_trivial_permutation(n_links, rng) if shuffle else np.arange(n_links)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            dvec = joint_error_direction(env.arm, q, target)
            dvec_delivered = dvec[perm]
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, xi, dvec_delivered)
            if done:
                break
    return policy, perm


def policy_factory(policy):
    def factory(env):
        def act_fn(q, target):
            phi = LinearGaussianPolicy.features(q, target)
            return policy.act_frozen(phi)
        return act_fn
    return factory


def run_r_exp6_shuffled_credit(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    sigma, eta, baseline_alpha, action_limit = cfg["sigma"], cfg["eta"], cfg["baseline_alpha"], cfg["action_limit"]

    t0 = time.time()
    rows = []
    for n_links in n_links_list:
        for seed in seeds:
            scalar_policy = train_scalar(n_links, seed, n_episodes, sigma, eta, baseline_alpha, action_limit)
            correct_policy, _ = train_geometric(n_links, seed, False, n_episodes, sigma, eta, action_limit)
            shuffled_policy, perm = train_geometric(n_links, seed, True, n_episodes, sigma, eta, action_limit)
            for method, policy in (("scalar", scalar_policy),
                                    ("geometric_correct", correct_policy),
                                    ("geometric_shuffled", shuffled_policy)):
                m = measure(n_links, seed, policy_factory(policy))
                rows.append(dict(n_links=n_links, seed=seed, method=method,
                                  perm=perm.tolist() if method == "geometric_shuffled" else None, **m))
        for method in ("scalar", "geometric_correct", "geometric_shuffled"):
            sel = [r for r in rows if r["n_links"] == n_links and r["method"] == method]
            print(f"n_links={n_links} method={method:20s} succ={np.mean([r['succ'] for r in sel]):5.1f}%  "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return rows
