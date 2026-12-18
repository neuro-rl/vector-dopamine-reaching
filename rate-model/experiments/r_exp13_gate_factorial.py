"""E6 -- Gate factorial: is the settling benefit credit-specific
(essential). Applies the IDENTICAL proximity gate
(d_stop=0.5, same locked value Table tab:gate already uses) to scalar,
to geometric, AND to the direct Jacobian controller (E1), as a full
factorial (gated vs ungated x all three methods), same seeds and joint
counts as the current gate table (n_links=3,5,6, 10 seeds,
terminate_on_success=False training -- the settling convention this
project already locked in test_gate_joint_sweep_10seed.py, matched here
exactly: 6000 training episodes, gate applied only at evaluation).

Decided interpretation, BEFORE running: if
the gate helps every method about equally, the settling benefit is
just slowing down near the target and is not specific to geometric --
honest to report as such. If it helps geometric more, there is an
interaction to explain.
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import REINFORCECredit, VectorCredit, joint_error_direction
from phase2_harness import measure, model_dvec


def train_scalar(n_links, seed, n_episodes, sigma, eta, baseline_alpha, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, terminate_on_success=False)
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


def train_geometric(n_links, seed, n_episodes, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, terminate_on_success=False)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    learner = VectorCredit(eta)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            dvec = joint_error_direction(env.arm, q, target)
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, xi, dvec)
            if done:
                break
    return policy


def direct_controller_factory(action_limit):
    def factory(env):
        def act_fn(q, target):
            dvec = model_dvec(env.arm, q, target)
            return np.clip(dvec, -action_limit, action_limit)
        return act_fn
    return factory


def policy_factory(policy):
    def factory(env):
        def act_fn(q, target):
            phi = LinearGaussianPolicy.features(q, target)
            return policy.act_frozen(phi)
        return act_fn
    return factory


def run_r_exp13_gate_factorial(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    sigma, eta, baseline_alpha, action_limit = cfg["sigma"], cfg["eta"], cfg["baseline_alpha"], cfg["action_limit"]
    d_stop = cfg["d_stop"]

    t0 = time.time()
    rows = []
    for n_links in n_links_list:
        for seed in seeds:
            scalar_policy = train_scalar(n_links, seed, n_episodes, sigma, eta, baseline_alpha, action_limit)
            geom_policy = train_geometric(n_links, seed, n_episodes, sigma, eta, action_limit)
            for gate_label, d_stop_val in (("ungated", None), ("gated", d_stop)):
                m_scalar = measure(n_links, seed, policy_factory(scalar_policy), d_stop=d_stop_val)
                m_geom = measure(n_links, seed, policy_factory(geom_policy), d_stop=d_stop_val)
                m_direct = measure(n_links, seed, direct_controller_factory(action_limit), d_stop=d_stop_val)
                for method, m in (("scalar", m_scalar), ("geometric", m_geom),
                                   ("direct_controller", m_direct)):
                    rows.append(dict(n_links=n_links, seed=seed, gate=gate_label, method=method, **m))
        print(f"n_links={n_links} done ({time.time()-t0:.1f}s elapsed)", flush=True)

    print()
    print("=== summary (mean over seeds): gate effect (gated - ungated), per method ===")
    for n_links in n_links_list:
        line = f"  n_links={n_links} "
        for method in ("scalar", "geometric", "direct_controller"):
            u = [r for r in rows if r["n_links"] == n_links and r["gate"] == "ungated" and r["method"] == method]
            g = [r for r in rows if r["n_links"] == n_links and r["gate"] == "gated" and r["method"] == method]
            d_succ = np.mean([r["succ"] for r in g]) - np.mean([r["succ"] for r in u])
            d_held = np.nanmean([r["held_frac"] for r in g]) - np.nanmean([r["held_frac"] for r in u])
            line += f" | {method}: d_succ={d_succ:+5.1f} d_held={d_held:+.3f}"
        print(line)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return rows
