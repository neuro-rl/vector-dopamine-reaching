"""E1 -- Direct Jacobian controller, the reference line (essential,
no training). action = clip(-normalize(J^T @ e)),
computed fresh every step from the REAL arm's own (correct) geometry --
no network, no learning, no model mismatch (that's E2). Run with and
without the proximity gate (d_stop=0.5, the same locked value Table
tab:gate uses), across the full joint sweep.

Decided interpretation, BEFORE running:
  - If this controller matches or beats the learned geometric policy
    everywhere, learning adds nothing on the exact task and the paper
    cannot claim a learning benefit here.
  - If the learned policy is close but below it, learning approximates
    the controller at a cost.
  Either way this line is the reference every other result is read
  against.

Also retrains scalar and learned-geometric fresh in this same script,
under the SAME harness/seeds, rather than reusing numbers from any
other script -- per the shared rule against hand-copying numbers
between experiments.
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import REINFORCECredit, VectorCredit, joint_error_direction
from phase2_harness import measure, model_dvec


def direct_controller_factory(action_limit):
    def factory(env):
        def act_fn(q, target):
            dvec = model_dvec(env.arm, q, target)  # true geometry, no mismatch
            return np.clip(dvec, -action_limit, action_limit)
        return act_fn
    return factory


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


def train_geometric(n_links, seed, n_episodes, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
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


def policy_factory(policy):
    def factory(env):
        def act_fn(q, target):
            phi = LinearGaussianPolicy.features(q, target)
            return policy.act_frozen(phi)
        return act_fn
    return factory


def run_r_exp3_direct_controller(cfg):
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
            for d_stop_val, gate_label in ((None, "ungated"), (d_stop, "gated")):
                m_scalar = measure(n_links, seed, policy_factory(scalar_policy), d_stop=d_stop_val)
                m_geom = measure(n_links, seed, policy_factory(geom_policy), d_stop=d_stop_val)
                m_direct = measure(n_links, seed, direct_controller_factory(action_limit), d_stop=d_stop_val)
                for method, m in (("scalar", m_scalar), ("geometric_learned", m_geom),
                                   ("direct_controller", m_direct)):
                    rows.append(dict(n_links=n_links, seed=seed, gate=gate_label, method=method, **m))
        print(f"n_links={n_links} done ({time.time()-t0:.1f}s elapsed)", flush=True)

    print()
    print("=== summary (mean over seeds) ===")
    for gate_label in ("ungated", "gated"):
        print(f"--- {gate_label} ---")
        for n_links in n_links_list:
            line = f"  n_links={n_links} "
            for method in ("scalar", "geometric_learned", "direct_controller"):
                sel = [r for r in rows if r["n_links"] == n_links and r["gate"] == gate_label and r["method"] == method]
                succ = np.mean([r["succ"] for r in sel])
                held = np.nanmean([r["held_frac"] for r in sel])
                line += f" | {method}: succ={succ:5.1f}% held={held:.3f}"
            print(line)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return rows
