"""E14 -- deterministic-rule scaling, constant and variable arm length:
completes the deterministic constant-length and variable-length scaling
(Section~sec:rate-scaling). E5 (r_exp2_constant_length.py) only ever
tested "intended" (scalar REINFORCE) and "vector" (the squared rule) at
this sweep; this adds the deterministic rule (eq:deterministic:
a=clip(mu), no exploration noise anywhere, Delta w_k = eta*d_k*phi) at
the identical sweep. Does not retrain "intended" or "vector" -- those
protocols already match and are unaffected by this addition, so they
are reused from E5's archived run.

Same protocol as E5: n_links in (2,3,4,5,6), 10 seeds, 600 episodes,
total_length=2.0, both sweeps (variable_length: link_length=1.0 fixed;
constant_length: link_length=total_length/n_links), eta/action_limit
identical to configs/r_exp2_constant_length.py.
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import joint_error_direction
from phase2_harness import measure
from experiments.r_exp2_constant_length import policy_factory


def train_deterministic(n_links, seed, n_episodes, action_limit, eta, link_length):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, link_length=link_length)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, 0.4, action_limit, rng)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            dvec = joint_error_direction(env.arm, q, target)
            mu = policy.w @ phi
            a = np.clip(mu, -action_limit, action_limit)
            policy.w += (eta * dvec)[:, None] * phi[None, :]
            (q, target), r, done, success, info = env.step(a)
            if done:
                break
    return policy


def run_r_exp24_constant_length_deterministic(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    eta, action_limit = cfg["eta"], cfg["action_limit"]
    total_length = cfg["total_length"]

    t0 = time.time()
    rows = []
    for sweep_name, link_length_fn in (("variable_length", lambda n: 1.0),
                                        ("constant_length", lambda n: total_length / n)):
        for n_links in n_links_list:
            link_length = link_length_fn(n_links)
            for seed in seeds:
                policy = train_deterministic(n_links, seed, n_episodes, action_limit, eta, link_length)
                m = measure(n_links, seed, policy_factory(policy), link_length=link_length)
                rows.append(dict(sweep=sweep_name, n_links=n_links, link_length=link_length,
                                  variant="deterministic", seed=seed, **m))
            sel = [r for r in rows if r["sweep"] == sweep_name and r["n_links"] == n_links]
            print(f"[{sweep_name}] n_links={n_links} link_length={link_length:.3f} "
                  f"variant=deterministic succ={np.mean([r['succ'] for r in sel]):5.1f}%  "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return rows
