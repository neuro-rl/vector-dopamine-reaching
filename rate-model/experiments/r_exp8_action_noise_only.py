"""E4b -- completes E4's third ablation variant, reviewer-flagged as
missing a full joint-count grid (only 2/4/6 joints were ever reported,
in prose, not a table). This is the "action noise kept, update noise
dropped" rule already described in paper.tex Section 4.4 (Deterministic
Equivalence): the executed action during training is still
clip(mu+xi) -- so training visits the same stochastic trajectory as the
squared and signed rules -- but the weight update itself uses the
deterministic (noise-free) form, dW_k = eta * dvec_k * phi, identical
to E4's DeterministicCredit update. Reuses E4's DeterministicCredit/
policy_factory (experiments.r_exp7_squared_noise_ablation) verbatim.
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import joint_error_direction
from phase2_harness import measure
from experiments.r_exp7_squared_noise_ablation import DeterministicCredit, policy_factory


def train_action_only(n_links, seed, n_episodes, checkpoints, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    learner = DeterministicCredit(eta)

    succ_curve = []
    successes_window = []
    ckpt_idx = 0
    for ep in range(1, n_episodes + 1):
        q, target = env.reset()
        success = False
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            dvec = joint_error_direction(env.arm, q, target)
            a, mu, xi = policy.act(phi)  # same stochastic trajectory as squared/signed
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, dvec)  # noise-free update, same as deterministic
            if done:
                break
        successes_window.append(success)
        if ckpt_idx < len(checkpoints) and ep == checkpoints[ckpt_idx]:
            succ_curve.append(float(np.mean(successes_window[-100:])) * 100.0)
            ckpt_idx += 1
    return policy, succ_curve


def run_r_exp8_action_noise_only(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    checkpoints = cfg["checkpoints"]
    sigma, eta, action_limit = cfg["sigma"], cfg["eta"], cfg["action_limit"]

    t0 = time.time()
    rows, curves = [], []
    for n_links in n_links_list:
        for seed in seeds:
            policy, curve = train_action_only(n_links, seed, n_episodes, checkpoints, sigma, eta, action_limit)
            m = measure(n_links, seed, policy_factory(policy))
            rows.append(dict(n_links=n_links, variant="action_only", seed=seed, **m))
            curves.append(dict(n_links=n_links, variant="action_only", seed=seed, succ_curve=curve))
        sel = [r for r in rows if r["n_links"] == n_links]
        print(f"n_links={n_links} variant=action_only  frozen_succ={np.mean([r['succ'] for r in sel]):5.1f}% "
              f"held={np.nanmean([r['held_frac'] for r in sel]):.3f}  ({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return dict(rows=rows, curves=curves)
