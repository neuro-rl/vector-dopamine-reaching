"""E13 -- deterministic-rule shuffle ablation: re-runs the deterministic
variant of the shuffle ablation (Section~sec:results-shuffle). E3
(r_exp6_shuffled_credit.py) only ever tested this control under the
squared rule (VectorCredit); this adds the deterministic rule
(eq:deterministic: a=clip(mu), no exploration noise anywhere,
Delta w_k = eta*d_k*phi) under the exact same permutation control,
reusing E3's own non_trivial_permutation and measure/policy_factory by
import, not by copy. Does not touch E3's own code, config, or runs/
output; does not retrain the scalar REINFORCE baseline -- it is
credit-rule-invariant and already in E3's archived run.

Same protocol as E3: n_links in (2,3,4,5,6), 10 seeds, 600 episodes,
sigma/eta/action_limit identical to configs/r_exp6_shuffled_credit.py
(sigma unused by the deterministic update, kept only because
LinearGaussianPolicy's constructor takes one).
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import joint_error_direction
from phase2_harness import measure
from experiments.r_exp6_shuffled_credit import non_trivial_permutation, policy_factory


def train_geometric_deterministic(n_links, seed, shuffle, n_episodes, action_limit, eta):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, 0.4, action_limit, rng)
    perm = non_trivial_permutation(n_links, rng) if shuffle else np.arange(n_links)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            dvec = joint_error_direction(env.arm, q, target)
            dvec_delivered = dvec[perm]
            mu = policy.w @ phi
            a = np.clip(mu, -action_limit, action_limit)
            policy.w += (eta * dvec_delivered)[:, None] * phi[None, :]
            (q, target), r, done, success, info = env.step(a)
            if done:
                break
    return policy, perm


def run_r_exp23_shuffled_credit_deterministic(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    eta, action_limit = cfg["eta"], cfg["action_limit"]

    t0 = time.time()
    rows = []
    for n_links in n_links_list:
        for seed in seeds:
            correct_policy, _ = train_geometric_deterministic(n_links, seed, False, n_episodes, action_limit, eta)
            shuffled_policy, perm = train_geometric_deterministic(n_links, seed, True, n_episodes, action_limit, eta)
            for method, policy in (("geometric_correct_deterministic", correct_policy),
                                    ("geometric_shuffled_deterministic", shuffled_policy)):
                m = measure(n_links, seed, policy_factory(policy))
                rows.append(dict(n_links=n_links, seed=seed, method=method,
                                  perm=perm.tolist() if method == "geometric_shuffled_deterministic" else None, **m))
        for method in ("geometric_correct_deterministic", "geometric_shuffled_deterministic"):
            sel = [r for r in rows if r["n_links"] == n_links and r["method"] == method]
            print(f"n_links={n_links} method={method:34s} succ={np.mean([r['succ'] for r in sel]):5.1f}%  "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return rows
