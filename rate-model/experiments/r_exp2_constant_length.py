"""E5 -- Constant-total-length scaling: remove the confound (essential).
Reruns the main scalar-vs-geometric joint sweep with
link_length = L/n_links (L=2.0, anchored to the n_links=2 case's own
total reach), so total reach stays constant across the sweep instead of
growing with joint count. success_radius (0.05, unchanged) is therefore
automatically a constant FRACTION of reach too, since reach itself no
longer varies -- no separate rescaling needed for that.

Retrains the ORIGINAL variable-length sweep fresh in this same script
(link_length=1.0, the existing default) under the identical harness/
seeds, rather than reusing numbers from any other script's run, per the
shared rule against hand-copying numbers between experiments.

Decided interpretation, BEFORE running: if
geometric still beats scalar and scalar still collapses under constant
length, the scaling result is about credit assignment and the task-
getting-harder confound is ruled out. If the gap shrinks or disappears,
much of the original effect was the task getting harder, not credit
dimensionality, and the claim must be narrowed. Keep both sweeps in the
paper regardless of outcome.
"""
import time

import numpy as np
from train import train
from policy import LinearGaussianPolicy
from phase2_harness import measure


def policy_factory(policy):
    def factory(env):
        def act_fn(q, target):
            phi = LinearGaussianPolicy.features(q, target)
            return policy.act_frozen(phi)
        return act_fn
    return factory


def run_r_exp2_constant_length(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    sigma, eta, baseline_alpha = cfg["sigma"], cfg["eta"], cfg["baseline_alpha"]
    total_length = cfg["total_length"]

    t0 = time.time()
    rows = []
    for sweep_name, link_length_fn in (("variable_length", lambda n: 1.0),
                                        ("constant_length", lambda n: total_length / n)):
        for n_links in n_links_list:
            link_length = link_length_fn(n_links)
            for variant in ("intended", "vector"):
                for seed in seeds:
                    _, _, policy = train(n_links, seed=seed, n_episodes=n_episodes,
                                          credit_variant=variant, sigma=sigma, eta=eta,
                                          baseline_alpha=baseline_alpha, return_policy=True,
                                          link_length=link_length)
                    m = measure(n_links, seed, policy_factory(policy), link_length=link_length)
                    rows.append(dict(sweep=sweep_name, n_links=n_links, link_length=link_length,
                                      variant=variant, seed=seed, **m))
            sel = [r for r in rows if r["sweep"] == sweep_name and r["n_links"] == n_links]
            for variant in ("intended", "vector"):
                vsel = [r for r in sel if r["variant"] == variant]
                print(f"[{sweep_name}] n_links={n_links} link_length={link_length:.3f} "
                      f"variant={variant:9s} succ={np.mean([r['succ'] for r in vsel]):5.1f}%  "
                      f"({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return rows
