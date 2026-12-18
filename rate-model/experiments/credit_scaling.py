"""Shared sweep logic behind the three credit-scaling configs
(configs/rate_scaling.py, poisson_readout.py, insulation_control.py):
for each n_links in cfg["n_links"], for each credit_variant in
cfg["variants"], train() cfg["seeds"] times, then report a frozen,
greedy-rollout success/distance (exploration noise off, no further
learning), same convention as every other result in this paper
(test_model_assisted_credit.py, test_vector_proximity_gate.py,
physics_training.py's own frozen_eval). The last-N-episode training-tail
mean is also kept (tail_succ_mean/tail_dist_mean) for transparency, but
succ_mean/dist_mean -- what gather_from_runs.py and the paper actually
quote -- are now the frozen numbers.

Fix: this sweep used to report ONLY the training-tail mean here, with
exploration noise still on, while the paper's Methods section claimed
frozen evaluation was used for "every condition". It wasn't, for
rate_scaling.py/poisson_readout.py/insulation_control.py, until this
fix -- same class of issue as the spiking-fraction sweep's own earlier
fix (see gather_from_runs.py's fragility_sweep comment).
"""
import numpy as np

from train import train, frozen_eval

EVAL_EPISODES = 150


def run_scaling_sweep(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    variants = cfg["variants"]
    hp = cfg.get("hp", {})
    last_n = cfg.get("last_n", 100)

    results = {}
    for n_links in n_links_list:
        for variant in variants:
            succ = np.empty(len(seeds))
            dist = np.empty(len(seeds))
            tail_succ = np.empty(len(seeds))
            tail_dist = np.empty(len(seeds))
            for i, seed in enumerate(seeds):
                d, s, policy = train(n_links, seed=seed, n_episodes=n_episodes,
                                      credit_variant=variant, return_policy=True, **hp)
                tail_succ[i] = s[-last_n:].mean() * 100.0
                tail_dist[i] = d[-last_n:].mean()
                fd, fs = frozen_eval(policy, n_links, seed, n_episodes=EVAL_EPISODES)
                succ[i] = fs.mean() * 100.0
                dist[i] = fd.mean()
            results[f"n_links={n_links},variant={variant}"] = {
                "n_links": n_links, "variant": variant,
                "succ_per_seed": succ.tolist(), "dist_per_seed": dist.tolist(),
                "succ_mean": float(succ.mean()), "succ_std": float(succ.std()),
                "dist_mean": float(dist.mean()),
                "tail_succ_per_seed": tail_succ.tolist(), "tail_dist_per_seed": tail_dist.tolist(),
                "tail_succ_mean": float(tail_succ.mean()), "tail_succ_std": float(tail_succ.std()),
                "tail_dist_mean": float(tail_dist.mean()),
            }
            print(f"n_links={n_links} variant={variant:>18s}  "
                  f"frozen_succ={succ.mean():5.1f}%(+/-{succ.std():4.1f})  frozen_d={dist.mean():.4f}  "
                  f"tail_succ={tail_succ.mean():5.1f}%  [done]")

    # generic gap summary: only printed when both "intended" and "vector"
    # were actually run (rate_scaling.py, poisson_readout.py -- not
    # insulation_control.py, which runs a single variant against a
    # reference carried over from a prior run, see its own config).
    if "intended" in variants and "vector" in variants:
        print()
        for n_links in (min(n_links_list), max(n_links_list)):
            si = results[f"n_links={n_links},variant=intended"]["succ_mean"]
            sv = results[f"n_links={n_links},variant=vector"]["succ_mean"]
            print(f"gap (vector-scalar) at n_links={n_links}: {sv - si:.1f}")

    reference = cfg.get("reference")
    if reference:
        print()
        print("reference numbers (from a prior run, not re-run here, for direct comparison):")
        for key, per_n_links in reference.items():
            for n_links, value in per_n_links.items():
                print(f"  {key} n_links={n_links}: {value:.1f}")

    return results
