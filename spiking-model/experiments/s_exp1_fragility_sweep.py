"""Paper Results #3: spiking fraction-learned sweep. Same computation
as the original standalone script, config now separate from the sweep
code. This is the one script in this repo that was ever run as a joint-count
sweep on a spiking network -- see this repo's README on why that's
`spiking-model`, not `model/`.
"""
from pathlib import Path

import numpy as np
from concurrent.futures import ProcessPoolExecutor

from train_continuous import train, frozen_eval
from checkpoints import save_checkpoint


def _run_one(args):
    (variant, n_links, seed, eta, n_episodes, m, last_n, n_frozen_episodes, checkpoint_dir,
     debug_dir, debug_spike_interval) = args
    this_debug_dir = None
    if debug_dir and debug_spike_interval:
        this_debug_dir = str(Path(debug_dir) / f"{variant}_n{n_links}_seed{seed}")
    d, s, r, actor = train(n_links, seed=seed, n_episodes=n_episodes, M=m, eta=eta,
                            credit_variant=variant, return_actor=True,
                            debug_dir=this_debug_dir, debug_spike_interval=debug_spike_interval)
    # tail_succ: success rate over the last `last_n` TRAINING episodes --
    # apply_update is still being called throughout this window (confirmed
    # directly, train_continuous.run_episode calls it unconditionally every
    # step), so this is a moving-weights number, not the saved checkpoint's
    # own performance. Kept for comparison/transparency, no longer what
    # frac_learned is computed from -- see frozen_eval's own docstring for
    # why, and the real gap this exposed (best seed at n_links=2: 42%
    # tail vs 26% frozen; some seeds differ much more).
    tail_succ, tail_dist = float(s[-last_n:].mean() * 100.0), float(d[-last_n:].mean())
    frozen_succ, frozen_dist = frozen_eval(actor, n_links, n_frozen_episodes, seed)
    if checkpoint_dir:
        save_checkpoint(
            Path(checkpoint_dir) / f"{variant}_n{n_links}_seed{seed}.npz", actor.w, actor.pref,
            meta=dict(kind="fragility_sweep", variant=variant, n_links=n_links, seed=seed,
                       eta=eta, n_episodes=n_episodes, m=m, tail_succ=tail_succ,
                       tail_dist=tail_dist, frozen_succ=frozen_succ, frozen_dist=frozen_dist))
    return tail_succ, tail_dist, frozen_succ, frozen_dist


def run_fragility_sweep(cfg):
    n_links_list = cfg["n_links"]
    n_seeds = len(cfg["seeds"])
    eta = cfg["eta"]
    n_episodes = cfg["n_episodes"]
    m = cfg["m"]
    last_n = cfg.get("last_n", 100)
    n_frozen_episodes = cfg.get("n_frozen_episodes", 200)
    learned_threshold = cfg.get("learned_threshold", 10.0)
    max_workers = cfg.get("max_workers", 20)
    checkpoint_dir = cfg.get("checkpoint_dir")
    debug_dir = cfg.get("debug_dir")
    debug_spike_interval = cfg.get("debug_spike_interval", 0)
    # Debug spike recording only for the first seed of each (variant,
    # n_links) cell -- 2 variants x len(n_links) cells, not all 100 --
    # enough to see how spiking activity looks/evolves per condition
    # without the file count or overhead of recording every seed.
    debug_seed = cfg["seeds"][0]

    jobs = [(variant, n_links, seed, eta[variant], n_episodes, m, last_n, n_frozen_episodes,
             checkpoint_dir, debug_dir, debug_spike_interval if seed == debug_seed else 0)
             for variant in ("scalar", "vector")
             for n_links in n_links_list
             for seed in cfg["seeds"]]

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        raw_results = list(ex.map(_run_one, jobs))

    idx = 0
    table = {}
    for variant in ("scalar", "vector"):
        for n_links in n_links_list:
            tail_s = np.empty(n_seeds); tail_d = np.empty(n_seeds)
            frozen_s = np.empty(n_seeds); frozen_d = np.empty(n_seeds)
            for i in range(n_seeds):
                tail_s[i], tail_d[i], frozen_s[i], frozen_d[i] = raw_results[idx]
                idx += 1
            table[(variant, n_links)] = (tail_s, tail_d, frozen_s, frozen_d)

    print(f"eta: scalar={eta['scalar']:.2e}  vector={eta['vector']:.2e}")
    print(f"learned criterion: FROZEN success rate (no further learning, {n_frozen_episodes} "
          f"fresh episodes) >= {learned_threshold:.0f}% -- not the training-time tail window")
    print()
    print(f"{'joints':>7}{'scalar frac':>14}{'vector frac':>14}{'gap':>8}"
          f"{'scalar d':>12}{'vector d':>12}")
    results = {}
    for n_links in n_links_list:
        _, _, sfs, sfd = table[("scalar", n_links)]
        _, _, vfs, vfd = table[("vector", n_links)]
        frac_s = (sfs >= learned_threshold).mean() * 100.0
        frac_v = (vfs >= learned_threshold).mean() * 100.0
        print(f"{n_links:>7}{frac_s:>13.0f}%{frac_v:>13.0f}%{frac_v - frac_s:>8.0f}"
              f"{sfd.mean():>12.3f}{vfd.mean():>12.3f}")
        ts, td, _, _ = table[("scalar", n_links)]
        vts, vtd, _, _ = table[("vector", n_links)]
        results[f"n_links={n_links}"] = {
            "n_links": n_links, "frac_learned_scalar": float(frac_s),
            "frac_learned_vector": float(frac_v), "gap": float(frac_v - frac_s),
            "scalar_succ_per_seed": sfs.tolist(), "vector_succ_per_seed": vfs.tolist(),
            "scalar_dist_mean": float(sfd.mean()), "vector_dist_mean": float(vfd.mean()),
            "scalar_tail_succ_per_seed": ts.tolist(), "vector_tail_succ_per_seed": vts.tolist(),
        }

    print()
    print("per-seed FROZEN success%, paired by seed (training-time tail_succ in parens):")
    for n_links in n_links_list:
        ts, _, sfs, _ = table[("scalar", n_links)]
        vts, _, vfs, _ = table[("vector", n_links)]
        print(f"  joints={n_links} scalar: {np.round(sfs, 1)}  (tail: {np.round(ts, 1)})")
        print(f"  joints={n_links} vector: {np.round(vfs, 1)}  (tail: {np.round(vts, 1)})")

    return results
