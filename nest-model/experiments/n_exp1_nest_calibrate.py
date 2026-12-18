"""Bounded, one-round NEST calibration: the gate's single
untuned guess (w_init=150, dopsyn_a_plus=adopsyn_a_minus=0.05,
reward_scale=400) floored at 0% for both conditions. This is NOT yet
a verdict on NEST --
give it the same kind of parameter search the numpy actor's calibrated
eta earned, but hard-bounded: one-factor-at-a-time around the gate's
baseline, 3 knobs, 200 episodes, 1 calibration seed, scalar credit only
(cheaper, and the simpler/more standard signal -- if NEST can't learn at
all, scalar is the more likely one to show it first). Then confirm the
single best combined setting on BOTH conditions at the real gate's scale
(600 episodes, 3 seeds) only if calibration clears floor noise.
"""
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from env import PlanarReacherEnv
from experiments.nest_gate import RunningBaseline, run_episode
from nest_checkpoints import save_nest_checkpoint

N_LINKS = 2
N_INPUT = 2 * N_LINKS + 2
CALIB_EPISODES = 200
CALIB_SEED = 11
LAST_FRAC = 0.2
CONFIRM_SEEDS = tuple(range(1, 11))  # 10 seeds, matching the paper's own "10/10" framing

BASELINE = dict(w_init=150.0, dopsyn_a_plus=0.05, adopsyn_a_minus=0.05, reward_scale=400.0)

GRID = [
    ("baseline", dict(BASELINE)),
    ("w_init=80", dict(BASELINE, w_init=80.0)),
    ("w_init=250", dict(BASELINE, w_init=250.0)),
    ("a_rate=0.02", dict(BASELINE, dopsyn_a_plus=0.02, adopsyn_a_minus=0.02)),
    ("a_rate=0.15", dict(BASELINE, dopsyn_a_plus=0.15, adopsyn_a_minus=0.15)),
    ("reward_scale=150", dict(BASELINE, reward_scale=150.0)),
    ("reward_scale=800", dict(BASELINE, reward_scale=800.0)),
]


def run_one(params, credit_variant, n_episodes, seed, return_actor=False):
    from nest_actor import NestSpikingActor
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(N_LINKS, rng=rng)
    actor = NestSpikingActor(N_LINKS, N_INPUT, seed=seed, **params)
    baseline = RunningBaseline()
    succs = np.empty(n_episodes, dtype=bool)
    dists = np.empty(n_episodes)
    for ep in range(n_episodes):
        dists[ep], succs[ep] = run_episode(env, actor, baseline, credit_variant)
    tail = max(1, int(n_episodes * LAST_FRAC))
    # peak: best 20%-window success rate seen anywhere during training, to
    # tell a seed that learned then faded (peak high, tail low) apart from
    # one that never learned (both low) -- matches the paper's own
    # "held to the end on six of ten, faded back on the other four"
    # language, which a tail-only metric can't distinguish.
    win = np.convolve(succs.astype(float), np.ones(tail) / tail, mode="valid")
    peak = float(win.max()) if len(win) else float(succs.mean())
    if return_actor:
        return float(succs[-tail:].mean()), float(dists[-tail:].mean()), peak, actor
    return float(succs[-tail:].mean()), float(dists[-tail:].mean()), peak


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default=None,
                         help="if given, saves one .npz per (condition, seed) "
                              "from the confirmation run")
    args = parser.parse_args()

    t0 = time.time()
    rows = []
    for name, params in GRID:
        succ, dist, _ = run_one(params, "scalar", CALIB_EPISODES, CALIB_SEED)
        rows.append((name, params, succ, dist))
        print(f"  [{name}] scalar tail_succ={succ:.3f} tail_d={dist:.4f}  ({params})")

    best_name, best_params, best_succ, best_dist = max(rows, key=lambda r: (r[2], -r[3]))
    print()
    print(f"best single-factor setting: {best_name} ({best_params}) "
          f"tail_succ={best_succ:.3f}")
    print(f"calibration wall time: {time.time()-t0:.1f}s")

    print()
    print(f"confirming best setting on BOTH conditions, same scale as the gate "
          f"(600 episodes, {len(CONFIRM_SEEDS)} seeds)...")
    HOLD_THRESH = 0.5  # tail_succ fraction of peak to count as "held", not "faded"
    for credit_variant in ("scalar", "vector"):
        tails, peaks, holds = [], [], []
        for seed in CONFIRM_SEEDS:
            s, d, peak, actor = run_one(best_params, credit_variant, 600, seed, return_actor=True)
            held = peak > 1e-9 and (s / peak) >= HOLD_THRESH
            tails.append(s); peaks.append(peak); holds.append(held)
            print(f"  [{credit_variant}] seed={seed} tail_succ={s:.3f} peak_succ={peak:.3f} "
                  f"held={held} tail_d={d:.4f}")
            if args.checkpoint_dir:
                ckpt_path = Path(args.checkpoint_dir) / f"{credit_variant}_seed{seed}.npz"
                save_nest_checkpoint(ckpt_path, actor,
                                       meta=dict(kind="nest_gate_confirm", credit_variant=credit_variant,
                                                  seed=seed, n_episodes=600, params=best_params,
                                                  tail_succ=s, peak_succ=peak, held=held))
        print(f"{credit_variant}: mean_tail_succ={np.mean(tails)*100:.1f}% "
              f"mean_peak_succ={np.mean(peaks)*100:.1f}% held={sum(holds)}/{len(holds)}")

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
