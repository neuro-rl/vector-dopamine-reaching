"""Frozen evaluation of nest_gate_confirm checkpoints (experiments/
n_exp1_nest_calibrate.py's --checkpoint-dir output): load trained weights,
call actor.freeze_plasticity() (A_plus=A_minus=0 on every dopsyn/adopsyn
synapse model, so nest.Run cannot change weights regardless of spikes or
dopamine), then roll out a fresh, training-independent eval seed with NO
further learning. Same action path as training -- reuses nest_gate.py's
own run_episode() unchanged (encode -> mark_window_start -> activate ->
decode -> step -> deliver_dopamine -> reward window -> settle window ->
update_baseline_ema), since freeze_plasticity() already makes the
dopamine/eligibility side of that path inert; this script does not
re-derive a separate "no-op" episode loop.

Eval seed: 900 + the checkpoint's own training seed, the same frozen-eval
seed convention already used by rate-model/replay_checkpoint.py (NOT the
bare training seed, which spiking-model's replay_checkpoint.py uses --
chosen here, over that alternative, because this eval seed also reseeds
the NEST kernel itself (every Poisson input/background draw, not just the
env's start-configuration draw), so reusing the bare training seed would
replay the exact same stochastic spike trains the checkpoint was trained
on, not an independent rollout.

    micromamba run -n snn310 python frozen_eval.py runs/<run_dir> [--n-episodes 200]

Writes <run_dir>/frozen_eval/result.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from env import PlanarReacherEnv
from nest_actor import NestSpikingActor
from nest_checkpoints import load_nest_checkpoint
from experiments.nest_gate import run_episode, RunningBaseline

N_LINKS = 2
N_INPUT = 2 * N_LINKS + 2
EVAL_SEED_OFFSET = 900


def build_frozen_actor(weights, meta, eval_seed):
    actor = NestSpikingActor(N_LINKS, N_INPUT, seed=eval_seed, **meta["params"])
    actor.set_weights(weights)
    actor.freeze_plasticity()
    return actor


def frozen_eval_one(checkpoint_path, n_episodes, verify=False):
    weights, meta = load_nest_checkpoint(checkpoint_path)
    seed = meta["seed"]
    eval_seed = EVAL_SEED_OFFSET + seed
    actor = build_frozen_actor(weights, meta, eval_seed)

    before = None
    if verify:
        before = {k: v.copy() for k, v in actor.get_weights().items() if k != "_b_ema"}

    rng = np.random.default_rng(eval_seed)
    env = PlanarReacherEnv(N_LINKS, rng=rng)
    baseline = RunningBaseline()
    succs = np.empty(n_episodes, dtype=bool)
    dists = np.empty(n_episodes)
    for ep in range(n_episodes):
        dists[ep], succs[ep] = run_episode(env, actor, baseline, meta["credit_variant"])

    verify_result = None
    if verify:
        after = {k: v.copy() for k, v in actor.get_weights().items() if k != "_b_ema"}
        diffs = {k: float(np.max(np.abs(after[k] - before[k]))) for k in before}
        verify_result = dict(max_abs_weight_change=diffs,
                              all_unchanged=all(v == 0.0 for v in diffs.values()))

    return dict(
        checkpoint=checkpoint_path.name, credit_variant=meta["credit_variant"],
        train_seed=seed, eval_seed=eval_seed, n_episodes=n_episodes,
        frozen_succ=float(succs.mean()), mean_d=float(dists.mean()),
        sem_d=float(dists.std(ddof=1) / np.sqrt(n_episodes)),
        verify=verify_result,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--n-episodes", type=int, default=200)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    out_dir = run_dir / "frozen_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = sorted(ckpt_dir.glob("*_seed*.npz"))
    if not checkpoints:
        raise SystemExit(f"no checkpoints found under {ckpt_dir}")

    # Weight-unchanged verification runs on EVERY checkpoint, not just the
    # first -- the before/after snapshot and diff are cheap (a handful of
    # small per-connection arrays), so there is no reason to extrapolate
    # the invariant from one checkpoint to the rest instead of checking
    # it directly on each one. A prior version of this script only set
    # verify=True on checkpoints[0] and trusted that freeze_plasticity()
    # being identical code for every checkpoint made the other 19 safe by
    # construction; that is a plausible argument, not a verification, so
    # it is no longer how this script works.
    print(f"=== VERIFICATION: no weight change under freeze_plasticity() "
          f"(all {len(checkpoints)} checkpoints, {args.n_episodes} episodes each) ===")
    results = []
    for ckpt in checkpoints:
        r = frozen_eval_one(ckpt, args.n_episodes, verify=True)
        results.append(r)
        if not r["verify"]["all_unchanged"]:
            raise SystemExit(f"VERIFICATION FAILED on {ckpt.name}: weights changed during "
                              f"frozen eval -- {r['verify']['max_abs_weight_change']}. Aborting; "
                              f"not writing result.json.")
        print(f"[{ckpt.name}] VERIFIED unchanged  frozen_succ={r['frozen_succ']*100:.1f}% "
              f"mean_d={r['mean_d']:.4f} sem_d={r['sem_d']:.4f} eval_seed={r['eval_seed']}")
        sys.stdout.flush()
    print(f"\nVERIFICATION PASSED on all {len(checkpoints)} checkpoints: every dopsyn/adopsyn "
          f"weight array is bit-identical before vs. after its frozen rollout.\n")

    with open(out_dir / "result.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_dir / 'result.json'}")


if __name__ == "__main__":
    main()
