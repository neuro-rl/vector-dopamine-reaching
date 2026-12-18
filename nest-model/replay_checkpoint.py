"""Reload a saved NEST checkpoint (nest_checkpoints.py, written by
experiments/n_exp1_nest_calibrate.py's confirmation run) and render a frozen
demo video from it -- with NO retraining (actor.freeze_plasticity()
before the rollout: A_plus=A_minus=0 on every dopsyn/adopsyn synapse
model, so nest.Run cannot change weights regardless of spikes). The
abstract-arm counterpart to make_demo_video.py, which does the same
thing for the real-SO-101-geometry demo instead.

    python replay_checkpoint.py runs/<run>/checkpoints/vector_seed1.npz --video runs/<run>/videos

Only "nest_gate_confirm" checkpoints are supported (n_links=2, the only
task these checkpoints were ever trained on) -- see n_exp1_nest_calibrate.py.
"""
import argparse
from pathlib import Path

import numpy as np

from nest_actor import NestSpikingActor
from nest_checkpoints import load_nest_checkpoint
from spike_video import render_nest_gate_video

N_LINKS = 2
N_INPUT = 2 * N_LINKS + 2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="path to a .npz saved by experiments/n_exp1_nest_calibrate.py")
    ap.add_argument("--video", required=True, help="directory to render a demo video into")
    ap.add_argument("--n-video-episodes", type=int, default=4)
    args = ap.parse_args()

    weights, meta = load_nest_checkpoint(args.checkpoint)
    print(f"loaded checkpoint: {meta['kind']} credit_variant={meta['credit_variant']} "
          f"seed={meta['seed']} tail_succ={meta['tail_succ']:.3f} peak_succ={meta['peak_succ']:.3f} "
          f"held={meta['held']}")
    if meta["kind"] != "nest_gate_confirm":
        raise SystemExit(f"unsupported checkpoint kind: {meta['kind']!r} -- only "
                          f"nest_gate_confirm checkpoints (the abstract 2-joint GATE task) are "
                          f"supported here; for the real-SO-101-geometry demo, use make_demo_video.py")

    actor = NestSpikingActor(N_LINKS, N_INPUT, seed=meta["seed"], **meta["params"])
    actor.set_weights(weights)
    actor.freeze_plasticity()

    label = f"{meta['credit_variant']}_seed{meta['seed']}_replay"
    mp4_path, results = render_nest_gate_video(
        actor, N_LINKS, args.video, label, n_episodes=args.n_video_episodes,
        reward_scale=meta["params"].get("reward_scale", 400.0),
        credit_variant=meta["credit_variant"], seed=meta["seed"])
    n_succ = sum(1 for _, s in results if s)
    print(f"video: {mp4_path} ({n_succ}/{len(results)} episodes reached the target)")


if __name__ == "__main__":
    main()
