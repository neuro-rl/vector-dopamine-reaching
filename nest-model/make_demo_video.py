"""CLI: render a demo video of a trained NEST actor's checkpoint reaching
a GIVEN target on the real SO-101 geometry, with real spikes (D1/D2/DA
per joint) shown alongside the arm. Loads weights saved by
experiments/so101_kinematic.py (via nest_checkpoints.save_nest_checkpoint),
rebuilds an identical-topology actor, restores its learned weights and
EMA baseline, freezes plasticity (no further learning during the demo),
and rolls out a frozen episode or two at the requested target.

Usage (run from inside nest-model/):

    python make_demo_video.py --checkpoint runs/_latest_so101/checkpoints/vector_seed11.npz \\
        --target 0.25 0.05 0.18 --out runs/_latest_so101/videos --label reach_demo

Omit --target to use the task's own default (center of the real SO-101
target box, same default experiments/so101_kinematic.py trained on).
"""
import argparse
from pathlib import Path

import numpy as np

from nest_actor import NestSpikingActor
from nest_checkpoints import load_nest_checkpoint
from spike_video import render_nest_so101_video


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                       formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="path to a .npz saved by "
                         "experiments/so101_kinematic.py")
    parser.add_argument("--target", type=float, nargs=3, default=None,
                         metavar=("X", "Y", "Z"),
                         help="3D target position (meters, SO-101 base frame). "
                              "Omit for the task's default target.")
    parser.add_argument("--n-episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--window-ms", type=float, default=600.0,
                         help="sliding spike-raster window width")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--out", default="runs/_latest_so101/videos")
    parser.add_argument("--label", default="demo")
    parser.add_argument("--seed", type=int, default=0, help="rollout seed (start pose jitter "
                         "+ Poisson encoding), independent of the checkpoint's training seed")
    args = parser.parse_args()

    weights, meta = load_nest_checkpoint(args.checkpoint)
    print(f"loaded checkpoint: {meta}")
    n_links = meta["n_links"]
    n_input = 2 * n_links + 3  # cos(q),sin(q) (n_links each) + 3D target

    actor = NestSpikingActor(n_links, n_input, seed=meta["seed"],
                              da_tonic_weight=150.0, da_reward_weight=600.0)
    actor.set_weights(weights)
    actor.freeze_plasticity()

    target = np.array(args.target) if args.target is not None else None
    mp4, results = render_nest_so101_video(
        actor, out_dir=args.out, label=args.label, target=target,
        n_episodes=args.n_episodes, window_ms=args.window_ms, fps=args.fps,
        max_steps=args.max_steps, seed=args.seed)

    print(f"video: {mp4}")
    for i, (d_now, success) in enumerate(results):
        print(f"  episode {i}: final_dist={d_now:.4f}  success={success}")


if __name__ == "__main__":
    main()
