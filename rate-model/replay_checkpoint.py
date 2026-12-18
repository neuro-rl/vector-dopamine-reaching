"""Reload a saved checkpoint (checkpoints.py, written automatically by
so101_kinematic/physics_training runs) and run a frozen evaluation
and/or render a demo video from it -- with NO retraining. The standalone
counterpart to the checkpointing every run now does: a checkpoint is
self-contained (weights + every env param used to produce it, including
the target pool for physics_training), so this only needs the .npz file,
not the original run's config.

    python replay_checkpoint.py runs/<run>/checkpoints/vector_seed0.npz --eval
    python replay_checkpoint.py runs/<run>/checkpoints/vector_seed100.npz --video out/
"""
import argparse
from pathlib import Path

import numpy as np

from checkpoints import load_checkpoint
from policy import LinearGaussianPolicy

ACTION_LIMIT = 1.0


def _frozen_eval(env_factory, w, n_episodes):
    env = env_factory()
    succs, dists = [], []
    try:
        for _ in range(n_episodes):
            q, target = env.reset()
            for _ in range(env.max_steps):
                phi = LinearGaussianPolicy.features(q, target)
                a = np.clip(w @ phi, -ACTION_LIMIT, ACTION_LIMIT)
                (q, target), r, done, success, info = env.step(a)
                if done:
                    break
            succs.append(success)
            dists.append(info["d_now"])
    finally:
        if hasattr(env, "close"):
            env.close()
    return float(np.mean(succs)), float(np.mean(dists))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="path to a .npz checkpoint file")
    ap.add_argument("--eval", action="store_true", help="run a frozen evaluation")
    ap.add_argument("--n-eval-episodes", type=int, default=200)
    ap.add_argument("--video", type=str, default=None, help="directory to render a demo video into")
    ap.add_argument("--n-video-episodes", type=int, default=6)
    ap.add_argument("--eval-seed", type=int, default=None,
                     help="defaults to the checkpoint's own original evaluation seed "
                          "(900 + meta['seed'], the same seed so101_kinematic.py/"
                          "physics_training.py used for frozen_eval when the checkpoint "
                          "was written) -- pass an explicit value here for an "
                          "independent-seed evaluation")
    args = ap.parse_args()

    w, meta = load_checkpoint(args.checkpoint)
    eval_seed = args.eval_seed if args.eval_seed is not None else 900 + meta["seed"]
    print(f"loaded checkpoint: {meta['kind']} credit_variant={meta['credit_variant']} "
          f"seed={meta['seed']} eta={meta['eta']}  (eval_seed={eval_seed}"
          f"{', override' if args.eval_seed is not None else ', checkpoint default'})")

    if meta["kind"] == "so101_kinematic":
        from env_so101_kinematic import SO101KinematicReacherEnv

        def env_factory(video_dir=None, video_episodes=None):
            return SO101KinematicReacherEnv(
                np.random.default_rng(eval_seed), max_steps=meta["max_steps"],
                q_step=meta["q_step"], success_radius=meta["success_radius"])

    elif meta["kind"] == "physics_training":
        from env_pybullet import PyBulletPhysicsReacherEnv
        target_pool = [np.array(t) for t in meta["target_pool"]]

        def env_factory(video_dir=None, video_episodes=None):
            return PyBulletPhysicsReacherEnv(
                np.random.default_rng(eval_seed), target_pool, meta["torque"],
                max_steps=meta["max_steps"], q_step=meta["q_step"],
                success_radius=meta["success_radius"], gravity=meta["gravity"],
                video_dir=video_dir, video_episodes=video_episodes)

    else:
        raise SystemExit(f"unknown checkpoint kind: {meta['kind']!r}")

    if args.eval or not args.video:
        succ, dist = _frozen_eval(env_factory, w, args.n_eval_episodes)
        print(f"frozen eval ({args.n_eval_episodes} episodes): succ={succ:.3f} d_mm={1000*dist:.1f}")

    if args.video:
        out_dir = Path(args.video)
        label = f"{meta['credit_variant']}_seed{meta['seed']}_replay"
        if meta["kind"] == "so101_kinematic":
            from pybullet_render import record_kinematic_rollout_video
            mp4_path, ep_results = record_kinematic_rollout_video(
                env_factory(), w, LinearGaussianPolicy.features, out_dir, label,
                n_episodes=args.n_video_episodes)
        else:
            import shutil
            import subprocess
            frame_dir = out_dir / f"frames_{label}"
            env = env_factory(video_dir=str(frame_dir), video_episodes=args.n_video_episodes)
            ep_results = []
            try:
                for _ in range(args.n_video_episodes):
                    q, target = env.reset()
                    success = False
                    for _ in range(env.max_steps):
                        phi = LinearGaussianPolicy.features(q, target)
                        a = np.clip(w @ phi, -ACTION_LIMIT, ACTION_LIMIT)
                        (q, target), r, done, success, info = env.step(a)
                        if done:
                            break
                    ep_results.append((info["d_now"], success))
            finally:
                env.close()
            mp4_path = out_dir / f"{label}.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-framerate", "20", "-pattern_type", "glob",
                "-i", str(frame_dir / "*.png"), "-pix_fmt", "yuv420p", str(mp4_path),
            ], check=True, capture_output=True)
            shutil.rmtree(frame_dir)
        n_succ = sum(1 for _, s in ep_results if s)
        print(f"video: {mp4_path} ({n_succ}/{len(ep_results)} episodes reached the target)")


if __name__ == "__main__":
    main()
