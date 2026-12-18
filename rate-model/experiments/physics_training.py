"""Physics-aware training on the real SO-101 geometry, via PyBullet's
actual physics engine (real stepSimulation, real mass/inertia) -- not
the pure-numpy kinematics of so101_kinematic.py. Generalizes the original
gravity-loaded diagnostic so gravity (and, if ever wanted,
torque) is a config parameter instead of hardcoded, letting the exact
same code produce both the original full-gravity result and a
zero-gravity variant -- gravity is the only thing that differs between
those two configs.

Video, when the config asks for it, is NOT the "puppet" renderer
so101_kinematic.py needs (that one has no physics at all to render from)
-- PyBulletPhysicsReacherEnv already captures real frames straight out
of its own stepSimulation() loop (video_dir/video_episodes, see
env_pybullet.py), so this module just passes those through.
"""
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from credit import REINFORCECredit, VectorCredit
from policy import LinearGaussianPolicy
from train import run_episode
from env_pybullet import sample_holdable_targets, PyBulletPhysicsReacherEnv
from checkpoints import save_checkpoint

N_LINKS = 3
FEATURE_DIM = 2 * N_LINKS + 3
ACTION_LIMIT = 1.0


def build_target_pool(torque, n_targets, pool_seed):
    rng = np.random.default_rng(pool_seed)
    t0 = time.time()
    targets, accept_rate, bbox = sample_holdable_targets(n_targets, torque, rng)
    print(f"[target pool] n={n_targets} torque={torque:.3f} N*m accept_rate={accept_rate:.1%} "
          f"build_time={time.time()-t0:.1f}s")
    print(f"[target pool] bbox lo={np.round(bbox[0], 3)} hi={np.round(bbox[1], 3)} (meters, xyz)")
    return targets


def train_condition(credit_variant, seed, n_episodes, eta, target_pool, torque, gravity,
                     max_steps, q_step, success_radius, sigma, baseline_alpha=0.05):
    rng = np.random.default_rng(seed)
    env = PyBulletPhysicsReacherEnv(rng, target_pool, torque, max_steps=max_steps, q_step=q_step,
                                     success_radius=success_radius, gravity=gravity)
    policy = LinearGaussianPolicy(N_LINKS, FEATURE_DIM, sigma, ACTION_LIMIT, rng)
    if credit_variant == "vector":
        learner = VectorCredit(eta)
    else:
        learner = REINFORCECredit(eta, baseline_alpha)
    final_ds = np.empty(n_episodes)
    successes = np.empty(n_episodes, dtype=bool)
    try:
        for ep in range(n_episodes):
            final_ds[ep], successes[ep] = run_episode(env, policy, learner, credit_variant)
    finally:
        env.close()
    return final_ds, successes, policy.w.copy()


def frozen_eval(w, seed, target_pool, torque, gravity, max_steps, q_step, success_radius,
                 n_episodes):
    rng = np.random.default_rng(seed)
    env = PyBulletPhysicsReacherEnv(rng, target_pool, torque, max_steps=max_steps, q_step=q_step,
                                     success_radius=success_radius, gravity=gravity)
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
        env.close()
    return float(np.mean(succs)), float(np.mean(dists))


def calibrate(credit_variant, etas, target_pool, torque, gravity, calib_seeds, n_episodes,
               max_steps, q_step, success_radius, sigma):
    """Same fixed criterion as every other calibration in this repo: mean
    success over the last 20% of episodes, averaged across calibration
    seeds, tiebreak by lower mean final distance."""
    tail = max(1, n_episodes // 5)
    best_eta, best_score, best_tail_d = None, -1.0, np.inf
    for eta in etas:
        succs, dists = [], []
        for seed in calib_seeds:
            final_ds, successes, _ = train_condition(
                credit_variant, seed, n_episodes, eta, target_pool, torque, gravity,
                max_steps, q_step, success_radius, sigma)
            succs.append(successes[-tail:].mean())
            dists.append(final_ds[-tail:].mean())
        mean_succ, mean_d = float(np.mean(succs)), float(np.mean(dists))
        print(f"  [{credit_variant} calib] eta={eta:.4g} tail_succ={mean_succ:.3f} tail_d={mean_d:.4f}")
        if mean_succ > best_score or (mean_succ == best_score and mean_d < best_tail_d):
            best_eta, best_score, best_tail_d = eta, mean_succ, mean_d
    print(f"[{credit_variant}] calibrated eta={best_eta:.4g} (tail_succ={best_score:.3f})")
    return best_eta


def run_physics_training(cfg):
    gravity = cfg["gravity"]
    torque = cfg["torque"]
    max_steps = cfg.get("max_steps", 60)
    q_step = cfg.get("q_step", 0.08)
    success_radius = cfg.get("success_radius", 0.015)
    sigma = cfg.get("sigma", 0.4)
    n_episodes = cfg["n_episodes"]
    n_frozen_episodes = cfg.get("n_frozen_episodes", 200)
    seeds = cfg["seeds"]

    # pool_torque defaults to the rollout torque, but can be pinned
    # separately (e.g. to the real 1.91 N*m) so a run that itself trains
    # with an unconstrained torque still reaches from the SAME target set
    # every other physics_training config uses -- one variable at a time
    # means the targets don't change just because torque did.
    pool_torque = cfg.get("pool_torque", torque)
    target_pool = build_target_pool(pool_torque, cfg.get("n_targets", 300),
                                     cfg.get("pool_seed", 12345))

    eta_by_variant = {}
    for credit_variant in ("intended", "vector"):
        eta_by_variant[credit_variant] = calibrate(
            credit_variant, cfg["etas_grid"][credit_variant], target_pool, torque, gravity,
            cfg["calib_seeds"], cfg.get("calib_episodes", 300), max_steps, q_step,
            success_radius, sigma)

    results = {}
    for credit_variant in ("intended", "vector"):
        eta = eta_by_variant[credit_variant]
        tail_succ, tail_d, frozen_succ, frozen_d = [], [], [], []
        for seed in seeds:
            d, s, w = train_condition(credit_variant, seed, n_episodes, eta, target_pool, torque,
                                       gravity, max_steps, q_step, success_radius, sigma)
            tail = max(1, n_episodes // 10)
            fs, fd = frozen_eval(w, seed=900 + seed, target_pool=target_pool, torque=torque,
                                  gravity=gravity, max_steps=max_steps, q_step=q_step,
                                  success_radius=success_radius, n_episodes=n_frozen_episodes)
            tail_succ.append(s[-tail:].mean())
            tail_d.append(d[-tail:].mean())
            frozen_succ.append(fs)
            frozen_d.append(fd)
            print(f"  [{credit_variant}] seed={seed} tail_succ={s[-tail:].mean():.3f} "
                  f"tail_d_mm={1000*d[-tail:].mean():.1f}  FROZEN succ={fs:.3f} d_mm={1000*fd:.1f}")
            if cfg.get("checkpoint_dir"):
                save_checkpoint(
                    Path(cfg["checkpoint_dir"]) / f"{credit_variant}_seed{seed}.npz", w,
                    meta=dict(kind="physics_training", credit_variant=credit_variant, seed=seed,
                               eta=eta, n_episodes=n_episodes, max_steps=max_steps, q_step=q_step,
                               success_radius=success_radius, sigma=sigma, torque=torque,
                               gravity=gravity, target_pool=[list(t) for t in target_pool],
                               frozen_succ=fs, frozen_d_mm=1000 * fd))
        results[credit_variant] = dict(
            eta=eta, tail_succ=float(np.mean(tail_succ)), tail_d_mm=float(1000 * np.mean(tail_d)),
            frozen_succ=float(np.mean(frozen_succ)), frozen_d_mm=float(1000 * np.mean(frozen_d)))
        print(f"{credit_variant}: eta={eta} gravity={gravity} "
              f"tail_succ={np.mean(tail_succ):.3f} tail_d_mm={1000*np.mean(tail_d):.1f}  "
              f"FROZEN_succ={np.mean(frozen_succ):.3f} FROZEN_d_mm={1000*np.mean(frozen_d):.1f} "
              f"({len(seeds)} seeds)")

    if cfg.get("video_episodes"):
        # Real physics video -- straight from PyBulletPhysicsReacherEnv's
        # own stepSimulation() loop, not a kinematic puppet, since this
        # env already simulates everything the video should show.
        results["videos"] = {}
        for credit_variant in ("intended", "vector"):
            eta = eta_by_variant[credit_variant]
            _, _, w = train_condition(credit_variant, seeds[0], n_episodes, eta, target_pool,
                                       torque, gravity, max_steps, q_step, success_radius, sigma)
            rng = np.random.default_rng(1900)
            env = PyBulletPhysicsReacherEnv(
                rng, target_pool, torque, max_steps=max_steps, q_step=q_step,
                success_radius=success_radius, gravity=gravity,
                video_dir=str(Path(cfg["video_dir"]) / f"frames_{credit_variant}"),
                video_episodes=cfg["video_episodes"])
            ep_results = []
            try:
                for _ in range(cfg["video_episodes"]):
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
            n_succ = sum(1 for _, s in ep_results if s)
            frame_dir = Path(cfg["video_dir"]) / f"frames_{credit_variant}"
            out_mp4 = Path(cfg["video_dir"]) / f"{credit_variant}.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-framerate", "20", "-pattern_type", "glob",
                "-i", str(frame_dir / "*.png"), "-pix_fmt", "yuv420p", str(out_mp4),
            ], check=True, capture_output=True)
            shutil.rmtree(frame_dir)
            print(f"[video] {credit_variant}: {out_mp4} "
                  f"({n_succ}/{len(ep_results)} episodes reached the target)")
            results["videos"][credit_variant] = dict(
                path=str(out_mp4), n_success=n_succ, n_episodes=len(ep_results))

    return results
