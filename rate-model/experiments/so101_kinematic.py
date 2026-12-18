"""Vector vs scalar credit on the REAL SO-101 geometry, kinematic only (no
gravity, no PyBullet physics). Hyperparameters live in
configs/so101_kinematic.py instead of this file. Single joint count
(n_links=3, the real arm's active DOF) -- there is no joint-count sweep
here, the real geometry only has one.

Reuses train.py's run_episode() unchanged (it only calls env.reset()/
env.step()/env.arm.forward_kinematics()/env.arm.jacobian()/
policy.features()/policy.act()/learner.update(), none SO-101-specific).
Does NOT reuse train.py's train() -- that function hardcodes env.py's
PlanarReacherEnv, so train_so101() below builds
env_so101_kinematic.SO101KinematicReacherEnv instead, everything else
identical.

Headline metric is a genuine frozen/greedy eval (deterministic, mu-only
action, no further learning) -- this project's own locked convention --
reported ALONGSIDE the last-100-episode training-tail mean, not instead
of it, so the two are never conflated.
"""
from pathlib import Path

import numpy as np

from credit import REINFORCECredit, VectorCredit
from policy import LinearGaussianPolicy
from train import run_episode
from env_so101_kinematic import SO101KinematicReacherEnv
from checkpoints import save_checkpoint

N_LINKS = 3
FEATURE_DIM = 2 * N_LINKS + 3  # cos(q),sin(q) (3 each) + 3D target
SIGMA = 0.4
ACTION_LIMIT = 1.0
LAST_N = 100


def _make_policy_and_learner(credit_variant, eta, rng):
    policy = LinearGaussianPolicy(N_LINKS, FEATURE_DIM, SIGMA, ACTION_LIMIT, rng)
    if credit_variant == "vector":
        learner = VectorCredit(eta)
    else:
        learner = REINFORCECredit(eta, baseline_alpha=0.05)
    return policy, learner


def train_so101(seed, n_episodes, eta, credit_variant, max_steps, q_step, success_radius):
    rng = np.random.default_rng(seed)
    env = SO101KinematicReacherEnv(rng, max_steps=max_steps, q_step=q_step,
                                    success_radius=success_radius)
    policy, learner = _make_policy_and_learner(credit_variant, eta, rng)
    final_ds = np.empty(n_episodes)
    successes = np.empty(n_episodes, dtype=bool)
    for ep in range(n_episodes):
        final_ds[ep], successes[ep] = run_episode(env, policy, learner, credit_variant)
    return final_ds, successes, policy.w.copy()


def frozen_eval(w, seed, max_steps, q_step, success_radius, n_episodes=200):
    rng = np.random.default_rng(seed)
    env = SO101KinematicReacherEnv(rng, max_steps=max_steps, q_step=q_step,
                                    success_radius=success_radius)
    succs, dists = [], []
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
    return float(np.mean(succs)), float(np.mean(dists))


def calibrate(credit_variant, etas, calib_seeds, n_episodes, max_steps, q_step, success_radius):
    best_eta, best_score = None, -1.0
    for eta in etas:
        tail_succ = []
        for seed in calib_seeds:
            _, s, _ = train_so101(seed, n_episodes, eta, credit_variant, max_steps, q_step,
                                   success_radius)
            tail_succ.append(s[-int(0.2 * n_episodes):].mean())
        score = float(np.mean(tail_succ))
        print(f"  [calib {credit_variant}] eta={eta}: last-20%-tail succ={score:.3f}")
        if score > best_score:
            best_eta, best_score = eta, score
    return best_eta


def run_so101_kinematic(cfg):
    max_steps = cfg.get("max_steps", 100)
    q_step = cfg.get("q_step", 0.08)
    success_radius = cfg.get("success_radius", 0.015)
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    n_frozen_episodes = cfg.get("n_frozen_episodes", 200)

    eta_by_variant = {}
    for credit_variant in ("intended", "vector"):
        eta_by_variant[credit_variant] = calibrate(
            credit_variant, cfg["etas_grid"][credit_variant], cfg["calib_seeds"],
            n_episodes, max_steps, q_step, success_radius)
        print(f"[calib] {credit_variant}: chosen eta={eta_by_variant[credit_variant]}")

    results = {}
    for credit_variant in ("intended", "vector"):
        eta = eta_by_variant[credit_variant]
        tail_succ, tail_d, frozen_succ, frozen_d, weights = [], [], [], [], []
        for seed in seeds:
            d, s, w = train_so101(seed, n_episodes, eta, credit_variant, max_steps, q_step,
                                   success_radius)
            fs, fd = frozen_eval(w, seed=900 + seed, max_steps=max_steps, q_step=q_step,
                                  success_radius=success_radius, n_episodes=n_frozen_episodes)
            tail_succ.append(s[-LAST_N:].mean())
            tail_d.append(d[-LAST_N:].mean())
            frozen_succ.append(fs)
            frozen_d.append(fd)
            weights.append(w)
            print(f"  [{credit_variant}] seed={seed} tail_succ={s[-LAST_N:].mean():.3f} "
                  f"tail_d_mm={1000*d[-LAST_N:].mean():.1f}  FROZEN succ={fs:.3f} d_mm={1000*fd:.1f}")
            if cfg.get("checkpoint_dir"):
                save_checkpoint(
                    Path(cfg["checkpoint_dir"]) / f"{credit_variant}_seed{seed}.npz", w,
                    meta=dict(kind="so101_kinematic", credit_variant=credit_variant, seed=seed,
                               eta=eta, n_episodes=n_episodes, max_steps=max_steps, q_step=q_step,
                               success_radius=success_radius, frozen_succ=fs, frozen_d_mm=1000 * fd))
        results[credit_variant] = dict(
            eta=eta, tail_succ=float(np.mean(tail_succ)), tail_d_mm=float(1000 * np.mean(tail_d)),
            frozen_succ=float(np.mean(frozen_succ)), frozen_d_mm=float(1000 * np.mean(frozen_d)),
            weights=[w.tolist() for w in weights])
        print(f"{credit_variant}: eta={eta} "
              f"tail_succ={np.mean(tail_succ):.3f} tail_d_mm={1000*np.mean(tail_d):.1f}  "
              f"FROZEN_succ={np.mean(frozen_succ):.3f} FROZEN_d_mm={1000*np.mean(frozen_d):.1f} "
              f"({len(seeds)} seeds)")

    if cfg.get("video_episodes"):
        from pybullet_render import record_kinematic_rollout_video
        results["videos"] = {}
        for credit_variant in ("intended", "vector"):
            w = np.array(results[credit_variant]["weights"][0])  # seed=0, not cherry-picked
            video_env = SO101KinematicReacherEnv(np.random.default_rng(1900), max_steps=max_steps,
                                                  q_step=q_step, success_radius=success_radius)
            mp4_path, ep_results = record_kinematic_rollout_video(
                video_env, w, LinearGaussianPolicy.features, cfg["video_dir"],
                label=credit_variant, n_episodes=cfg["video_episodes"])
            n_succ = sum(1 for _, s in ep_results if s)
            print(f"[video] {credit_variant}: {mp4_path} "
                  f"({n_succ}/{len(ep_results)} episodes reached the target)")
            results["videos"][credit_variant] = dict(
                path=str(mp4_path), n_success=n_succ, n_episodes=len(ep_results))

    return results
