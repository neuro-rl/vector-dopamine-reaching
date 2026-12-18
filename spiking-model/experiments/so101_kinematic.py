"""Spiking network on the REAL SO-101 geometry, kinematic only (no
gravity, no physics) -- the spiking-model counterpart to rate-model's
configs/so101_kinematic.py, same real arm (env_so101_kinematic.py's
SO101KinematicReacherEnv, so101_arm.py's real URDF-chain kinematics),
same single-fixed-target task structure, LIFActor instead of the linear
rate policy. Single joint count (n_links=3, the real arm's active DOF)
-- there is no joint-count sweep here, the real geometry only has one.

Reuses train_continuous.py's run_episode() unchanged. Does NOT reuse
train_continuous.py's train() -- that function hardcodes env.py's
PlanarReacherEnv (and assumes a 2D target in its n_input calc), so
train_so101() below builds SO101KinematicReacherEnv directly and sizes
n_input for a 3D target itself.

No literal "frozen" mode exists for this network (no added Gaussian
exploration to turn off -- Poisson input + LIF threshold dynamics IS the
exploration, same as every other spiking-model experiment). "Eval" here
means running without further learning (no apply_update), not
deterministic in the rate-policy sense.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lif_actor import LIFActor, RunningBaseline, encode_input_spikes
from train_continuous import run_episode, features
from env_so101_kinematic import SO101KinematicReacherEnv
from checkpoints import save_checkpoint

N_LINKS = 3
FEATURE_DIM = 2 * N_LINKS + 3  # cos(q),sin(q) (3 each) + 3D target
LAST_N = 100


def _build_actor(rng, m, tau_m, V_th, V_reset, dt, T, tau_pre, tau_post, a_plus, a_minus,
                  w_init_scale, w_min, w_max, decode_gain, action_limit):
    return LIFActor(N_LINKS, FEATURE_DIM, m, rng, tau_m=tau_m, V_th=V_th, V_reset=V_reset,
                     dt=dt, T=T, tau_pre=tau_pre, tau_post=tau_post, a_plus=a_plus,
                     a_minus=a_minus, w_init_scale=w_init_scale, w_min=w_min, w_max=w_max,
                     decode_gain=decode_gain, action_limit=action_limit)


def train_so101(seed, n_episodes, eta, credit_variant, m, max_steps, q_step, success_radius,
                  rate_mid=0.05, rate_gain=0.4, c_cap=1e6, baseline_alpha=0.05,
                  tau_m=20.0, V_th=0.3, V_reset=0.0, dt=1.0, T=50, tau_pre=20.0, tau_post=20.0,
                  a_plus=1.0, a_minus=1.0, w_init_scale=0.1, w_min=-2.0, w_max=2.0,
                  decode_gain=0.5, action_limit=1.0, return_actor=False):
    rng = np.random.default_rng(seed)
    env = SO101KinematicReacherEnv(rng, max_steps=max_steps, q_step=q_step,
                                    success_radius=success_radius)
    actor = _build_actor(rng, m, tau_m, V_th, V_reset, dt, T, tau_pre, tau_post, a_plus, a_minus,
                          w_init_scale, w_min, w_max, decode_gain, action_limit)
    baseline = RunningBaseline(baseline_alpha)
    final_ds = np.empty(n_episodes)
    successes = np.empty(n_episodes, dtype=bool)
    for ep in range(n_episodes):
        final_ds[ep], successes[ep], _ = run_episode(
            env, actor, baseline, eta, rate_mid, rate_gain, c_cap, credit_variant=credit_variant)
    if return_actor:
        return final_ds, successes, actor
    return final_ds, successes


def eval_actor(actor, seed, max_steps, q_step, success_radius, n_episodes,
                rate_mid=0.05, rate_gain=0.4):
    """No further learning (apply_update never called) -- the closest
    analogue this network has to a frozen eval. Exploration itself (the
    spiking stochasticity) is never switched off, it can't be, so this is
    not literally deterministic the way the rate policy's frozen eval is."""
    rng = np.random.default_rng(seed)
    env = SO101KinematicReacherEnv(rng, max_steps=max_steps, q_step=q_step,
                                    success_radius=success_radius)
    succs, dists = [], []
    for _ in range(n_episodes):
        q, target = env.reset()
        success = False
        for _ in range(env.max_steps):
            phi = features(q, target)
            input_spikes = encode_input_spikes(phi, actor.rng, actor.T, actor.dt, rate_mid, rate_gain)
            counts, _, _ = actor.simulate_window(input_spikes)
            action = actor.decode(counts)
            (q, target), r, done, success, info = env.step(action)
            if done:
                break
        succs.append(success)
        dists.append(info["d_now"])
    return float(np.mean(succs)), float(np.mean(dists))


def _calib_job(args):
    """One (eta, calib_seed) training run for calibration -- module-level
    and picklable so ProcessPoolExecutor can dispatch it, same pattern as
    s_exp1_fragility_sweep.py's own _run_one."""
    credit_variant, eta, seed, n_episodes, m, max_steps, q_step, success_radius = args
    _, s = train_so101(seed, n_episodes, eta, credit_variant, m, max_steps, q_step, success_radius)
    return float(s[-int(0.2 * n_episodes):].mean())


def calibrate(credit_variant, etas, calib_seeds, n_episodes, m, max_steps, q_step, success_radius,
              max_workers=20):
    jobs = [(credit_variant, eta, seed, n_episodes, m, max_steps, q_step, success_radius)
            for eta in etas for seed in calib_seeds]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        raw = list(ex.map(_calib_job, jobs))
    best_eta, best_score, idx = None, -1.0, 0
    for eta in etas:
        score = float(np.mean(raw[idx:idx + len(calib_seeds)]))
        idx += len(calib_seeds)
        print(f"  [calib {credit_variant}] eta={eta:.4g}: last-20%-tail succ={score:.3f}")
        if score > best_score:
            best_eta, best_score = eta, score
    return best_eta


def _train_eval_job(args):
    """One (variant, seed) final training + eval run -- returns only
    picklable plain data (floats/arrays), not the LIFActor object itself,
    so this can cross a process boundary cleanly."""
    (credit_variant, eta, seed, n_episodes, m, max_steps, q_step, success_radius,
     n_eval_episodes) = args
    d, s, actor = train_so101(seed, n_episodes, eta, credit_variant, m, max_steps, q_step,
                               success_radius, return_actor=True)
    es, ed = eval_actor(actor, seed=900 + seed, max_steps=max_steps, q_step=q_step,
                         success_radius=success_radius, n_episodes=n_eval_episodes)
    tail_succ, tail_d = float(s[-LAST_N:].mean()), float(d[-LAST_N:].mean())
    return seed, tail_succ, tail_d, es, ed, actor.w.copy(), actor.pref.copy()


def run_so101_kinematic_spiking(cfg):
    m = cfg.get("m", 5)
    max_steps = cfg.get("max_steps", 100)
    q_step = cfg.get("q_step", 0.08)
    success_radius = cfg.get("success_radius", 0.015)
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    n_eval_episodes = cfg.get("n_eval_episodes", 200)
    checkpoint_dir = cfg.get("checkpoint_dir")
    max_workers = cfg.get("max_workers", 20)

    eta_by_variant = {}
    for credit_variant in ("scalar", "vector"):
        eta_by_variant[credit_variant] = calibrate(
            credit_variant, cfg["etas_grid"][credit_variant], cfg["calib_seeds"], n_episodes,
            m, max_steps, q_step, success_radius, max_workers=max_workers)
        print(f"[calib] {credit_variant}: chosen eta={eta_by_variant[credit_variant]}")

    jobs = [(credit_variant, eta_by_variant[credit_variant], seed, n_episodes, m, max_steps,
              q_step, success_radius, n_eval_episodes)
            for credit_variant in ("scalar", "vector") for seed in seeds]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        raw_results = list(ex.map(_train_eval_job, jobs))

    results = {}
    idx = 0
    for credit_variant in ("scalar", "vector"):
        eta = eta_by_variant[credit_variant]
        tail_succ, tail_d, eval_succ, eval_d = [], [], [], []
        for _ in seeds:
            seed, ts, td, es, ed, w, pref = raw_results[idx]
            idx += 1
            tail_succ.append(ts)
            tail_d.append(td)
            eval_succ.append(es)
            eval_d.append(ed)
            print(f"  [{credit_variant}] seed={seed} tail_succ={ts:.3f} "
                  f"tail_d_mm={1000*td:.1f}  EVAL succ={es:.3f} d_mm={1000*ed:.1f}")
            if checkpoint_dir:
                save_checkpoint(
                    Path(checkpoint_dir) / f"{credit_variant}_seed{seed}.npz", w, pref,
                    meta=dict(kind="so101_kinematic_spiking", credit_variant=credit_variant,
                               seed=seed, eta=eta, n_episodes=n_episodes, m=m,
                               max_steps=max_steps, q_step=q_step, success_radius=success_radius,
                               eval_succ=es, eval_d_mm=1000 * ed))
        results[credit_variant] = dict(
            eta=eta, tail_succ=float(np.mean(tail_succ)), tail_d_mm=float(1000 * np.mean(tail_d)),
            eval_succ=float(np.mean(eval_succ)), eval_d_mm=float(1000 * np.mean(eval_d)))
        print(f"{credit_variant}: eta={eta} tail_succ={np.mean(tail_succ):.3f} "
              f"tail_d_mm={1000*np.mean(tail_d):.1f}  EVAL_succ={np.mean(eval_succ):.3f} "
              f"EVAL_d_mm={1000*np.mean(eval_d):.1f} ({len(seeds)} seeds)")

    return results
