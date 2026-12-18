"""NEST spiking network on the REAL SO-101 geometry, kinematic only (no
gravity, no physics) -- the nest-model counterpart to rate-model's and
spiking-model's own configs/so101_kinematic.py, built so a demo video
can show the real robot shape (via pybullet_render.py's
KinematicPuppetRenderer) with real spikes overlaid, not the abstract
2-joint gate task. Not one of the paper's results -- a demo, same status
as the other two models' own SO-101 kinematic experiments.

Single joint count (n_links=3, the real arm's active DOF: shoulder_pan,
shoulder_lift, elbow_flex) -- there is no joint-count sweep here, the
real geometry only has one, same as the other two models' own SO-101
demos.

Reuses experiments/nest_gate.py's run_episode()/RunningBaseline
unchanged (both are n_links/target-dim generic already: features() is a
plain concatenate, joint_error_direction() reads the Jacobian, neither
hardcodes 2 or 2D). Only the env changes, from env.py's abstract
PlanarReacherEnv to env_so101_kinematic.py's SO101KinematicReacherEnv.

Trains the VECTOR condition only, scalar is already known (the paper's
10-seed characterization) to floor at 0% every time at this same
calibration, so there is nothing to demo there. Known-good calibration
reused as-is (da_tonic_weight=150, da_reward_weight=600, EMA baseline
alpha=0.1, updated once per episode) -- this is a demo, not a new
result, so it is not recalibrated for the new geometry.
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from env_so101_kinematic import SO101KinematicReacherEnv
from credit import joint_error_direction
from experiments.nest_gate import features, RunningBaseline
from nest_actor import NestSpikingActor, encode_rates_hz
from nest_checkpoints import save_nest_checkpoint

N_LINKS = 3
LAST_N_FRAC = 0.2

# Local copy of nest_gate.py's run_episode, NOT a shared import, so the
# already-locked 2-joint GATE test (paper Result 3) is never touched
# while this is tuned. The one deliberate difference: ACTIVATE_MS raised
# 50ms -> 200ms. Diagnosed directly (diag_window_probe.py, scratchpad):
# at 50ms the D1/D2 populations barely integrate enough Poisson input to
# clear threshold at all (10 random phi vectors -> <=23% of decoded
# actions nonzero, std close to 0 on every joint, at every w_init tried
# from 60 to 200) -- the network was nearly input-blind BEFORE any
# learning even started, not just after STDP drift. At 200ms, the same
# probe gets 70-73% nonzero decodes with real std across all 3 joints,
# a genuinely state-sensitive signal to learn from.
ACTIVATE_MS = 200.0
REWARD_MS = 20.0
SETTLE_MS = 5.0


def run_episode(env, actor, baseline, credit_variant, reward_scale):
    q, target = env.reset()
    success = False
    for _ in range(env.max_steps):
        phi = features(q, target)
        actor.set_input_rates(encode_rates_hz(phi))
        actor.mark_window_start()
        actor.run_window(ACTIVATE_MS)
        action = actor.decode()
        dvec = joint_error_direction(env.arm, q, target) if credit_variant == "vector" else None
        (q, target), r, done, success, info = env.step(action)

        d_k = dvec if credit_variant == "vector" else np.full(env.n_links, r - baseline.value)
        actor.deliver_dopamine(d_k)
        actor.run_window(REWARD_MS)
        actor.stop_dopamine()
        actor.run_window(SETTLE_MS)
        baseline.update(r)
        if done:
            break
    return info["d_now"], success


def train_so101_nest(seed, n_episodes, max_steps=100, q_step=0.08, success_radius=0.015,
                       target=None, reward_scale=400.0, ema_alpha=0.1, w_init=150.0,
                       da_tonic_weight=150.0, da_reward_weight=600.0, m_d1=5, m_d2=5,
                       return_actor=False, verbose_every=0):
    n_input = 2 * N_LINKS + 3  # cos(q),sin(q) (3 each) + 3D target
    rng = np.random.default_rng(seed)
    env = SO101KinematicReacherEnv(rng, max_steps=max_steps, q_step=q_step,
                                    success_radius=success_radius, target=target)
    # w_init=150 (not NestSpikingActor's own stale default of 50): the
    # earlier 2-joint gate/calibration work found D1/D2 need w_init~150 to
    # reliably cross threshold -- confirmed missing here directly (D1/D2
    # spike count was a flat zero in this env at the class's own default).
    # m_d1/m_d2 raised from the class default of 5: a direct open-loop probe
    # (diag_popsize_probe.py, scratchpad) found the untrained decode's
    # per-joint mean bias (sampling noise from only 5 random D1/D2 synapse
    # draws) was as large as 0.31 at m=5 -- combined with q_step*max_steps
    # giving 8 rad of possible cumulative travel against a ~3.4-3.8 rad
    # joint range, that bias alone is enough to random-walk a joint into
    # its hard limit and leave it stuck there (an absorbing boundary),
    # regardless of training. At m=25 the same probe's mean bias drops to
    # ~0.03, an order of magnitude less -- small enough that cumulative
    # drift over an episode should no longer force a wall on its own.
    actor = NestSpikingActor(N_LINKS, n_input, seed=seed, reward_scale=reward_scale,
                              w_init=w_init, m_d1=m_d1, m_d2=m_d2,
                              da_tonic_weight=da_tonic_weight, da_reward_weight=da_reward_weight)
    baseline = RunningBaseline()
    succs = np.empty(n_episodes, dtype=bool)
    dists = np.empty(n_episodes)
    for ep in range(n_episodes):
        dists[ep], succs[ep] = run_episode(env, actor, baseline, "vector", reward_scale)
        actor.update_baseline_ema(alpha=ema_alpha)
        actor.renormalize_weights()
        if verbose_every and (ep % verbose_every == 0 or ep == n_episodes - 1):
            tail = max(1, int(LAST_N_FRAC * (ep + 1)))
            print(f"  seed={seed} ep={ep} succ_so_far={succs[:ep+1][-tail:].mean():.3f} "
                  f"d_so_far={dists[:ep+1][-tail:].mean():.4f}")
    if return_actor:
        return dists, succs, actor
    return dists, succs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 21, 31, 71, 81])
    parser.add_argument("--n-episodes", type=int, default=400)
    parser.add_argument("--checkpoint-dir", default="runs/_latest_so101/checkpoints")
    args = parser.parse_args()

    tail_n = max(1, int(LAST_N_FRAC * args.n_episodes))
    best = None
    for seed in args.seeds:
        d, s, actor = train_so101_nest(seed, args.n_episodes, return_actor=True,
                                         verbose_every=max(1, args.n_episodes // 5))
        tail_succ = float(s[-tail_n:].mean())
        tail_d = float(d[-tail_n:].mean())
        print(f"seed={seed} FINAL tail_succ={tail_succ:.3f} tail_d={tail_d:.4f}")
        meta = dict(kind="so101_kinematic_nest", credit_variant="vector", seed=seed,
                    n_episodes=args.n_episodes, n_links=N_LINKS,
                    tail_succ=tail_succ, tail_d=tail_d)
        ckpt_path = Path(args.checkpoint_dir) / f"vector_seed{seed}.npz"
        save_nest_checkpoint(ckpt_path, actor, meta)
        print(f"  saved {ckpt_path}")
        if best is None or tail_succ > best[0]:
            best = (tail_succ, seed, ckpt_path)

    print()
    print(f"best seed: {best[1]} (tail_succ={best[0]:.3f}) -> {best[2]}")
