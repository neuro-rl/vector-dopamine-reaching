"""GATE test for the real-NEST spiking actor (nest_actor.py): does it
learn at ALL, at a low joint count, before any full sweep is attempted.
This is exactly where the project's earlier NEST-free spiking attempt
died (floor noise, 0.1-2.8% success, every joint count) -- so run this
gate first; only commit to a fresh eta calibration + full 2-6 sweep if
it clears the floor here.

Reuses env.py/credit.py unchanged (same abstract arm, same
joint_error_direction geometry signal) -- only the actor is new.
"""
import numpy as np

from env import PlanarReacherEnv
from credit import joint_error_direction
from nest_actor import NestSpikingActor, encode_rates_hz


def features(q, target):
    """Duplicated verbatim from spiking-model/train_continuous.py --
    same convention as this repo's other small shared pieces (env.py,
    credit.py), kept self-contained here rather than importing across
    model directories."""
    return np.concatenate([np.cos(q), np.sin(q), target])

ACTIVATE_MS = 50.0
REWARD_MS = 20.0
SETTLE_MS = 5.0


class RunningBaseline:
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.value = 0.0

    def update(self, x):
        self.value += self.alpha * (x - self.value)


def run_episode(env, actor, baseline, credit_variant):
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
    # Restored: missing from every committed caller of this
    # function (run_gate, n_exp1_nest_calibrate.py's run_one) -- confirmed via
    # grep, the EMA baseline tracker (nest_actor.py's update_baseline_ema)
    # was never called anywhere in this file's history, despite being the
    # fix credited (project memory) with clearing the floor for
    # this network. Without it, both conditions floor at 0% at full scale
    # (confirmed directly, scratchpad/nest_calibrate_rerun.log). With it,
    # vector shows real transient learning and scalar stays flat
    # (scratchpad/verify_gate_with_ema.log) -- the saved validated run
    # must have included this call; it was lost when this file was
    # rewritten into nest-model/, not something tuned or invented here.
    # Same alpha=0.1 default so101_kinematic.py already uses.
    actor.update_baseline_ema(alpha=0.1)
    return info["d_now"], success


def run_gate(cfg):
    n_links = cfg.get("n_links", 2)
    n_episodes = cfg["n_episodes"]
    seeds = cfg["seeds"]
    actor_kwargs = cfg.get("actor_kwargs", {})
    n_input = 2 * n_links + 2
    last_n = cfg.get("last_n", 100)

    results = {}
    for credit_variant in ("scalar", "vector"):
        tail_succ, tail_d = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            env = PlanarReacherEnv(n_links, rng=rng)
            actor = NestSpikingActor(n_links, n_input, seed=seed, **actor_kwargs)
            baseline = RunningBaseline()
            succs = np.empty(n_episodes, dtype=bool)
            dists = np.empty(n_episodes)
            for ep in range(n_episodes):
                dists[ep], succs[ep] = run_episode(env, actor, baseline, credit_variant)
            tail_succ.append(succs[-last_n:].mean())
            tail_d.append(dists[-last_n:].mean())
            print(f"  [{credit_variant}] seed={seed} tail_succ={succs[-last_n:].mean():.3f} "
                  f"tail_d={dists[-last_n:].mean():.4f}")
        results[credit_variant] = dict(tail_succ=float(np.mean(tail_succ)),
                                         tail_d=float(np.mean(tail_d)))
        print(f"{credit_variant}: mean_tail_succ={np.mean(tail_succ):.3f} "
              f"mean_tail_d={np.mean(tail_d):.4f} ({len(seeds)} seeds)")

    print()
    print("GATE criterion: does either condition clear floor noise (~0.1-2.8% success, "
          "the earlier spiking attempt's result)?")
    for credit_variant in ("scalar", "vector"):
        s = results[credit_variant]["tail_succ"] * 100
        print(f"  {credit_variant}: {s:.1f}% -- "
              f"{'CLEARS floor, proceed to full sweep' if s > 10.0 else 'at/near floor, gate NOT passed'}")

    return results
