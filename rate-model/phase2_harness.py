"""Shared frozen-eval harness for the E1-E6 battery.

One protocol, reused by every experiment in this battery: a greedy
(noise-off) rollout to the FULL step cap (terminate_on_success=False),
so both success and post-contact held fraction can be measured from the
same run, same RNG-offset convention (900+seed) every prior gate script
in this repo already uses (test_vector_proximity_gate.py). Any
action-producing function can be plugged in -- a trained weight matrix,
a hand-built Jacobian controller, a mismatched-model controller -- via
`act_fn_factory(env) -> act_fn(q, target) -> raw_action`. The optional
proximity gate is applied centrally here (same formula as
test_vector_proximity_gate.py: gate(dist) = clip(dist/d_stop, 0, 1)) so
every method in the battery is gated identically, not per-method.
"""
import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy

NEAR_MULT = 3.0


def rollout_episodes(n_links, seed, act_fn_factory, terminate_on_success,
                      n_episodes=150, d_stop=None, **env_kwargs):
    env_rng = np.random.default_rng(900 + seed)
    env = PlanarReacherEnv(n_links, rng=env_rng, terminate_on_success=terminate_on_success,
                           **env_kwargs)
    act_fn = act_fn_factory(env)
    episodes = []
    for _ in range(n_episodes):
        q, target = env.reset()
        dists, actions = [], []
        success = False
        for _ in range(env.max_steps):
            a_raw = act_fn(q, target)
            if d_stop is not None:
                dist_now = np.linalg.norm(env.arm.forward_kinematics(q) - target)
                gate = np.clip(dist_now / d_stop, 0.0, 1.0)
                a = a_raw * gate
            else:
                a = a_raw
            (q, target), r, done, success, info = env.step(a)
            dists.append(info["d_now"])
            actions.append(a.copy())
            if done:
                break
        episodes.append(dict(dists=np.array(dists), actions=np.array(actions),
                              success=success, success_radius=env.arm.success_radius))
    return episodes


def measure(n_links, seed, act_fn_factory, d_stop=None, n_episodes=150, **env_kwargs):
    """succ: % of episodes that ever reach the target (terminate_on_success=True
    rollout). held_frac: mean, over episodes that touched the target at least
    once, of the fraction of post-first-contact steps still inside the target
    radius (terminate_on_success=False rollout, full step cap). dist_mean:
    mean final distance under the terminate_on_success=True rollout."""
    eval_real = rollout_episodes(n_links, seed, act_fn_factory, terminate_on_success=True,
                                  n_episodes=n_episodes, d_stop=d_stop, **env_kwargs)
    succ = float(np.mean([ep["success"] for ep in eval_real])) * 100.0
    dist_mean = float(np.mean([ep["dists"][-1] for ep in eval_real]))

    eval_full = rollout_episodes(n_links, seed, act_fn_factory, terminate_on_success=False,
                                  n_episodes=n_episodes, d_stop=d_stop, **env_kwargs)
    held = []
    for ep in eval_full:
        d, radius = ep["dists"], ep["success_radius"]
        if (d < radius).any():
            first_hit = int(np.argmax(d < radius))
            held.append((d[first_hit:] < radius).mean())
    held_frac = float(np.nanmean(held)) if held else float("nan")
    return dict(succ=succ, held_frac=held_frac, dist_mean=dist_mean, n_touched=len(held))


def policy_factory(policy):
    """Moved here from experiments/phase2_e10_noise_sensitivity.py (now
    retired) since experiments/r_exp21_lambda_gate.py depends on this
    and evaluate() below too, and both are generic enough to belong in
    the shared harness rather than one experiment module importing
    another's leftovers."""
    def factory(env):
        def act_fn(q, target):
            phi = LinearGaussianPolicy.features(q, target)
            return policy.act_frozen(phi)
        return act_fn
    return factory


def evaluate(n_links, seed, policy, link_length, n_eval_episodes):
    """measure() plus two extra diagnostics (min distance reached, steps
    to a NEAR_MULT*success_radius threshold) from the same full
    (terminate_on_success=False) rollout, no extra rollout needed."""
    pf = policy_factory(policy)
    m = measure(n_links, seed, pf, n_episodes=n_eval_episodes, link_length=link_length)
    full_eps = rollout_episodes(n_links, seed, pf, terminate_on_success=False,
                                 n_episodes=n_eval_episodes, link_length=link_length)
    mins, steps_near = [], []
    for ep in full_eps:
        d = ep["dists"]
        mins.append(float(d.min()))
        near = NEAR_MULT * ep["success_radius"]
        hits = np.where(d < near)[0]
        if len(hits):
            steps_near.append(int(hits[0]) + 1)
    return dict(
        succ=m["succ"], held_frac=m["held_frac"], dist_mean=m["dist_mean"],
        min_dist_mean=float(np.mean(mins)),
        steps_to_near_mean=float(np.mean(steps_near)) if steps_near else float("nan"),
        near_frac=len(steps_near) / len(full_eps),
    )


def model_dvec(model_arm, q, target, angle_offset=0.0):
    """Jacobian-transpose direction computed from a possibly-WRONG model
    (model_arm's own link_length need not match the real arm's; angle_offset
    is a fixed bias added to q before the model forms its own hand/Jacobian
    estimate, simulating a miscalibrated joint-angle reading). Same formula
    as credit.py's joint_error_direction(method="transpose"), just taking an
    arbitrary arm object instead of the real env.arm."""
    q_model = q + angle_offset
    hand = model_arm.forward_kinematics(q_model)
    e = hand - target
    J = model_arm.jacobian(q_model)
    dvec = -(J.T @ e)
    norm = np.linalg.norm(dvec)
    return dvec / norm if norm > 1e-9 else np.zeros_like(dvec)
