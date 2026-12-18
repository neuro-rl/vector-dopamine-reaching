"""E2 -- Model-mismatch sweep, the experiment that can change the idea
(essential, "the big one"). Corrupts ONLY the model
used to compute the geometric credit signal (a separate PlanarArm
instance with wrong link lengths, or a fixed joint-angle offset added
before the model forms its own Jacobian/hand estimate) -- the real arm
the environment actually steps with stays correct throughout. Trains
scalar (model-mismatch-invariant by construction -- it never touches
the Jacobian, trained once per (n_links, seed) and reused across every
mismatch row, not retrained redundantly), geometric (VectorCredit fed
the WRONG model's dvec during training), and the direct controller
(E1's hand-built controller, but using the wrong model's dvec as its
action every step, no training at all) under each mismatch level, at
three and five joints.

Decided interpretation, BEFORE running:
  - If geometric degrades as the model gets worse and scalar holds up
    or overtakes it, that's the paper's real finding: supplied gradient
    wins with an accurate model, reward wins when the model is wrong.
  - If geometric still beats scalar even with a badly wrong model, the
    direction is robust and needs explaining (likely the sign stays
    right even when the magnitude is off).
  - If the direct controller with the wrong model matches the learned
    geometric policy with the wrong model, learning adds nothing even
    here, because the geometric signal carries no outcome feedback, and
    the contribution moves fully to the comparison framing.
  This is the experiment most likely to rewrite the core idea.
"""
import time

import numpy as np
from arm import PlanarArm
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import REINFORCECredit, VectorCredit
from phase2_harness import measure, model_dvec


def train_scalar(n_links, seed, n_episodes, sigma, eta, baseline_alpha, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    learner = REINFORCECredit(eta, baseline_alpha)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, xi, r)
            if done:
                break
    return policy


def train_geometric_mismatch(n_links, seed, link_scale, angle_offset, n_episodes, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)  # the REAL arm, link_length=1.0, untouched
    model_arm = PlanarArm(n_links, link_length=link_scale, joint_limit=env.arm.joint_limit)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    learner = VectorCredit(eta)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            dvec = model_dvec(model_arm, q, target, angle_offset)
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, xi, dvec)
            if done:
                break
    return policy


def direct_controller_mismatch_factory(link_scale, angle_offset, action_limit):
    def factory(env):
        model_arm = PlanarArm(env.n_links, link_length=link_scale, joint_limit=env.arm.joint_limit)
        def act_fn(q, target):
            dvec = model_dvec(model_arm, q, target, angle_offset)
            return np.clip(dvec, -action_limit, action_limit)
        return act_fn
    return factory


def policy_factory(policy):
    def factory(env):
        def act_fn(q, target):
            phi = LinearGaussianPolicy.features(q, target)
            return policy.act_frozen(phi)
        return act_fn
    return factory


def run_r_exp16_model_mismatch(cfg):
    n_links_list = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    sigma, eta, baseline_alpha, action_limit = cfg["sigma"], cfg["eta"], cfg["baseline_alpha"], cfg["action_limit"]
    length_scales = cfg["length_scales"]
    angle_offsets = cfg["angle_offsets"]
    mismatches = ([("length", s, 0.0) for s in length_scales if s != 1.0]
                  + [("angle", 1.0, o) for o in angle_offsets if o != 0.0]
                  + [("true", 1.0, 0.0)])

    t0 = time.time()
    rows = []
    for n_links in n_links_list:
        scalar_by_seed = {}
        for seed in seeds:
            scalar_by_seed[seed] = train_scalar(n_links, seed, n_episodes, sigma, eta, baseline_alpha, action_limit)
        for kind, link_scale, angle_offset in mismatches:
            label = "true" if kind == "true" else (f"length_scale={link_scale}" if kind == "length"
                                                     else f"angle_offset={angle_offset}")
            for seed in seeds:
                m_scalar = measure(n_links, seed, policy_factory(scalar_by_seed[seed]))
                geom_policy = train_geometric_mismatch(n_links, seed, link_scale, angle_offset,
                                                        n_episodes, sigma, eta, action_limit)
                m_geom = measure(n_links, seed, policy_factory(geom_policy))
                m_direct = measure(n_links, seed, direct_controller_mismatch_factory(link_scale, angle_offset, action_limit))
                for method, m in (("scalar", m_scalar), ("geometric_learned", m_geom),
                                   ("direct_controller", m_direct)):
                    rows.append(dict(n_links=n_links, mismatch=label, kind=kind,
                                      link_scale=link_scale, angle_offset=angle_offset,
                                      seed=seed, method=method, **m))
            sel = lambda meth: [r for r in rows if r["n_links"] == n_links and r["mismatch"] == label and r["method"] == meth]
            print(f"n_links={n_links} mismatch={label:22s} "
                  f"scalar={np.mean([r['succ'] for r in sel('scalar')]):5.1f}%  "
                  f"geom={np.mean([r['succ'] for r in sel('geometric_learned')]):5.1f}%  "
                  f"direct={np.mean([r['succ'] for r in sel('direct_controller')]):5.1f}%  "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return rows
