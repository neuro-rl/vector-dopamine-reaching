"""Revision round, Step 1 -- Jacobian/state mismatch decomposition
("the experiment that matters," run first and report
before any rewriting).

The reviewer's point, verified analytically below before any code was
written: E2's model-mismatch grid stressed UNIFORM link-length scaling
most heavily, and for the Jacobian-transpose direction

    d = -J^T e / ||J^T e||,

a uniform scale factor c>0 on every link scales J by exactly c (forward
kinematics and the Jacobian are both linear in link length, so hand,
every pivot, and every column of J all scale by c together), and
normalizing removes c entirely:

    -(c J)^T e / ||(c J)^T e|| == -J^T e / ||J^T e||   for any c > 0.

So E2's "length-scale cliff" was never purely a Jacobian-error effect.
model_dvec there reads e = model_arm.forward_kinematics(q) - target from
the SAME wrong model supplying J, so a uniform length error silently
tests wrong-TARGET-ESTIMATE error (the model believes the hand is
somewhere it is not) at the same time as it tests Jacobian error -- the
two were confounded in every one of E2's length rows. This script
decomposes them.

Four conditions, crossed with mismatch type and severity, at n_links in
(3, 5) (matching E2):
  exact        J from the true arm, e from the true arm.
  jac_only     J from a WRONG model, e from the TRUE arm/true hand.
  state_only   J from the TRUE arm, e from a WRONG model's hand estimate.
  combined     J from a WRONG model, e from the SAME wrong model's hand
               estimate (E2's original, confounded condition).

Mismatch types:
  nonuniform_length  per-link scale factors ALTERNATING (1+s, 1-s, 1+s,
                     ...), s in {0.01, 0.02, 0.05, 0.10, 0.25, 0.50} --
                     deliberately NOT a uniform scale (see the proof
                     above), the one we need to isolate real Jacobian
                     error. Finer resolution than E2 (adds 1%, 2%, 5%)
                     so the transition shape -- cliff vs steep decline --
                     is visible, not just its two endpoints.
  angle              a fixed offset added to q before the (wrong) model
                     forms its own J and/or hand estimate, offset in
                     {0.01, 0.02, 0.05, 0.1, 0.3} rad, positive only. E2
                     used both signs at 0.1/0.3; restricting to positive
                     here is OUR scope choice to keep the grid a
                     manageable size now that it is crossed with three
                     decomposition conditions instead of one -- flagged
                     here as ours, the same way E2 flagged its own
                     angle-magnitude choice.
  uniform_length     SANITY CHECK ONLY, jac_only condition alone: E2's
                     own scale factors (0.5, 0.75, 0.9, 1.1, 1.25, 1.5),
                     applied UNIFORMLY. Prediction, stated above BEFORE
                     running: jac_only under a uniform scale should be
                     numerically IDENTICAL to the exact condition at
                     every training step (same seed -> same trained
                     policy, bit for bit), not merely close. Verified
                     directly (max abs weight difference), not assumed.

Metrics, every condition/method/seed, from ONE terminate_on_success=False
rollout (150 episodes, full step cap, complete distance trajectory kept):
final distance, MINIMUM distance reached (closest approach), and success
at three tolerance radii (0.05 "tight," matching every other phase2
script; 0.15 "medium"; 0.30 "loose") -- not success at one radius alone,
since distance is what separates missing by a lot from missing by a
little, the heart of the state-vs-Jacobian confound.

Also adds the one deterministic-rule variant E4 did not test:
ExploratoryDeterministicCredit keeps exploration noise in the ACTION (so
training visits the same kind of stochastic trajectory as every other
rate-model condition) but drops it from the UPDATE entirely, dW_k =
eta*d_k*phi -- isolating exploratory state visitation (does wandering
off-policy change what gets learned) from update noise (does noise IN
the update itself matter), the one split E4's existing
squared/deterministic/signed trio left untested. Run at E4's own grid
(n_links 2..6, true model only), alongside fresh squared/deterministic/
signed retrains -- not copied from E4's own numbers.

Pre-registered reading, decided before running:
  - If jac_only collapses and state_only does not, the cliff is
    genuinely about the credit DIRECTION, and the paper's claim gets
    STRONGER, not weaker.
  - If state_only collapses and jac_only (under uniform scaling) does
    not, the length cliff was a wrong-TARGET-ESTIMATE artifact, and the
    honest reframe is that the signal is brittle to where it believes
    the target is, not to the Jacobian per se.
  Watch specifically for any condition where the learned geometric
  policy BEATS the direct controller -- the reason learning could still
  matter -- and report it as a real finding with its seed spread, not a
  fluke.
"""
import time

import numpy as np
from arm import PlanarArm
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import REINFORCECredit, VectorCredit, joint_error_direction
from phase2_harness import rollout_episodes
from experiments.r_exp7_squared_noise_ablation import DeterministicCredit, SignedNoiseCredit


# ----------------------------------------------------------------------
# Decomposed credit signal
# ----------------------------------------------------------------------

def alternating_lengths(n_links, severity):
    """[1+s, 1-s, 1+s, ...] -- deliberately nonuniform, see module
    docstring's proof that a UNIFORM scale cancels in jac_only."""
    lengths = np.empty(n_links)
    lengths[0::2] = 1.0 + severity
    lengths[1::2] = 1.0 - severity
    return lengths


def decomposed_dvec(jacobian_arm, state_arm, q, target, jac_angle_offset=0.0, state_angle_offset=0.0):
    """J from jacobian_arm (at q+jac_angle_offset); e from state_arm's own
    hand estimate (at q+state_angle_offset). Passing the same arm/offset
    for both reduces exactly to joint_error_direction (the 'exact'
    condition); passing a wrong arm/nonzero offset for jacobian_arm only
    gives jac_only; for state_arm only gives state_only; for both gives
    combined (phase2_harness.model_dvec's existing behavior, generalized
    to allow J and e to come from two DIFFERENT wrong models/offsets)."""
    q_state = q + state_angle_offset
    hand = state_arm.forward_kinematics(q_state)
    e = hand - target
    q_jac = q + jac_angle_offset
    J = jacobian_arm.jacobian(q_jac)
    dvec = -(J.T @ e)
    norm = np.linalg.norm(dvec)
    return dvec / norm if norm > 1e-9 else np.zeros_like(dvec)


def make_row_arms(n_links, env_arm, row):
    """row: dict with keys kind/severity/offset/link_lengths (see
    build_rows). Returns (jac_arm, state_arm, jac_off, state_off) for
    EACH of the three non-exact decomposition conditions, keyed by
    condition name, plus the always-available 'exact' entry."""
    kind = row["kind"]
    out = {"exact": (env_arm, env_arm, 0.0, 0.0)}
    if kind == "exact":
        return out
    if kind == "angle":
        off = row["offset"]
        out["jac_only"] = (env_arm, env_arm, off, 0.0)
        out["state_only"] = (env_arm, env_arm, 0.0, off)
        out["combined"] = (env_arm, env_arm, off, off)
    else:  # nonuniform_length or uniform_length
        model_arm = PlanarArm(n_links, link_length=row["link_lengths"], joint_limit=env_arm.joint_limit)
        out["jac_only"] = (model_arm, env_arm, 0.0, 0.0)
        out["state_only"] = (env_arm, model_arm, 0.0, 0.0)
        out["combined"] = (model_arm, model_arm, 0.0, 0.0)
    return out


def build_rows(n_links, nonuniform_severities, angle_offsets):
    rows = [dict(kind="exact", label="exact", link_lengths=None, offset=0.0)]
    for s in nonuniform_severities:
        rows.append(dict(kind="nonuniform_length", label=f"nonuniform_length=±{s}",
                          link_lengths=alternating_lengths(n_links, s), offset=0.0))
    for off in angle_offsets:
        rows.append(dict(kind="angle", label=f"angle=+{off}", link_lengths=None, offset=off))
    return rows


def build_uniform_sanity_rows(n_links, uniform_scales):
    rows = []
    for scale in uniform_scales:
        rows.append(dict(kind="uniform_length", label=f"uniform_length_scale={scale}",
                          link_lengths=np.full(n_links, scale), offset=0.0))
    return rows


# ----------------------------------------------------------------------
# Training / eval
# ----------------------------------------------------------------------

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


def train_geometric_decomposed(n_links, seed, jac_arm, state_arm, jac_off, state_off,
                                n_episodes, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    learner = VectorCredit(eta)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            dvec = decomposed_dvec(jac_arm, state_arm, q, target, jac_off, state_off)
            (q, target), r, done, success, info = env.step(a)
            learner.update(policy, phi, xi, dvec)
            if done:
                break
    return policy


def direct_controller_decomposed_factory(jac_arm, state_arm, jac_off, state_off, action_limit):
    def factory(env):
        def act_fn(q, target):
            dvec = decomposed_dvec(jac_arm, state_arm, q, target, jac_off, state_off)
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


def rich_measure(n_links, seed, act_fn_factory, radii, n_episodes):
    """One terminate_on_success=False rollout -> final dist, min dist,
    success at every radius in `radii`, all from the same full per-
    episode distance trajectories (no re-rollout per radius)."""
    episodes = rollout_episodes(n_links, seed, act_fn_factory, terminate_on_success=False,
                                 n_episodes=n_episodes)
    finals = np.array([ep["dists"][-1] for ep in episodes])
    mins = np.array([ep["dists"].min() for ep in episodes])
    out = dict(final_dist_mean=float(finals.mean()), final_dist_std=float(finals.std()),
               min_dist_mean=float(mins.mean()), min_dist_std=float(mins.std()))
    for r in radii:
        out[f"succ_r{r}"] = float((mins < r).mean()) * 100.0
    return out


# ----------------------------------------------------------------------
# Part A: main factorial
# ----------------------------------------------------------------------

def run_part_a(cfg):
    n_links_grid = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes, n_eval_episodes = cfg["n_episodes"], cfg["n_eval_episodes"]
    sigma, eta, baseline_alpha, action_limit = cfg["sigma"], cfg["eta"], cfg["baseline_alpha"], cfg["action_limit"]
    radii = cfg["radii"]
    nonuniform_severities, angle_offsets = cfg["nonuniform_severities"], cfg["angle_offsets"]

    rows_out = []
    t0 = time.time()
    for n_links in n_links_grid:
        env_arm = PlanarArm(n_links)
        scalar_by_seed = {}
        for seed in seeds:
            scalar_by_seed[seed] = train_scalar(n_links, seed, n_episodes, sigma, eta, baseline_alpha, action_limit)
        for row in build_rows(n_links, nonuniform_severities, angle_offsets):
            arms = make_row_arms(n_links, env_arm, row)
            conditions = ["exact"] if row["kind"] == "exact" else ["jac_only", "state_only", "combined"]
            for cond in conditions:
                jac_arm, state_arm, jac_off, state_off = arms[cond]
                for seed in seeds:
                    m_scalar = rich_measure(n_links, seed, policy_factory(scalar_by_seed[seed]),
                                             radii, n_eval_episodes)
                    geom_policy = train_geometric_decomposed(n_links, seed, jac_arm, state_arm, jac_off, state_off,
                                                              n_episodes, sigma, eta, action_limit)
                    m_geom = rich_measure(n_links, seed, policy_factory(geom_policy), radii, n_eval_episodes)
                    m_direct = rich_measure(n_links, seed,
                                             direct_controller_decomposed_factory(jac_arm, state_arm, jac_off,
                                                                                   state_off, action_limit),
                                             radii, n_eval_episodes)
                    for method, m in (("scalar", m_scalar), ("geometric_learned", m_geom),
                                       ("direct_controller", m_direct)):
                        rows_out.append(dict(n_links=n_links, kind=row["kind"], label=row["label"],
                                              condition=cond, seed=seed, method=method, **m))
            summary_bits = []
            for cond in conditions:
                sel_c = lambda meth: [r for r in rows_out if r["n_links"] == n_links and r["label"] == row["label"]
                                        and r["condition"] == cond and r["method"] == meth]
                g = np.mean([r["succ_r0.05"] for r in sel_c("geometric_learned")])
                d = np.mean([r["succ_r0.05"] for r in sel_c("direct_controller")])
                summary_bits.append(f"{cond}: geom={g:5.1f}% direct={d:5.1f}%")
            s_mean = np.mean([r["succ_r0.05"] for r in rows_out if r["n_links"] == n_links
                               and r["label"] == row["label"] and r["method"] == "scalar"])
            print(f"n_links={n_links} {row['label']:28s} scalar={s_mean:5.1f}%  " + "  ".join(summary_bits)
                  + f"  ({time.time()-t0:.1f}s elapsed)", flush=True)
    return rows_out


# ----------------------------------------------------------------------
# Part B: uniform-scale sanity check (jac_only only)
# ----------------------------------------------------------------------

def run_part_b0_instantaneous_check(cfg):
    """Clean, training-free verification of the reviewer's exact claim:
    at a single, matched (q, target), does a uniform link-length scale
    leave d_k unchanged? This is the actual mathematical claim; the
    full-training weight comparison in run_part_b below tests a
    DIFFERENT, much weaker thing (whether 600 episodes of a one-way
    ratchet update, Equation threefactor, stays numerically stable under
    a perturbation that is mathematically zero but not exactly zero in
    floating point), which can and does diverge even when this
    instantaneous check confirms the direction itself is unchanged to
    machine precision -- report both, they answer different questions."""
    n_links_grid = cfg["n_links"]
    uniform_scales = cfg["uniform_scales"]
    n_samples = cfg["n_samples_part_b0"]

    rows = []
    rng = np.random.default_rng(12345)
    for n_links in n_links_grid:
        true_arm = PlanarArm(n_links)
        worst = 0.0
        for scale in uniform_scales:
            model_arm = PlanarArm(n_links, link_length=np.full(n_links, scale))
            for _ in range(n_samples):
                q = rng.uniform(-np.pi, np.pi, n_links)
                target = rng.uniform(-true_arm.max_reach, true_arm.max_reach, 2)
                d_exact = decomposed_dvec(true_arm, true_arm, q, target)
                d_jac_only = decomposed_dvec(model_arm, true_arm, q, target)
                worst = max(worst, float(np.abs(d_exact - d_jac_only).max()))
        rows.append(dict(n_links=n_links, n_samples=n_samples, n_scales=len(uniform_scales),
                          max_abs_diff=worst))
        print(f"[instantaneous check] n_links={n_links}: max|d_exact - d_jac_only| over "
              f"{n_samples * len(uniform_scales)} random (q,target,scale) draws = {worst:.3e}", flush=True)
    return rows


def run_part_b(cfg):
    n_links_grid = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes, n_eval_episodes = cfg["n_episodes"], cfg["n_eval_episodes"]
    sigma, eta, action_limit = cfg["sigma"], cfg["eta"], cfg["action_limit"]
    radii = cfg["radii"]
    uniform_scales = cfg["uniform_scales"]

    rows_out = []
    t0 = time.time()
    for n_links in n_links_grid:
        env_arm = PlanarArm(n_links)
        for row in build_uniform_sanity_rows(n_links, uniform_scales):
            model_arm = PlanarArm(n_links, link_length=row["link_lengths"], joint_limit=env_arm.joint_limit)
            for seed in seeds:
                policy_exact = train_geometric_decomposed(n_links, seed, env_arm, env_arm, 0.0, 0.0,
                                                            n_episodes, sigma, eta, action_limit)
                policy_jac_uniform = train_geometric_decomposed(n_links, seed, model_arm, env_arm, 0.0, 0.0,
                                                                  n_episodes, sigma, eta, action_limit)
                max_abs_w_diff = float(np.abs(policy_exact.w - policy_jac_uniform.w).max())
                m_exact = rich_measure(n_links, seed, policy_factory(policy_exact), radii, n_eval_episodes)
                m_jac = rich_measure(n_links, seed, policy_factory(policy_jac_uniform), radii, n_eval_episodes)
                rows_out.append(dict(n_links=n_links, label=row["label"], seed=seed,
                                      max_abs_w_diff=max_abs_w_diff,
                                      succ_exact=m_exact["succ_r0.05"], succ_jac_uniform=m_jac["succ_r0.05"]))
            diffs = [r["max_abs_w_diff"] for r in rows_out if r["n_links"] == n_links and r["label"] == row["label"]]
            print(f"[sanity] n_links={n_links} {row['label']:28s} max|Δw| over seeds = {max(diffs):.3e}"
                  f"  ({time.time()-t0:.1f}s elapsed)", flush=True)
    return rows_out


# ----------------------------------------------------------------------
# Part C: exploratory-deterministic ablation (true model only)
# ----------------------------------------------------------------------

class ExploratoryDeterministicCredit:
    """Exploration noise stays in the ACTION (a = clip(mu+xi)), so
    training visits the same kind of stochastic trajectory as every
    other rate-model condition; the UPDATE drops all noise terms,
    dW_k = eta*d_k*phi, same formula as E4's 'deterministic' variant,
    which ALSO removed noise from the action (a = clip(mu)). Isolates
    exploratory state visitation from update noise -- the one split
    E4's squared/deterministic/signed trio left untested."""
    def __init__(self, eta):
        self.eta = eta

    def update(self, policy, phi, dvec):
        policy.w += (self.eta * dvec)[:, None] * phi[None, :]


def train_part_c(n_links, seed, variant, n_episodes, sigma, eta, action_limit):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    if variant == "deterministic":
        learner = DeterministicCredit(eta)
    elif variant == "signed":
        learner = SignedNoiseCredit(eta)
    elif variant == "exploratory_deterministic":
        learner = ExploratoryDeterministicCredit(eta)
    else:
        learner = VectorCredit(eta)

    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            dvec = joint_error_direction(env.arm, q, target)
            if variant == "deterministic":
                mu = policy.w @ phi
                a = np.clip(mu, -action_limit, action_limit)
                (q, target), r, done, success, info = env.step(a)
                learner.update(policy, phi, dvec)
            elif variant == "exploratory_deterministic":
                a, mu, xi = policy.act(phi)
                (q, target), r, done, success, info = env.step(a)
                learner.update(policy, phi, dvec)
            else:
                a, mu, xi = policy.act(phi)
                (q, target), r, done, success, info = env.step(a)
                if variant == "signed":
                    learner.update(policy, phi, xi, dvec)
                else:
                    learner.update(policy, phi, xi, dvec)
            if done:
                break
    return policy


def run_part_c(cfg):
    n_links_grid = cfg["n_links_part_c"]
    seeds = cfg["seeds"]
    n_episodes, n_eval_episodes = cfg["n_episodes"], cfg["n_eval_episodes"]
    sigma, eta, action_limit = cfg["sigma"], cfg["eta"], cfg["action_limit"]
    radii = cfg["radii"]

    rows_out = []
    t0 = time.time()
    for n_links in n_links_grid:
        for variant in ("squared", "deterministic", "signed", "exploratory_deterministic"):
            for seed in seeds:
                policy = train_part_c(n_links, seed, variant, n_episodes, sigma, eta, action_limit)
                m = rich_measure(n_links, seed, policy_factory(policy), radii, n_eval_episodes)
                rows_out.append(dict(n_links=n_links, variant=variant, seed=seed, **m))
            sel = [r for r in rows_out if r["n_links"] == n_links and r["variant"] == variant]
            succ = np.mean([r["succ_r0.05"] for r in sel])
            print(f"[partC] n_links={n_links} variant={variant:26s} succ(r=0.05)={succ:5.1f}%"
                  f"  ({time.time()-t0:.1f}s elapsed)", flush=True)
    return rows_out


def run_r_exp5_jacobian_state_decomposition(cfg):
    t0 = time.time()
    print("=== Part A: main decomposition factorial ===", flush=True)
    rows_a = run_part_a(cfg)
    print("\n=== Part B0: instantaneous (training-free) uniform-scale check ===", flush=True)
    rows_b0 = run_part_b0_instantaneous_check(cfg)
    print("\n=== Part B: uniform-scale sanity check (jac_only), full training ===", flush=True)
    rows_b = run_part_b(cfg)
    print("\n=== Part C: exploratory-deterministic ablation ===", flush=True)
    rows_c = run_part_c(cfg)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return dict(part_a=rows_a, part_b0=rows_b0, part_b=rows_b, part_c=rows_c)
