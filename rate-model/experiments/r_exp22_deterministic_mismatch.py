"""E12 -- deterministic vs squared rule, model-mismatch decomposition.
Re-runs E8's Part A mismatch decomposition (exact/jac_only/state_only/combined,
nonuniform length and angular offset mismatch, Section~sec:results-mismatch)
comparing the ORIGINAL squared-noise rule (eq:threefactor, credit.VectorCredit,
"lambda=1" of E11's family) against the paper's literal deterministic rule
(eq:deterministic: a=clip(mu), no exploration noise anywhere, Delta w_k =
eta*d_k*phi).

This is NOT E11's own lambda=0 (the action-noise-only control, which keeps
a=clip(mu+xi)) -- see stats_r_exp21_lambda_gate/REPORT.md's audit note for
why that distinction matters.

Reuses E8's own mismatch machinery verbatim, by import, not by copy:
decomposed_dvec, make_row_arms, build_rows, train_geometric_decomposed
(the squared rule, identical to this experiment's own "squared" arm),
policy_factory. Does not touch E8's own code, config, or runs/ output.
Only the geometric_learned method is retrained here under both rules --
the scalar REINFORCE baseline and both controllers (direct, calibrated)
are rule-invariant (no credit signal involved) and already exist in
E8's archived run, so this experiment reuses them rather than
re-running them.

Scope: n_links in (3, 5) -- not 5 alone, since the paper's claim is
compared across joint counts. All four conditions -- not state-only/combined
alone, since jac_only must be re-tested to confirm the Jacobian-robust half
of the claim, not just the state-fragile half. Angular offsets (0, 0.01,
0.05, 0.1) rad -- a targeted list, not E8's full 5-point grid.
Nonuniform-length severities (0.01, 0.10, 0.50) -- exactly what
Table~tab:mismatch-length already reports, not E8's full 6-point
exploratory grid. 30 matched seeds (E8's own archived run used 10).
eta, sigma, action_limit, arm geometry (PlanarArm default link_length
=1.0), training budget (n_episodes), and eval protocol (n_eval_episodes,
radii) identical to configs/r_exp5_jacobian_state_decomposition.py.

Practically-meaningful-difference thresholds, defined here BEFORE any
row of this experiment was run: >=5 percentage points for succ_r0.05,
>=0.02 distance units (40% of the 0.05 "tight" success radius) for
final_dist_mean/min_dist_mean. A statistically significant but smaller
difference is reported as such, not treated as practically meaningful.
"""
import time

import numpy as np
from arm import PlanarArm
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from phase2_harness import rollout_episodes
from experiments.r_exp5_jacobian_state_decomposition import (
    decomposed_dvec, make_row_arms, build_rows, train_geometric_decomposed, policy_factory,
)

MDE_SUCC_PP = 5.0   # percentage points, succ_r0.05
MDE_DIST = 0.02     # distance units, final_dist_mean / min_dist_mean


def train_geometric_decomposed_deterministic(n_links, seed, jac_arm, state_arm, jac_off, state_off,
                                              n_episodes, action_limit, eta):
    """eq:deterministic exactly: a=clip(mu), no xi anywhere,
    Delta w_k = eta*d_k*phi. sigma is irrelevant (policy.act is never
    called) but LinearGaussianPolicy's constructor still takes one."""
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, 0.4, action_limit, rng)
    for _ in range(n_episodes):
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            dvec = decomposed_dvec(jac_arm, state_arm, q, target, jac_off, state_off)
            mu = policy.w @ phi
            a = np.clip(mu, -action_limit, action_limit)
            policy.w += (eta * dvec)[:, None] * phi[None, :]
            (q, target), r, done, success, info = env.step(a)
            if done:
                break
    return policy


def rich_measure_extended(n_links, seed, act_fn_factory, radii, n_episodes, weight_norm, action_limit):
    """E8's rich_measure (final/min distance, success at each radius,
    from one terminate_on_success=False rollout) plus the two new Phase
    2 metrics: weight_norm (passed in, computed by the caller after
    training) and action_saturation_frac (fraction of per-step,
    per-joint executed actions at or past the clip bound, from the same
    rollout's own recorded actions -- no extra rollout needed)."""
    episodes = rollout_episodes(n_links, seed, act_fn_factory, terminate_on_success=False,
                                 n_episodes=n_episodes)
    finals = np.array([ep["dists"][-1] for ep in episodes])
    mins = np.array([ep["dists"].min() for ep in episodes])
    all_actions = np.concatenate([ep["actions"] for ep in episodes], axis=0)
    sat_frac = float((np.abs(all_actions) >= action_limit - 1e-6).mean())
    out = dict(final_dist_mean=float(finals.mean()), final_dist_std=float(finals.std()),
               min_dist_mean=float(mins.mean()), min_dist_std=float(mins.std()),
               weight_norm=weight_norm, action_saturation_frac=sat_frac)
    for r in radii:
        out[f"succ_r{r}"] = float((mins < r).mean()) * 100.0
    return out


def run_r_exp22_deterministic_mismatch(cfg):
    n_links_grid = cfg["n_links"]
    seeds = cfg["seeds"]
    n_episodes, n_eval_episodes = cfg["n_episodes"], cfg["n_eval_episodes"]
    sigma, eta, action_limit = cfg["sigma"], cfg["eta"], cfg["action_limit"]
    radii = cfg["radii"]
    nonuniform_severities, angle_offsets = cfg["nonuniform_severities"], cfg["angle_offsets"]

    rows_out = []
    t0 = time.time()
    for n_links in n_links_grid:
        env_arm = PlanarArm(n_links)
        for row in build_rows(n_links, nonuniform_severities, angle_offsets):
            arms = make_row_arms(n_links, env_arm, row)
            conditions = ["exact"] if row["kind"] == "exact" else ["jac_only", "state_only", "combined"]
            for cond in conditions:
                jac_arm, state_arm, jac_off, state_off = arms[cond]
                for seed in seeds:
                    policy_sq = train_geometric_decomposed(n_links, seed, jac_arm, state_arm, jac_off, state_off,
                                                             n_episodes, sigma, eta, action_limit)
                    wn_sq = float(np.linalg.norm(policy_sq.w))
                    m_sq = rich_measure_extended(n_links, seed, policy_factory(policy_sq), radii, n_eval_episodes,
                                                  wn_sq, action_limit)

                    policy_det = train_geometric_decomposed_deterministic(
                        n_links, seed, jac_arm, state_arm, jac_off, state_off, n_episodes, action_limit, eta)
                    wn_det = float(np.linalg.norm(policy_det.w))
                    m_det = rich_measure_extended(n_links, seed, policy_factory(policy_det), radii, n_eval_episodes,
                                                   wn_det, action_limit)

                    for rule, m in (("squared", m_sq), ("deterministic", m_det)):
                        rows_out.append(dict(n_links=n_links, kind=row["kind"], label=row["label"],
                                              condition=cond, seed=seed, rule=rule, **m))
            summary = []
            for cond in conditions:
                sel = lambda rule: [r for r in rows_out if r["n_links"] == n_links and r["label"] == row["label"]
                                     and r["condition"] == cond and r["rule"] == rule]
                sq = np.mean([r["succ_r0.05"] for r in sel("squared")])
                det = np.mean([r["succ_r0.05"] for r in sel("deterministic")])
                summary.append(f"{cond}: sq={sq:5.1f}% det={det:5.1f}%")
            print(f"n_links={n_links} {row['label']:16s} " + "  ".join(summary)
                  + f"  ({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return dict(rows=rows_out, mde_succ_pp=MDE_SUCC_PP, mde_dist=MDE_DIST)
