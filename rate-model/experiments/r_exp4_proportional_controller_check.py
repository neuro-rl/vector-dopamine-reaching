"""Revision round, Step 2 -- robustness check on the central reason-to-
-learn claim ("one optional control, run it, it
protects the central claim").

E8's direct controller takes a FIXED unit-length step every step,
action = clip(-J^T e / ||J^T e||, -1, 1) -- bang-bang, not proportional.
A reviewer can ask whether its collapse under state error (Section 4.3)
is really about the state estimate being wrong, or just an artifact of
a step size that never shrinks and so can oscillate/overshoot around
whatever point the controller believes is the target. This script
repeats the exact same mismatch grid with a CALIBRATED PROPORTIONAL
controller instead:

    action = clip(-K * J_model^T e_biased, -1, 1)

using the SAME (possibly wrong) Jacobian and SAME (possibly biased)
Cartesian error the decomposition's direct controller and learner see
-- no privileged access to the true target. K is tuned ONCE per
n_links, using ONLY the exact (unbiased) condition's success rate
(never looking at a biased condition while tuning -- tuning against the
very conditions being tested would be circular), then frozen and
applied unchanged across every mismatch condition and severity.

Pre-registered reading, decided before running: if the calibrated
proportional controller still fails where
the bang-bang direct controller failed (state_only/combined, once the
offset/severity is large enough), the reason-to-learn finding is not an
artifact of step size and the learning claim stands, to be reported as
a robustness check. If the proportional controller recovers where the
bang-bang one collapsed, the earlier "controller fails, learner
survives" framing must be narrowed to "the UNIT-STEP controller fails,"
and Section 4.3's wording needs to say so.
"""
import time

import numpy as np
from arm import PlanarArm
from experiments.r_exp5_jacobian_state_decomposition import build_rows, make_row_arms, rich_measure


def raw_decomposed_dvec(jacobian_arm, state_arm, q, target, jac_angle_offset=0.0, state_angle_offset=0.0):
    """Same inputs as r_exp5's decomposed_dvec, but UNNORMALIZED --
    the proportional controller needs the raw -J^T e magnitude, not a
    unit direction, so that its step shrinks as the believed error
    shrinks."""
    q_state = q + state_angle_offset
    hand = state_arm.forward_kinematics(q_state)
    e = hand - target
    q_jac = q + jac_angle_offset
    J = jacobian_arm.jacobian(q_jac)
    return -(J.T @ e)


def proportional_controller_factory(jac_arm, state_arm, jac_off, state_off, K, action_limit):
    def factory(env):
        def act_fn(q, target):
            raw = raw_decomposed_dvec(jac_arm, state_arm, q, target, jac_off, state_off)
            return np.clip(K * raw, -action_limit, action_limit)
        return act_fn
    return factory


def calibrate_K(n_links, env_arm, k_grid, calib_seeds, n_eval_episodes, action_limit):
    """Grid-search K using ONLY the exact condition (J and e both from
    the true arm), mean succ_r0.05 over the same 10 seeds used
    everywhere else in this battery. Returns the best K and the table
    of (K, mean_succ) for transparency."""
    table = []
    for K in k_grid:
        factory = proportional_controller_factory(env_arm, env_arm, 0.0, 0.0, K, action_limit)
        succs = [rich_measure(n_links, seed, factory, radii=(0.05,), n_episodes=n_eval_episodes)["succ_r0.05"]
                  for seed in calib_seeds]
        table.append((K, float(np.mean(succs))))
    best_K, best_succ = max(table, key=lambda t: t[1])
    return best_K, best_succ, table


def run(cfg, seeds):
    n_links_grid = cfg["n_links"]
    n_eval_episodes = cfg["n_eval_episodes"]
    action_limit = cfg["action_limit"]
    radii = cfg["radii"]
    nonuniform_severities, angle_offsets = cfg["nonuniform_severities"], cfg["angle_offsets"]
    k_grid, calib_seeds = cfg["k_grid"], cfg["calib_seeds"]

    rows_out = []
    calib_out = {}
    t0 = time.time()
    for n_links in n_links_grid:
        env_arm = PlanarArm(n_links)
        best_K, best_succ, table = calibrate_K(n_links, env_arm, k_grid, calib_seeds, n_eval_episodes, action_limit)
        calib_out[n_links] = dict(best_K=best_K, best_succ=best_succ, table=table)
        print(f"[calibrate] n_links={n_links} best K={best_K} (exact-condition succ_r0.05={best_succ:.1f}%) "
              f"full table={table}  ({time.time()-t0:.1f}s elapsed)")
        for row in build_rows(n_links, nonuniform_severities, angle_offsets):
            arms = make_row_arms(n_links, env_arm, row)
            conditions = ["exact"] if row["kind"] == "exact" else ["jac_only", "state_only", "combined"]
            for cond in conditions:
                jac_arm, state_arm, jac_off, state_off = arms[cond]
                factory = proportional_controller_factory(jac_arm, state_arm, jac_off, state_off, best_K, action_limit)
                for seed in seeds:
                    m = rich_measure(n_links, seed, factory, radii, n_eval_episodes)
                    rows_out.append(dict(n_links=n_links, kind=row["kind"], label=row["label"],
                                          condition=cond, seed=seed, method="proportional_controller",
                                          K=best_K, **m))
            means = {cond: np.mean([r["succ_r0.05"] for r in rows_out
                                     if r["n_links"] == n_links and r["label"] == row["label"]
                                     and r["condition"] == cond]) for cond in conditions}
            print(f"n_links={n_links} {row['label']:28s} " +
                  "  ".join(f"{c}={v:5.1f}%" for c, v in means.items()) +
                  f"  ({time.time()-t0:.1f}s elapsed)")
    return rows_out, calib_out


def run_r_exp4_proportional_controller_check(cfg):
    seeds = cfg["seeds"]
    rows_out, calib_out = run(cfg, seeds)
    return dict(rows=rows_out, calibration=calib_out)
