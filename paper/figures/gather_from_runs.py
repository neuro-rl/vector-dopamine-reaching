"""Gathers the paper's Results-section numbers out of this repo's raw
runs/*/result.json files (rate-model/, spiking-model/) and writes them
as small, versioned CSVs into paper/figures/data/ -- runs/ itself is
gitignored (*/runs/), so these CSVs are the only durable, committed
record of which run produced which numbers.

This is the code-repo side of the pipeline. The (private) paper repo
copies paper/figures/data/*.csv from here verbatim and only plots from
them (its own make_figures.py never reads runs/ directly) -- see that
repo's figures/README.md.

To pull in new numbers after re-running an experiment: update that
experiment's entry in RUN_DIRS below to point at the new run's
directory, then:

    micromamba run -n snn310 python paper/figures/gather_from_runs.py

Two more CSVs in data/ (fi_curve.csv, biotime_vs_steps.csv) are not
"from runs" -- they were computed directly by
spiking-model/scripts/s_exp2_compute_mechanism_data.py (not cited in
the current paper, since deleted -- see spiking-model/scripts/README.md),
which wrote to its own scripts/data/ and was copied here as a separate
step. This script does not touch those two files.
"""
import csv
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

# One run directory per experiment behind a Results figure/table,
# relative to this repo's root. Point an entry at a fresh run's
# directory (the one printed as "[run] done -- <dir>") to pull in new
# numbers.
RUN_DIRS = {
    # rerun: credit_scaling.py's run_scaling_sweep now reports a genuine
    # frozen, noise-off rollout (train.py's frozen_eval) instead of the
    # old training-time last-100-episode tail window -- same class of
    # fix as fragility_sweep below (see this repo's top-level README,
    # "Methodology fix: frozen eval for Figures 1-2").
    "rate_scaling": REPO_ROOT / "rate-model/runs/20261202-232747_rate_scaling",
    "poisson_readout": REPO_ROOT / "rate-model/runs/20261202-233108_poisson_readout",
    "insulation_control": REPO_ROOT / "rate-model/runs/20261202-233112_insulation_control",
    # rerun (2026-12-03): the 20261130-185815 run predates several
    # files it depends on (env.py, lif_actor.py, train_continuous.py,
    # credit.py, and both s_exp1_fragility_sweep.py files all have later
    # mtimes), so its numbers are stale relative to the current code,
    # confirmed directly -- re-running seed 0/n_links=2/vector under
    # the CURRENT code reproduces the old run's training-time tail_succ
    # exactly (42.0%, so training itself is unchanged) but NOT its
    # frozen_succ (46.5% now vs 43.5% then), so something downstream of
    # training (most likely env.py, touched a day after this run) did
    # change. Caught during manuscript review before it shipped; see
    # paper repo's commit/session notes. This entry now points at the
    # fresh, current-code run.
    "fragility_sweep": REPO_ROOT / "spiking-model/runs/20261203-133904_fragility_sweep",
    "physics_full_gravity": REPO_ROOT / "rate-model/runs/20261129-133521_physics_full_gravity",
    "physics_zero_gravity": REPO_ROOT / "rate-model/runs/20261129-133521_physics_zero_gravity",
    "physics_no_torque_limit": REPO_ROOT / "rate-model/runs/20261129-141112_physics_no_torque_limit",
}


def _load(name):
    path = RUN_DIRS[name] / "result.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{name}: no result.json at {path} -- rerun that experiment first "
            f"(see its model directory's README for the run.py command), or point "
            f"RUN_DIRS[{name!r}] at a run directory that has one")
    return json.loads(path.read_text())


def _write(fname, header, rows):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / fname
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


def gather_rate_scaling():
    """Figure 2 (fig:rate-scaling): rate policy, scalar vs vector vs
    vector_pinv, success% by joint count. Source: rate_scaling.py."""
    d = _load("rate_scaling")
    rows = [[r["n_links"], r["variant"], r["succ_mean"], r["succ_std"], r["dist_mean"]]
            for r in d["results"].values()]
    rows.sort(key=lambda row: (row[1], row[0]))
    _write("rate_scaling.csv", ["n_links", "variant", "succ_mean", "succ_std", "dist_mean"], rows)


def gather_readout_noise():
    """Figure 3 (fig:readout-noise): the three-way readout-noise
    ablation -- scalar_under_noise, vector_clean_dvec_under_noise
    (both from poisson_readout.py), vector_noisy_outcome (the
    corrupted-readout control, insulation_control.py)."""
    poisson = _load("poisson_readout")
    insulation = _load("insulation_control")
    rename = {"intended": "scalar_under_noise", "vector": "vector_clean_dvec_under_noise"}
    rows = [[r["n_links"], rename[r["variant"]], r["succ_mean"], r["succ_std"], r["dist_mean"]]
            for r in poisson["results"].values()]
    rows += [[r["n_links"], r["variant"], r["succ_mean"], r["succ_std"], r["dist_mean"]]
             for r in insulation["results"].values()]
    rows.sort(key=lambda row: (row[1], row[0]))
    _write("readout_noise.csv", ["n_links", "variant", "succ_mean", "succ_std", "dist_mean"], rows)


def gather_spiking_fraction():
    """Figure 4 (fig:spiking-fraction): fraction of seeds reaching the
    learned criterion (frozen success >= 10%, a modest bar), spiking
    network, scalar vs vector. Source: s_exp1_fragility_sweep.py. Adds a
    binomial-proportion SE (n=10 seeds per point) for the fraction's
    error bars, since that's a pass/fail count, not a continuous value.

    ALSO extracts the raw frozen success rate itself, mean +/- SEM
    across seeds -- the binary fraction above hides the spread (a seed
    at 9% and a seed at 60% both fail the same bar), so this is reported
    too (Table in the paper, not folded into the same figure): the
    per-seed frozen success values already live in scalar_succ_per_seed/
    vector_succ_per_seed (named "succ" for historical reasons, but these
    are now the FROZEN per-seed numbers after the frozen-eval fix, not the
    old training-tail ones -- see train_continuous.frozen_eval)."""
    d = _load("fragility_sweep")
    n_seeds = len(d["cfg"]["seeds"])
    rows = []
    for r in d["results"].values():
        p_s, p_v = r["frac_learned_scalar"] / 100.0, r["frac_learned_vector"] / 100.0
        se_s = (p_s * (1 - p_s) / n_seeds) ** 0.5 * 100
        se_v = (p_v * (1 - p_v) / n_seeds) ** 0.5 * 100
        ss, vs = r["scalar_succ_per_seed"], r["vector_succ_per_seed"]
        mean_s, mean_v = float(np.mean(ss)), float(np.mean(vs))
        sem_s = float(np.std(ss, ddof=1) / n_seeds ** 0.5)
        sem_v = float(np.std(vs, ddof=1) / n_seeds ** 0.5)
        rows.append([r["n_links"], r["frac_learned_scalar"], se_s, r["frac_learned_vector"], se_v,
                     r["scalar_dist_mean"], r["vector_dist_mean"], mean_s, sem_s, mean_v, sem_v])
    rows.sort(key=lambda row: row[0])
    _write("spiking_fraction.csv",
           ["n_links", "frac_learned_scalar", "se_scalar", "frac_learned_vector", "se_vector",
            "scalar_dist_mean", "vector_dist_mean", "mean_frozen_succ_scalar", "sem_frozen_succ_scalar",
            "mean_frozen_succ_vector", "sem_frozen_succ_vector"], rows)


def gather_physics_boundary():
    """Table in Sec 5.4 (physics boundary): tail/frozen success for
    scalar vs vector under full gravity, zero gravity, and no torque
    limit. Source: three physics_*.py configs."""
    rows = []
    for cond, key in [("Full gravity", "physics_full_gravity"),
                       ("Zero gravity", "physics_zero_gravity"),
                       ("No torque limit", "physics_no_torque_limit")]:
        d = _load(key)
        for variant in ("intended", "vector"):
            r = d["results"][variant]
            rows.append([cond, variant, r["tail_succ"] * 100, r["tail_d_mm"],
                         r["frozen_succ"] * 100, r["frozen_d_mm"]])
    _write("physics_boundary.csv",
           ["condition", "variant", "tail_succ_pct", "tail_d_mm", "frozen_succ_pct", "frozen_d_mm"],
           rows)


MISMATCH_DECOMP_RUN = REPO_ROOT / "rate-model/runs/20261205-234011_r_exp5_jacobian_state_decomposition"


def gather_mismatch_decomposition():
    """Sec 4.3 (model-mismatch decomposition): the Jacobian-only/state-
    only/combined/exact factorial, n_links=5, angle-offset mismatch
    (the condition with the cleanest, most dramatic decomposition --
    see the rate-model script's own docstring for the nonuniform-length
    results, reported in the paper's table instead of this figure).
    Source: rate-model's run.py-style runs/ directory for
    r_exp5_jacobian_state_decomposition, part_a of its nested
    "results" (migrated 2026-12-06 off the old standalone
    phase2_runs/.../result_part_a.json layout; verified bit-identical)."""
    path = MISMATCH_DECOMP_RUN / "result.json"
    if not path.exists():
        raise FileNotFoundError(f"no result.json at {path} -- run "
                                 f"r_exp5_jacobian_state_decomposition first "
                                 f"(configs/r_exp5_jacobian_state_decomposition.py via run.py)")
    rows_in = json.loads(path.read_text())["results"]["part_a"]
    n_links = 5
    rows_out = []

    def agg(label, cond, method, field="succ_r0.05"):
        vals = [r[field] for r in rows_in if r["n_links"] == n_links and r["label"] == label
                and r["condition"] == cond and r["method"] == method]
        return float(np.mean(vals)), float(np.std(vals))

    for method in ("geometric_learned", "direct_controller"):
        m, s = agg("exact", "exact", method)
        rows_out.append([0.0, "exact", method, m, s])
        for off in (0.01, 0.02, 0.05, 0.1, 0.3):
            label = f"angle=+{off}"
            for cond in ("jac_only", "state_only", "combined"):
                m, s = agg(label, cond, method)
                rows_out.append([off, cond, method, m, s])
    rows_out.sort(key=lambda row: (row[2], row[1], row[0]))
    _write("mismatch_decomposition.csv",
           ["angle_offset", "condition", "method", "succ_mean", "succ_std"], rows_out)


if __name__ == "__main__":
    gather_rate_scaling()
    gather_readout_noise()
    gather_spiking_fraction()
    gather_physics_boundary()
    gather_mismatch_decomposition()
