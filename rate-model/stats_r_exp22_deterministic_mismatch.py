"""Statistics on E12 (experiments/r_exp22_deterministic_mismatch.py):
does the deterministic rule (eq:deterministic) preserve the paper's
model-mismatch decomposition -- robust to Jacobian-only error, fragile
to state-only/combined error -- while reducing across-seed spread
relative to the squared rule (eq:threefactor)?

Mismatch grid is exploratory by construction (Section~sec:statistical-
analysis of the paper itself already establishes this convention for
this exact grid: "we report effect size and the bootstrap interval
there as pointwise estimation, not as hypothesis tests, with no
adjustment for simultaneous coverage"). This module follows that same
established convention -- pointwise paired estimates (mean difference,
bootstrap CI, rank-biserial), no Holm correction across the grid -- for
consistency with how the paper already treats this grid elsewhere, not
as a new methodological choice.

Test method: pointwise_comparisons() uses paired_test_mc (30 seeds,
stats_r_exp21_lambda_gate.py) -- a Monte Carlo permutation test (100,000
random sign-flip draws), not an exact enumeration (infeasible at n=30,
2**30 ~ 1e9). spread_comparisons() (the SD-ratio numbers in the paper's
"Neither rule wins at every joint count" paragraph) does not use a
permutation test at all -- it is a percentile bootstrap CI directly on
the ratio of two matched-seed bootstrap SDs, so exact-vs-Monte-Carlo
does not apply there.

    micromamba run -n snn310 python stats_r_exp22_deterministic_mismatch.py
"""
import json
from pathlib import Path

import numpy as np

from stats_r_exp21_lambda_gate import paired_test_mc

ROOT = Path(__file__).resolve().parent
RUN_GLOB = "runs/*_r_exp22_deterministic_mismatch"
OUT_DIR = ROOT / "stats_r_exp22_deterministic_mismatch"
SEEDS = list(range(30))
MDE_SUCC_PP = 5.0
MDE_DIST = 0.02


def _find_run_dir():
    candidates = sorted(p for p in ROOT.glob(RUN_GLOB) if not p.name.endswith("_smoke"))
    if not candidates:
        raise FileNotFoundError(f"no run dir matching {RUN_GLOB} under {ROOT} -- run "
                                 f"configs/r_exp22_deterministic_mismatch.py via run.py first")
    return candidates[-1]


def load_rows(run_dir=None):
    run_dir = run_dir or _find_run_dir()
    d = json.loads((run_dir / "result.json").read_text())
    res = d["results"]
    return res["rows"], res["mde_succ_pp"], res["mde_dist"], run_dir


def cells(rows):
    seen = []
    for r in rows:
        key = (r["n_links"], r["kind"], r["label"], r["condition"])
        if key not in seen:
            seen.append(key)
    return seen


def vec(rows, n_links, kind, label, condition, rule, field):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["n_links"] == n_links and r["kind"] == kind and r["label"] == label
               and r["condition"] == condition and r["rule"] == rule}
    assert sorted(by_seed) == SEEDS, (n_links, kind, label, condition, rule, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


# ----------------------------------------------------------------------
# Pointwise paired comparisons, every cell, no Holm (see module docstring)
# ----------------------------------------------------------------------

def pointwise_comparisons(rows, field):
    out = []
    for (n_links, kind, label, cond) in cells(rows):
        sq = vec(rows, n_links, kind, label, cond, "squared", field)
        det = vec(rows, n_links, kind, label, cond, "deterministic", field)
        r = paired_test_mc(sq, det)
        r.update(n_links=n_links, kind=kind, label=label, condition=cond, field=field)
        out.append(r)
    return out


def spread_comparisons(rows, field, rng=np.random.default_rng(24680), n_boot=20000):
    """SD ratio squared/deterministic, matched-seed paired bootstrap CI
    (same method as the E11 audit fix -- not Levene's test)."""
    out = []
    for (n_links, kind, label, cond) in cells(rows):
        sq = vec(rows, n_links, kind, label, cond, "squared", field)
        det = vec(rows, n_links, kind, label, cond, "deterministic", field)
        sd_sq, sd_det = sq.std(ddof=1), det.std(ddof=1)
        ratio = sd_sq / sd_det if sd_det > 0 else float("inf")
        idx = rng.integers(0, len(SEEDS), size=(n_boot, len(SEEDS)))
        boot_sq = sq[idx].std(axis=1, ddof=1)
        boot_det = det[idx].std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_ratio = boot_sq / boot_det
        boot_ratio = boot_ratio[np.isfinite(boot_ratio)]
        ci_lo, ci_hi = np.percentile(boot_ratio, [2.5, 97.5]) if len(boot_ratio) else (float("nan"),) * 2
        out.append(dict(n_links=n_links, kind=kind, label=label, condition=cond, field=field,
                         sd_squared=float(sd_sq), sd_deterministic=float(sd_det), sd_ratio=float(ratio),
                         ci_lo=float(ci_lo), ci_hi=float(ci_hi),
                         sig_ci_excludes_1=bool(ci_lo > 1.0 or ci_hi < 1.0)))
    return out


# ----------------------------------------------------------------------
# Decomposition-pattern check: does each rule stay close to "exact" under
# jac_only, and fall away under state_only/combined, using the pre-
# registered MDE on succ_r0.05?
# ----------------------------------------------------------------------

def decomposition_pattern(rows, n_links_list):
    out = []
    for n_links in n_links_list:
        for rule in ("squared", "deterministic"):
            exact = vec(rows, n_links, "exact", "exact", "exact", rule, "succ_r0.05").mean()
            for (nl, kind, label, cond) in cells(rows):
                if nl != n_links or kind == "exact":
                    continue
                v = vec(rows, nl, kind, label, cond, rule, "succ_r0.05").mean()
                diff = exact - v
                out.append(dict(n_links=n_links, rule=rule, kind=kind, label=label, condition=cond,
                                 exact_succ=float(exact), cell_succ=float(v), drop_from_exact=float(diff),
                                 within_mde_of_exact=bool(abs(diff) < MDE_SUCC_PP)))
    return out


# ----------------------------------------------------------------------
# Weight norm / action saturation: descriptive, both rules
# ----------------------------------------------------------------------

def monitoring_summary(rows):
    out = []
    for rule in ("squared", "deterministic"):
        wn = np.array([r["weight_norm"] for r in rows if r["rule"] == rule])
        sat = np.array([r["action_saturation_frac"] for r in rows if r["rule"] == rule])
        out.append(dict(rule=rule, weight_norm_mean=float(wn.mean()), weight_norm_sd=float(wn.std(ddof=1)),
                         weight_norm_min=float(wn.min()), weight_norm_max=float(wn.max()),
                         action_sat_mean=float(sat.mean()), action_sat_sd=float(sat.std(ddof=1))))
    return out


def fmt_row(r, extra_keys, mde=None):
    tag = " ".join(f"{k}={r[k]}" for k in extra_keys)
    flag = ""
    if mde is not None:
        flag = " [>=MDE]" if abs(r["mean_diff"]) >= mde else ""
    return (f"{tag:45s} sq={r['mean_a']:7.3f} det={r['mean_b']:7.3f} "
            f"diff(sq-det)={r['mean_diff']:+8.3f} [{r['ci_lo']:+8.3f},{r['ci_hi']:+8.3f}] "
            f"r_rb={r['rank_biserial']:+.2f}{flag}")


def main():
    rows, mde_succ, mde_dist, run_dir = load_rows()
    print(f"[data] loaded {len(rows)} rows from {run_dir} (MDE: succ>={mde_succ}pp, dist>={mde_dist})")
    n_links_list = sorted(set(r["n_links"] for r in rows))

    print("\n=== Weight norm / action saturation (descriptive, both rules) ===")
    mon = monitoring_summary(rows)
    for r in mon:
        print(f"  rule={r['rule']:14s} weight_norm: mean={r['weight_norm_mean']:7.1f} sd={r['weight_norm_sd']:6.1f} "
              f"range=[{r['weight_norm_min']:.1f},{r['weight_norm_max']:.1f}]   "
              f"action_sat: mean={r['action_sat_mean']:.3f} sd={r['action_sat_sd']:.3f}")

    print(f"\n=== Pointwise paired comparisons, succ_r0.05 (squared vs deterministic, no Holm -- exploratory grid) ===")
    pw_succ = pointwise_comparisons(rows, "succ_r0.05")
    for r in sorted(pw_succ, key=lambda r: (r["n_links"], r["label"], r["condition"])):
        print(fmt_row(r, ["n_links", "label", "condition"], mde=mde_succ))

    print(f"\n=== Pointwise paired comparisons, final_dist_mean (squared vs deterministic) ===")
    pw_dist = pointwise_comparisons(rows, "final_dist_mean")
    for r in sorted(pw_dist, key=lambda r: (r["n_links"], r["label"], r["condition"])):
        print(fmt_row(r, ["n_links", "label", "condition"], mde=mde_dist))

    print(f"\n=== Spread: SD ratio squared/deterministic, succ_r0.05 (matched-seed paired bootstrap) ===")
    sp_succ = spread_comparisons(rows, "succ_r0.05")
    n_sig_wider = sum(1 for r in sp_succ if r["sig_ci_excludes_1"] and r["sd_ratio"] > 1)
    for r in sorted(sp_succ, key=lambda r: (r["n_links"], r["label"], r["condition"])):
        sig = "*" if r["sig_ci_excludes_1"] else " "
        print(f"  n_links={r['n_links']} {r['label']:16s} {r['condition']:10s} "
              f"sd_sq={r['sd_squared']:6.2f} sd_det={r['sd_deterministic']:6.2f} "
              f"ratio={r['sd_ratio']:5.2f} [{r['ci_lo']:5.2f},{r['ci_hi']:5.2f}] {sig}")
    print(f"cells where squared spread is significantly wider (of {len(sp_succ)}): {n_sig_wider}")

    print(f"\n=== Decomposition pattern: drop from exact (succ_r0.05), per rule ===")
    pat = decomposition_pattern(rows, n_links_list)
    for n_links in n_links_list:
        for rule in ("squared", "deterministic"):
            sel = [r for r in pat if r["n_links"] == n_links and r["rule"] == rule]
            print(f" -- n_links={n_links} rule={rule} --")
            for r in sorted(sel, key=lambda r: (r["label"], r["condition"])):
                tag = "within MDE of exact" if r["within_mde_of_exact"] else "DROPS >= MDE from exact"
                print(f"   {r['label']:16s} {r['condition']:10s} succ={r['cell_succ']:5.1f}% "
                      f"(exact={r['exact_succ']:5.1f}%, drop={r['drop_from_exact']:+6.1f}pp) {tag}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "result.json").write_text(json.dumps(dict(
        source_run=str(run_dir.relative_to(ROOT)), mde_succ_pp=mde_succ, mde_dist=mde_dist,
        monitoring=mon, pointwise_succ=pw_succ, pointwise_dist=pw_dist,
        spread_succ=sp_succ, decomposition_pattern=pat,
    ), indent=2))
    print(f"\nwrote {OUT_DIR}/result.json")


if __name__ == "__main__":
    main()
