"""Statistics on E11 (experiments/r_exp21_lambda_gate.py): does the
gate-variance parameter lambda affect mean performance, is any effect
monotonic, does the gate's variance (not just lambda itself) drive
outcome spread, does the coupling between the gate and the action
noise matter, and does the gate's SHAPE matter beyond its first two
moments.

n=30 seeds per cell -- stats_r_exp5_r_exp6_r_exp2.py's paired_exact_test fully
enumerates 2**k sign-flip patterns, fine at its own n=10 (2**10=1024)
but infeasible at n=30 (2**30 ~ 1e9). paired_test_mc below keeps the
same statistic (Wilcoxon signed-rank, Pratt midranks for ties/zeros)
and the same rank-biserial effect size, but estimates the permutation
p-value and a bootstrap CI on the effect size via a large (100k) random
sample of sign-flip patterns instead of exhaustive enumeration -- a
Monte Carlo permutation test, not an approximation of a different
statistic. holm_bonferroni is reused as-is (works for any n).

    micromamba run -n snn310 python stats_r_exp21_lambda_gate.py
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, spearmanr

from stats_r_exp5_r_exp6_r_exp2 import _signed_rank_stat, holm_bonferroni

# Audit correction: Levene's test assumes independent samples; it was
# being applied to seed-MATCHED samples
# (same 30 seeds at lambda=1 and lambda=0), which is wrong. It has been
# removed as a decision criterion. The paired bootstrap CI on the SD
# ratio (already computed below, just not previously the headline) is
# the correct tool for matched seeds and is now what "significant"
# means for the spread question: the CI excludes 1.0.

ROOT = Path(__file__).resolve().parent
RUN_GLOB = "runs/*_r_exp21_lambda_gate"
OUT_DIR = ROOT / "stats_r_exp21_lambda_gate"
SEEDS = list(range(30))
N_BOOT = 20000
N_MC_PERM = 100000
RNG = np.random.default_rng(13579)


def exact_signed_rank_test(diffs):
    """Two-sided exact permutation p-value on the one-sample Wilcoxon
    signed-rank statistic, Pratt's zero handling (zeros get midranks but
    drop out of the sign-flip enumeration, since sign(0)=0 contributes
    nothing in every assignment) -- the same procedure the paper
    describes for every other test, not scipy's normal approximation.

    Full enumeration is infeasible at k up to 30 (2**30 ~ 1e9), but the
    achievable doubled-rank sum is bounded by +-sum(doubled ranks) <=
    +-2*(1+...+30) = +-930 regardless of k, so a dynamic-programming
    convolution over that bounded range (at most ~1861 distinct sums)
    gives the exact null distribution directly. Midranks from ties are
    always multiples of 0.5, so doubling them is always exact."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    absd = np.abs(diffs)
    order = np.argsort(absd, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    for v in np.unique(absd):
        mask = absd == v
        ranks[mask] = ranks[mask].mean()
    obs_stat = float(np.sum(np.sign(diffs) * ranks))

    nz_ranks = ranks[diffs != 0]
    k = len(nz_ranks)
    if k == 0:
        return obs_stat, 1.0
    doubled = [int(round(r * 2)) for r in nz_ranks]

    freq = {0: 1}
    for dr in doubled:
        new_freq = {}
        for s, c in freq.items():
            new_freq[s + dr] = new_freq.get(s + dr, 0) + c
            new_freq[s - dr] = new_freq.get(s - dr, 0) + c
        freq = new_freq

    doubled_obs = 2.0 * obs_stat
    total_count = 2 ** k
    extreme_count = sum(c for s, c in freq.items() if abs(s) >= abs(doubled_obs) - 1e-6)
    p_exact = float(extreme_count / total_count)
    return obs_stat, p_exact


def _find_run_dir():
    candidates = sorted(p for p in ROOT.glob(RUN_GLOB) if not p.name.endswith("_smoke"))
    if not candidates:
        raise FileNotFoundError(f"no run dir matching {RUN_GLOB} under {ROOT} -- run "
                                 f"configs/r_exp21_lambda_gate.py via run.py first")
    return candidates[-1]


def load_rows(run_dir=None):
    run_dir = run_dir or _find_run_dir()
    d = json.loads((run_dir / "result.json").read_text())
    return d["results"]["rows"], d["results"]["gate_moments_check"], run_dir


# ----------------------------------------------------------------------
# Monte Carlo paired signed-rank test (n=30 -- exact enumeration infeasible)
# ----------------------------------------------------------------------

def paired_test_mc(a, b, n_mc=N_MC_PERM, rng=RNG):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    diffs = a - b
    obs_stat = _signed_rank_stat(diffs)

    absd = np.abs(diffs)
    order = np.argsort(absd, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    for v in np.unique(absd):
        mask = absd == v
        ranks[mask] = ranks[mask].mean()

    if np.all(diffs == 0):
        p_mc = 1.0
    else:
        nz_ranks = ranks[diffs != 0]
        k = len(nz_ranks)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_mc, k))
        null_stats = signs @ nz_ranks
        # +1/+1 correction (standard for an MC permutation p-value): the
        # observed assignment is itself a valid permutation, so it must
        # count as one, keeping p_mc > 0 even if no sampled permutation
        # matches or exceeds |obs_stat|.
        p_mc = float((np.sum(np.abs(null_stats) >= abs(obs_stat) - 1e-9) + 1) / (n_mc + 1))

    pos, neg, total = ranks[diffs > 0].sum(), ranks[diffs < 0].sum(), ranks[diffs != 0].sum()
    r_rb = float((pos - neg) / total) if total > 0 else 0.0

    idx = RNG.integers(0, n, size=(N_BOOT, n))
    boot_diffs = diffs[idx]
    boot_means = boot_diffs.mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # bootstrap CI on the rank-biserial effect size itself (paired
    # spec's own "effect sizes ... with paired confidence intervals")
    boot_rb = []
    for row in boot_diffs:
        ad = np.abs(row)
        ordb = np.argsort(ad, kind="mergesort")
        rk = np.empty(n)
        rk[ordb] = np.arange(1, n + 1)
        for v in np.unique(ad):
            m = ad == v
            rk[m] = rk[m].mean()
        p_, n_, t_ = rk[row > 0].sum(), rk[row < 0].sum(), rk[row != 0].sum()
        boot_rb.append((p_ - n_) / t_ if t_ > 0 else 0.0)
    rb_lo, rb_hi = np.percentile(boot_rb, [2.5, 97.5])

    return dict(
        n=n, mean_a=float(a.mean()), sd_a=float(a.std(ddof=1)),
        mean_b=float(b.mean()), sd_b=float(b.std(ddof=1)),
        mean_diff=float(diffs.mean()), median_diff=float(np.median(diffs)),
        ci_lo=float(ci_lo), ci_hi=float(ci_hi),
        rank_biserial=r_rb, rb_ci_lo=float(rb_lo), rb_ci_hi=float(rb_hi),
        p_mc=p_mc,
    )


def fmt_mc_row(r, extra_keys):
    tag = " ".join(f"{k}={r[k]}" for k in extra_keys)
    sig = "*" if r.get("sig_holm") else " "
    return (f"{tag:45s} mean_a={r['mean_a']:7.4f} mean_b={r['mean_b']:7.4f} "
            f"diff={r['mean_diff']:+8.4f} [{r['ci_lo']:+8.4f},{r['ci_hi']:+8.4f}] "
            f"r_rb={r['rank_biserial']:+.2f} [{r['rb_ci_lo']:+.2f},{r['rb_ci_hi']:+.2f}] "
            f"p={r['p_mc']:.5f} p_holm={r.get('p_holm', float('nan')):.5f} {sig}")


# ----------------------------------------------------------------------
# Data access helpers
# ----------------------------------------------------------------------

def vec_part2(rows, n_links, lam, field="dist_mean"):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["part"] == "part2_dose_response" and r["n_links"] == n_links and r["lam"] == lam}
    assert sorted(by_seed) == SEEDS, (n_links, lam, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


def vec_part3(rows, n_links, gate_type, field="dist_mean"):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["part"] == "part3_gate_shape" and r["n_links"] == n_links and r["gate_type"] == gate_type}
    assert sorted(by_seed) == SEEDS, (n_links, gate_type, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


def vec_part4(rows, n_links, sigma, field="dist_mean"):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["part"] == "part4_sigma_robustness" and r["n_links"] == n_links and r["sigma"] == sigma}
    assert sorted(by_seed) == SEEDS, (n_links, sigma, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


# ----------------------------------------------------------------------
# Part 2 analyses
# ----------------------------------------------------------------------

def part2_friedman(rows, lambdas, n_links_list, field="dist_mean"):
    out = []
    for n_links in n_links_list:
        groups = [vec_part2(rows, n_links, lam, field) for lam in lambdas]
        stat, p = friedmanchisquare(*groups)
        out.append(dict(n_links=n_links, field=field, friedman_stat=float(stat), friedman_p=float(p)))
    return out


def part2_monotonic_trend(rows, lambdas, n_links_list, field="dist_mean"):
    """Per-seed Spearman rho between lambda and the metric across the 6
    lambda points, then a one-sample Wilcoxon test of those 30 rhos
    against 0 ("within-seed trend analysis")."""
    out = []
    for n_links in n_links_list:
        mat = np.stack([vec_part2(rows, n_links, lam, field) for lam in lambdas], axis=1)  # (30 seeds, 6 lambdas)
        rhos = np.array([spearmanr(lambdas, mat[i]).statistic for i in range(mat.shape[0])])
        stat, p = exact_signed_rank_test(rhos) if np.any(rhos != 0) else (0.0, 1.0)
        idx = RNG.integers(0, len(rhos), size=(N_BOOT, len(rhos)))
        boot_mean = rhos[idx].mean(axis=1)
        ci_lo, ci_hi = np.percentile(boot_mean, [2.5, 97.5])
        out.append(dict(n_links=n_links, field=field, mean_rho=float(rhos.mean()),
                         ci_lo=float(ci_lo), ci_hi=float(ci_hi),
                         frac_positive=float((rhos > 0).mean()), frac_negative=float((rhos < 0).mean()),
                         wilcoxon_stat=float(stat), wilcoxon_p=float(p)))
    return out


def part2_spread_effect(rows, n_links_list, field="dist_mean"):
    """SD ratio lambda=1 vs lambda=0, matched-seed paired bootstrap CI
    (resampling the shared seed axis jointly for both sides, since
    lambda=1 and lambda=0 use the identical 30 seeds -- NOT an
    independent-samples test like Levene's, which the previous version
    of this function used and which is invalid here; see this module's
    top-of-file audit note)."""
    out = []
    for n_links in n_links_list:
        lo = vec_part2(rows, n_links, 0.0, field)
        hi = vec_part2(rows, n_links, 1.0, field)
        sd_lo, sd_hi = lo.std(ddof=1), hi.std(ddof=1)
        ratio = sd_hi / sd_lo if sd_lo > 0 else float("inf")
        idx = RNG.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))
        boot_lo = lo[idx].std(axis=1, ddof=1)
        boot_hi = hi[idx].std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_ratio = boot_hi / boot_lo
        boot_ratio = boot_ratio[np.isfinite(boot_ratio)]
        ci_lo, ci_hi = np.percentile(boot_ratio, [2.5, 97.5]) if len(boot_ratio) else (float("nan"),) * 2
        out.append(dict(n_links=n_links, field=field, sd_lambda0=float(sd_lo), sd_lambda1=float(sd_hi),
                         sd_ratio=float(ratio), sd_ratio_ci_lo=float(ci_lo), sd_ratio_ci_hi=float(ci_hi),
                         sig_ci_excludes_1=bool(ci_lo > 1.0 or ci_hi < 1.0)))
    return out


def part2_pairwise(rows, lambdas, n_links_list, field="dist_mean"):
    out = {}
    for n_links in n_links_list:
        fam = []
        for lam_a, lam_b in itertools.combinations(lambdas, 2):
            a = vec_part2(rows, n_links, lam_a, field)
            b = vec_part2(rows, n_links, lam_b, field)
            r = paired_test_mc(a, b)
            r.update(n_links=n_links, lam_a=lam_a, lam_b=lam_b, field=field)
            fam.append(r)
        holm_bonferroni(fam, p_key="p_mc")
        out[n_links] = fam
    return out


# ----------------------------------------------------------------------
# Part 3 analyses: coupling and shape
# ----------------------------------------------------------------------

def part3_shape_tests(rows, n_links_list, field="dist_mean"):
    out = {}
    for n_links in n_links_list:
        coupled = vec_part3(rows, n_links, "coupled_chi2", field)
        indep = vec_part3(rows, n_links, "indep_chi2", field)
        bern = vec_part3(rows, n_links, "bernoulli", field)
        fam = []
        r_coupling = paired_test_mc(coupled, indep)
        r_coupling.update(n_links=n_links, comparison="coupled_chi2_vs_indep_chi2", field=field)
        fam.append(r_coupling)
        r_shape = paired_test_mc(indep, bern)
        r_shape.update(n_links=n_links, comparison="indep_chi2_vs_bernoulli", field=field)
        fam.append(r_shape)
        holm_bonferroni(fam, p_key="p_mc")
        out[n_links] = fam
    return out


# ----------------------------------------------------------------------
# Part 4: sigma robustness (descriptive + Friedman)
# ----------------------------------------------------------------------

def part4_summary(rows, sigmas, n_links_list, field="dist_mean"):
    out = []
    for n_links in n_links_list:
        groups = [vec_part4(rows, n_links, s, field) for s in sigmas]
        stat, p = friedmanchisquare(*groups)
        cellstats = [dict(sigma=s, mean=float(g.mean()), sd=float(g.std(ddof=1))) for s, g in zip(sigmas, groups)]
        out.append(dict(n_links=n_links, field=field, friedman_stat=float(stat), friedman_p=float(p),
                         cells=cellstats))
    return out


# ----------------------------------------------------------------------
# Gate variance: observed vs predicted 2*lambda^2
# ----------------------------------------------------------------------

def gate_variance_tracking(rows, lambdas, n_links_list):
    out = []
    for lam in lambdas:
        vals = [r["gate_var"] for r in rows if r["part"] == "part2_dose_response" and r["lam"] == lam
                and r["n_links"] in n_links_list]
        out.append(dict(lam=lam, mean_gate_var=float(np.mean(vals)), sd_gate_var=float(np.std(vals, ddof=1)),
                         predicted=2 * lam ** 2))
    return out


def divergence_summary(rows):
    out = {}
    for part in ("part2_dose_response", "part3_gate_shape", "part4_sigma_robustness"):
        sel = [r for r in rows if r["part"] == part]
        out[part] = dict(n=len(sel), n_diverged=sum(r["diverged"] for r in sel))
    return out


def main():
    rows, moments, run_dir = load_rows()
    print(f"[data] loaded {len(rows)} rows from {run_dir}")

    lambdas = sorted(set(r["lam"] for r in rows if r["part"] == "part2_dose_response"))
    n_links_p2 = sorted(set(r["n_links"] for r in rows if r["part"] == "part2_dose_response"))
    n_links_p3 = sorted(set(r["n_links"] for r in rows if r["part"] == "part3_gate_shape"))
    sigmas_p4 = sorted(set(r["sigma"] for r in rows if r["part"] == "part4_sigma_robustness"))
    n_links_p4 = sorted(set(r["n_links"] for r in rows if r["part"] == "part4_sigma_robustness"))

    div = divergence_summary(rows)
    print("\n=== divergence flags ===")
    for part, d in div.items():
        print(f"  {part}: {d['n_diverged']}/{d['n']} diverged")

    print("\n=== Part 1 (re-reported): E[G]=1, Var[G]=2*lambda^2 (Monte Carlo) ===")
    for m in moments:
        print(f"  lambda={m['lam']:4.2f}  mean(G)={m['mean_G']:.5f}  var(G)={m['var_G']:.5f} "
              f"(predicted {m['predicted_var']:.5f})")

    gv = gate_variance_tracking(rows, lambdas, n_links_p2)
    print("\n=== gate variance, observed (trained runs) vs predicted 2*lambda^2 ===")
    for r in gv:
        print(f"  lambda={r['lam']:4.2f}  mean_gate_var={r['mean_gate_var']:.4f} "
              f"sd={r['sd_gate_var']:.4f}  predicted={r['predicted']:.4f}")

    print(f"\n=== PRIMARY: Friedman across lambda, per n_links (dist_mean) ===")
    print("  [audit note] Friedman tests for a systematic difference in RANKS across the")
    print("  matched lambda conditions, not a difference in means -- described that way below.")
    fried = part2_friedman(rows, lambdas, n_links_p2)
    for r in fried:
        print(f"  n_links={r['n_links']}  chi2={r['friedman_stat']:.3f}  p={r['friedman_p']:.5f}")

    print(f"\n=== Monotonicity: per-seed Spearman(lambda, dist_mean), one-sample Wilcoxon vs 0 ===")
    print("  [audit note] one Spearman coefficient per seed (across that seed's 6 lambda")
    print("  points), THEN a one-sample test on those 30 coefficients -- not lambda-strength")
    print("  points pooled across seeds and treated as independent.")
    mono = part2_monotonic_trend(rows, lambdas, n_links_p2)
    for r in mono:
        print(f"  n_links={r['n_links']}  mean_rho={r['mean_rho']:+.3f} "
              f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]  frac+={r['frac_positive']:.2f} "
              f"frac-={r['frac_negative']:.2f}  wilcoxon_p={r['wilcoxon_p']:.5f}")

    print(f"\n=== Spread: SD ratio lambda=1 vs lambda=0, dist_mean (matched-seed paired bootstrap, not Levene) ===")
    spread = part2_spread_effect(rows, n_links_p2)
    for r in spread:
        sig = "*" if r["sig_ci_excludes_1"] else " "
        print(f"  n_links={r['n_links']}  sd(lam=0)={r['sd_lambda0']:.4f}  sd(lam=1)={r['sd_lambda1']:.4f}  "
              f"ratio={r['sd_ratio']:.2f} [{r['sd_ratio_ci_lo']:.2f},{r['sd_ratio_ci_hi']:.2f}] {sig}")

    print(f"\n=== Pairwise lambda comparisons (dist_mean, Holm within each n_links' 15 pairs) ===")
    pairwise = part2_pairwise(rows, lambdas, n_links_p2)
    for n_links, fam in pairwise.items():
        print(f" -- n_links={n_links} --")
        for r in sorted(fam, key=lambda r: (r["lam_a"], r["lam_b"])):
            print("   " + fmt_mc_row(r, ["lam_a", "lam_b"]))
        print(f"   significant after Holm (of {len(fam)}): {sum(r['sig_holm'] for r in fam)}")

    print(f"\n=== Part 3: coupling (coupled vs indep chi2) and shape (indep chi2 vs bernoulli) ===")
    print("  [audit note] n=30, 2 joint counts, 2 comparisons -- underpowered. Absence of")
    print("  significance here is NOT evidence of equivalence between coupled/independent or")
    print("  chi2/Bernoulli; it only means no effect was detected at this seed budget.")
    shape = part3_shape_tests(rows, n_links_p3)
    for n_links, fam in shape.items():
        print(f" -- n_links={n_links} --")
        for r in fam:
            print("   " + fmt_mc_row(r, ["comparison"]))

    print(f"\n=== Part 4: sigma robustness at lambda=1 (descriptive + Friedman) ===")
    p4 = part4_summary(rows, sigmas_p4, n_links_p4)
    for r in p4:
        print(f" -- n_links={r['n_links']}: chi2={r['friedman_stat']:.3f} p={r['friedman_p']:.5f} --")
        for c in r["cells"]:
            print(f"   sigma={c['sigma']:<5}  mean={c['mean']:.4f}  sd={c['sd']:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "result.json").write_text(json.dumps(dict(
        source_run=str(run_dir.relative_to(ROOT)), divergence=div, gate_moments_check=moments,
        gate_variance_tracking=gv, friedman=fried, monotonic_trend=mono,
        spread_effect=spread, pairwise={str(k): v for k, v in pairwise.items()},
        shape_tests={str(k): v for k, v in shape.items()}, sigma_robustness=p4,
    ), indent=2))
    print(f"\nwrote {OUT_DIR}/result.json")


if __name__ == "__main__":
    main()
