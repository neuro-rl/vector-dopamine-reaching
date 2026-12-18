"""Verification + correction of the Pratt zero-handling bug flagged during
a shortened-manuscript review (Dec 2026).

Bug: in stats_r_exp5_r_exp6_r_exp2.paired_exact_test, the exact permutation null
distribution was built by flipping the sign of EVERY point's rank --
`np.sum(np.array(bits) * ranks)` over bits in {+1,-1}^n for all n points --
including points with a zero paired difference. A zero difference has no
sign to flip (sign(0)=0 always, both in the data and under any relabeling
of which arm is "positive"), so its rank must contribute exactly 0 in every
permutation, not +-rank. The observed statistic already got this right
(sign(diffs)*ranks, and sign(0)=0 zeroes the zero-diff terms out) -- only
the null distribution was wrong, and only when at least one paired
difference is exactly zero.

This script recomputes every one of the project's exact permutation tests
(families F1-F7 across e8/e3/e5/e9 raw results -- the full battery, not
just the two already in the paper tables) with both the ORIGINAL (buggy)
and CORRECTED null distribution, from the existing raw result JSONs with
no new simulation, and reports every case where (a) any paired difference
is exactly zero at all, since those are the only cases the bug can affect,
and (b) the correction changes the raw p-value, the Holm-adjusted
significance call, or by how much.

    micromamba run -n snn310 python stats_pratt_fix.py
"""
import itertools
import json

import numpy as np

from stats_r_exp5_r_exp6_r_exp2 import (
    load_e8, load_e3, load_e5, e8_cells, e8_vec, e3_vec, e5_vec,
    holm_bonferroni, SEEDS,
)
from stats_r_exp4_check import load_e9, e9_vec


def _ranks_with_zeros(absd):
    n = len(absd)
    order = np.argsort(absd, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    for v in np.unique(absd):
        mask = absd == v
        ranks[mask] = ranks[mask].mean()
    return ranks


def pratt_exact_test_corrected(a, b, n_boot=20000, rng=None):
    """Corrected version: ranks computed over all n points (zeros included,
    Pratt midranking), but the permutation null distribution only flips
    the sign of NONZERO-difference points. Zero-difference points
    contribute 0 to both the observed statistic and every null draw."""
    if rng is None:
        rng = np.random.default_rng(12345)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    diffs = a - b
    absd = np.abs(diffs)
    ranks = _ranks_with_zeros(absd)
    nonzero = diffs != 0
    obs_stat = float(np.sum(np.sign(diffs) * ranks))

    if not nonzero.any():
        p_exact = 1.0
    else:
        nz_ranks = ranks[nonzero]
        k = len(nz_ranks)
        null_stats = np.empty(2 ** k)
        for i, bits in enumerate(itertools.product([1, -1], repeat=k)):
            null_stats[i] = np.sum(np.array(bits) * nz_ranks)
        p_exact = float(np.mean(np.abs(null_stats) >= abs(obs_stat) - 1e-9))

    # Rank-biserial effect size: a DIFFERENT convention from p_exact above.
    # p_exact uses Pratt's method (zeros ranked, never flipped, so they
    # can never contribute to the permutation null). This effect size
    # instead drops zero-diff seeds entirely from both numerator and
    # denominator, so +-1 means every NON-TIED seed favors one side, not
    # every seed. None of the comparisons reported in the paper has a tied
    # seed, so this choice never changes a printed number -- the
    # all-ranks-included convention gives the exact same value there.
    pos = ranks[diffs > 0].sum()
    neg = ranks[diffs < 0].sum()
    total = ranks[diffs != 0].sum()
    r_rb = float((pos - neg) / total) if total > 0 else 0.0

    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return dict(
        n=n, mean_a=float(a.mean()), sd_a=float(a.std(ddof=1)),
        mean_b=float(b.mean()), sd_b=float(b.std(ddof=1)),
        mean_diff=float(diffs.mean()), median_diff=float(np.median(diffs)),
        ci_lo=float(ci_lo), ci_hi=float(ci_hi),
        rank_biserial=r_rb, p_exact=p_exact, n_zero_diffs=int((~nonzero).sum()),
    )


def pratt_exact_test_original(a, b, n_boot=20000, rng=None):
    if rng is None:
        rng = np.random.default_rng(12345)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    diffs = a - b
    absd = np.abs(diffs)
    ranks = _ranks_with_zeros(absd)
    obs_stat = float(np.sum(np.sign(diffs) * ranks))

    if np.all(diffs == 0):
        p_exact = 1.0
    else:
        null_stats = np.empty(2 ** n)
        for i, bits in enumerate(itertools.product([1, -1], repeat=n)):
            null_stats[i] = np.sum(np.array(bits) * ranks)
        p_exact = float(np.mean(np.abs(null_stats) >= abs(obs_stat) - 1e-9))

    return p_exact, int((diffs == 0).sum())


def build_all_pairs():
    """Every paired (a, b, tag) comparison in the project's statistical
    battery -- F1..F7 -- rebuilt straight from the raw per-seed result
    JSONs, mirroring stats_r_exp5_r_exp6_r_exp2 / stats_r_exp4_check exactly."""
    e8_rows = load_e8()
    e3_rows = load_e3()
    e5_rows = load_e5()
    e9_rows = load_e9()
    cells = e8_cells(e8_rows)

    pairs = []
    for (n_links, kind, label, cond) in cells:
        geom = e8_vec(e8_rows, n_links, kind, label, cond, "geometric_learned")
        direct = e8_vec(e8_rows, n_links, kind, label, cond, "direct_controller")
        scalar = e8_vec(e8_rows, n_links, kind, label, cond, "scalar")
        prop = e9_vec(e9_rows, n_links, kind, label, cond)
        tag = dict(n_links=n_links, kind=kind, label=label, condition=cond)
        pairs.append(("F1", geom, direct, dict(tag, comparison="geometric_vs_direct")))
        pairs.append(("F2", geom, scalar, dict(tag, comparison="geometric_vs_scalar")))
        pairs.append(("F6", geom, prop, dict(tag, comparison="geometric_vs_proportional")))
        pairs.append(("F7", prop, direct, dict(tag, comparison="proportional_vs_bangbang")))

    by_nkl = {}
    for (n_links, kind, label, cond) in cells:
        by_nkl.setdefault((n_links, kind, label), set()).add(cond)
    targets = [k for k, conds in by_nkl.items() if {"jac_only", "state_only"} <= conds]
    for method in ("geometric_learned", "direct_controller"):
        for (n_links, kind, label) in sorted(targets):
            jac = e8_vec(e8_rows, n_links, kind, label, "jac_only", method)
            state = e8_vec(e8_rows, n_links, kind, label, "state_only", method)
            pairs.append(("F3", jac, state, dict(n_links=n_links, kind=kind, label=label,
                                                  method=method, comparison="jac_vs_state")))

    for n_links in (2, 3, 4, 5, 6):
        vec = e5_vec(e5_rows, n_links, "constant_length", "vector")
        intended = e5_vec(e5_rows, n_links, "constant_length", "intended")
        pairs.append(("F4", vec, intended, dict(n_links=n_links, comparison="constant_length")))

    for n_links in (2, 3, 4, 5, 6):
        correct = e3_vec(e3_rows, n_links, "geometric_correct")
        shuffled = e3_vec(e3_rows, n_links, "geometric_shuffled")
        pairs.append(("F5", correct, shuffled, dict(n_links=n_links, comparison="shuffle")))

    return pairs


def main():
    pairs = build_all_pairs()
    print(f"Checked {len(pairs)} paired tests across families F1-F7.\n")

    zero_cases = []
    changed_sig = []
    by_family = {}
    for fam, a, b, tag in pairs:
        p_orig, n_zero = pratt_exact_test_original(a, b)
        r_corr = pratt_exact_test_corrected(a, b)
        p_corr = r_corr["p_exact"]
        by_family.setdefault(fam, []).append((tag, p_orig, p_corr, n_zero))
        if n_zero > 0:
            zero_cases.append((fam, tag, n_zero, p_orig, p_corr))

    print(f"Paired tests with at least one exact-zero difference: {len(zero_cases)} / {len(pairs)}")
    for fam, tag, n_zero, p_orig, p_corr in zero_cases:
        flag = "  <-- p CHANGED" if abs(p_orig - p_corr) > 1e-9 else ""
        print(f"  [{fam}] {tag}  n_zero_diffs={n_zero}  p_orig={p_orig:.4f}  p_corrected={p_corr:.4f}{flag}")

    print("\nNow re-running Holm-Bonferroni within each family on corrected p-values, "
          "comparing significance calls against the original.")
    for fam, rows in by_family.items():
        orig_records = [dict(p_exact=p_orig) for (_, p_orig, _, _) in rows]
        corr_records = [dict(p_exact=p_corr) for (_, _, p_corr, _) in rows]
        holm_bonferroni(orig_records)
        holm_bonferroni(corr_records)
        n_sig_orig = sum(r["sig_holm"] for r in orig_records)
        n_sig_corr = sum(r["sig_holm"] for r in corr_records)
        any_flip = any(o["sig_holm"] != c["sig_holm"] for o, c in zip(orig_records, corr_records))
        print(f"  {fam}: n={len(rows)}  sig_orig={n_sig_orig}  sig_corrected={n_sig_corr}  "
              f"any significance call flipped: {any_flip}")

    if not zero_cases:
        print("\nCONCLUSION: no paired comparison in the entire statistical battery has an exact-zero "
              "difference, so the null-distribution bug (zero-diff ranks allowed to flip sign) could "
              "not have altered any p-value, Holm-adjusted call, or reported number in the paper. "
              "The implementation bug exists and is fixed here, but it is provably inert on this dataset.")


if __name__ == "__main__":
    main()
