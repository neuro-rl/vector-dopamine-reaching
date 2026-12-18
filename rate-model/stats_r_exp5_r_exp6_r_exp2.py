"""Statistics on existing runs, no new simulation (Step 1 of the
post-decomposition revision round). Computes, for the
five comparison families the reviewer marked essential/high, a paired
exact permutation test on the Wilcoxon signed-rank statistic (not the
normal approximation -- the data has exact zeros and ties, which the
normal approximation handles poorly and scipy's own exact mode does not
support under ties), with rank-biserial effect size, a percentile
bootstrap 95% CI on the mean paired difference, the paired mean/median
difference, and the plain per-side mean +/- SD.

Pairing validity (checked, not assumed): every evaluation in this
battery is drawn through phase2_harness.rollout_episodes, which seeds
the environment RNG as `900 + seed` regardless of which policy/
controller/condition is being evaluated -- so for a fixed seed, every
method/condition sees the exact same sequence of targets and initial
arm configurations. That is what makes seed-paired comparison valid
here (confirmed directly below for e8's scalar rows: identical across
every label/condition at a given (n_links, seed), as the deterministic
shared eval RNG predicts) rather than assumed.

Five families, each Holm-Bonferroni corrected within itself (not pooled
across families):
  F1: mismatch learned-geometric vs direct controller -- full e8 Part-A
      grid (every n_links x label x condition cell), metric succ_r0.05.
  F2: mismatch learned-geometric vs scalar -- same grid, same metric.
  F3: Jacobian-only vs state-only -- e8 grid, both geometric_learned and
      direct_controller, at every (n_links, kind, label) that has both
      conditions, metric succ_r0.05.
  F4: constant-length geometric (vector) vs scalar (intended) -- e5,
      sweep=constant_length, every n_links, metric succ.
  F5: shuffle correct vs scrambled -- e3, geometric_correct vs
      geometric_shuffled, every n_links, metric succ.

    micromamba run -n snn310 python stats_r_exp5_r_exp6_r_exp2.py
"""
import json
import itertools
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
E8_PATH = ROOT / "runs/20261205-234011_r_exp5_jacobian_state_decomposition/result.json"
E3_PATH = ROOT / "runs/20261205-233950_r_exp6_shuffled_credit/result.json"
# This one is NOT a fresh run.py output -- the constant_length/n_links=6/
# vector cell is chaotically sensitive and not bit-reproducible run to
# run, so this points at a frozen copy of the original run that the
# paper's reported numbers for that cell actually come from. See
# runs/20261203-100300_r_exp2_constant_length_frozen_paper_source/NOTE.txt.
E5_PATH = ROOT / "runs/20261203-100300_r_exp2_constant_length_frozen_paper_source/result.json"
OUT_DIR = ROOT / "stats_r_exp5_r_exp6_r_exp2"
SEEDS = list(range(10))
N_BOOT = 20000
RNG = np.random.default_rng(12345)


# ----------------------------------------------------------------------
# Core paired test: exact sign-flip permutation on the Wilcoxon
# signed-rank statistic, full enumeration (2**10 = 1024 sign patterns).
# ----------------------------------------------------------------------

def _signed_rank_stat(diffs):
    """Sum of ranks (by |diff|, Pratt midranks for ties, zeros included
    with rank 0 contribution) assigned the sign of each diff. This is
    the classic Wilcoxon signed-rank statistic W = sum(sign(d)*rank(|d|))
    generalized to tolerate zeros/ties (Pratt's method: zeros get the
    lowest ranks and contribute 0 since sign(0)=0)."""
    diffs = np.asarray(diffs, dtype=float)
    absd = np.abs(diffs)
    # average (mid)ranks over all n points, zeros included
    order = np.argsort(absd, kind="mergesort")
    ranks = np.empty(len(absd))
    ranks[order] = np.arange(1, len(absd) + 1)
    # resolve ties via average rank
    for v in np.unique(absd):
        mask = absd == v
        ranks[mask] = ranks[mask].mean()
    return float(np.sum(np.sign(diffs) * ranks))


def paired_exact_test(a, b):
    """a, b: length-n arrays, paired by index (seed). Returns dict with
    the two-sided exact permutation p-value on the signed-rank
    statistic, the rank-biserial effect size, bootstrap 95% CI and
    mean/median of the paired difference, and each side's mean+/-SD."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    diffs = a - b
    obs_stat = _signed_rank_stat(diffs)

    if np.all(diffs == 0):
        p_exact = 1.0
    else:
        absd = np.abs(diffs)
        order = np.argsort(absd, kind="mergesort")
        ranks = np.empty(n)
        ranks[order] = np.arange(1, n + 1)
        for v in np.unique(absd):
            mask = absd == v
            ranks[mask] = ranks[mask].mean()
        # Pratt's method: zeros are ranked alongside the nonzero
        # differences (above, so they occupy the lowest midranks), but a
        # zero difference has no sign to flip and must contribute exactly
        # 0 in every permutation, not +-rank. Only the nonzero-difference
        # ranks are enumerated over sign-flip assignments; zero-diff ranks
        # are dropped from the permutation entirely (fixed at 0 always).
        nz_ranks = ranks[diffs != 0]
        k = len(nz_ranks)
        null_stats = np.empty(2 ** k)
        for i, bits in enumerate(itertools.product([1, -1], repeat=k)):
            null_stats[i] = np.sum(np.array(bits) * nz_ranks)
        p_exact = float(np.mean(np.abs(null_stats) >= abs(obs_stat) - 1e-9))

    # rank-biserial correlation (matched-pairs), Kerby's simple-difference
    # formula: (sum of + ranks - sum of - ranks) / total rank sum. Note this
    # is a DIFFERENT convention from p_exact above: p_exact uses Pratt's
    # method (zeros are ranked alongside the nonzero diffs, but never flip
    # sign, so they can never contribute to the permutation null). The
    # effect size below instead drops zero-diff seeds entirely, from both
    # the numerator AND the denominator -- so +-1 means every NON-TIED seed
    # favors one side, not every seed. None of the comparisons reported in
    # the paper has a tied (zero-diff) seed, so this choice never changes a
    # printed number -- the all-ranks-included convention gives the exact
    # same value there.
    absd = np.abs(diffs)
    order = np.argsort(absd, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    for v in np.unique(absd):
        mask = absd == v
        ranks[mask] = ranks[mask].mean()
    pos = ranks[diffs > 0].sum()
    neg = ranks[diffs < 0].sum()
    total = ranks[diffs != 0].sum()
    r_rb = float((pos - neg) / total) if total > 0 else 0.0

    # percentile bootstrap 95% CI on the mean paired difference
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return dict(
        n=n, mean_a=float(a.mean()), sd_a=float(a.std(ddof=1)),
        mean_b=float(b.mean()), sd_b=float(b.std(ddof=1)),
        mean_diff=float(diffs.mean()), median_diff=float(np.median(diffs)),
        ci_lo=float(ci_lo), ci_hi=float(ci_hi),
        rank_biserial=r_rb, p_exact=p_exact,
    )


def holm_bonferroni(records, p_key="p_exact"):
    """In place: adds 'p_holm' and 'sig_holm' (alpha=0.05) to each dict
    in records, Holm-Bonferroni within this list only."""
    order = sorted(range(len(records)), key=lambda i: records[i][p_key])
    m = len(records)
    running_max = 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * records[i][p_key]
        running_max = max(running_max, adj)
        p_holm = min(1.0, running_max)
        records[i]["p_holm"] = p_holm
        records[i]["sig_holm"] = p_holm < 0.05
    return records


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------

def load_e8():
    return json.loads(E8_PATH.read_text())["results"]["part_a"]


def load_e3():
    return json.loads(E3_PATH.read_text())["results"]


def load_e5():
    # Frozen archival copy, not a run.py output -- bare list, no "results"
    # wrapper. See the E5_PATH comment above.
    return json.loads(E5_PATH.read_text())


def e8_vec(rows, n_links, kind, label, condition, method, field="succ_r0.05"):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["n_links"] == n_links and r["kind"] == kind and r["label"] == label
               and r["condition"] == condition and r["method"] == method}
    assert sorted(by_seed) == SEEDS, (n_links, kind, label, condition, method, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


def e8_cells(rows):
    """All distinct (n_links, kind, label, condition) grid cells."""
    seen = []
    for r in rows:
        key = (r["n_links"], r["kind"], r["label"], r["condition"])
        if key not in seen:
            seen.append(key)
    return seen


def e3_vec(rows, n_links, method, field="succ"):
    by_seed = {r["seed"]: r[field] for r in rows if r["n_links"] == n_links and r["method"] == method}
    assert sorted(by_seed) == SEEDS
    return np.array([by_seed[s] for s in SEEDS])


def e5_vec(rows, n_links, sweep, variant, field="succ"):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["n_links"] == n_links and r["sweep"] == sweep and r["variant"] == variant}
    assert sorted(by_seed) == SEEDS
    return np.array([by_seed[s] for s in SEEDS])


# ----------------------------------------------------------------------
# Sanity check: scalar's eval is identical across labels/conditions at
# a fixed (n_links, seed), as the shared 900+seed eval RNG predicts.
# ----------------------------------------------------------------------

def check_scalar_identity(rows):
    bad = []
    for n_links in (3, 5):
        cells = [c for c in e8_cells(rows) if c[0] == n_links]
        ref = None
        for (nl, kind, label, cond) in cells:
            v = e8_vec(rows, nl, kind, label, cond, "scalar")
            if ref is None:
                ref = v
            elif not np.allclose(v, ref):
                bad.append((nl, kind, label, cond))
    return bad


# ----------------------------------------------------------------------
# Families
# ----------------------------------------------------------------------

def family_f1_f2(rows):
    cells = e8_cells(rows)
    f1, f2 = [], []
    for (n_links, kind, label, cond) in cells:
        geom = e8_vec(rows, n_links, kind, label, cond, "geometric_learned")
        direct = e8_vec(rows, n_links, kind, label, cond, "direct_controller")
        scalar = e8_vec(rows, n_links, kind, label, cond, "scalar")
        tag = dict(n_links=n_links, kind=kind, label=label, condition=cond)
        r1 = paired_exact_test(geom, direct); r1.update(tag); r1["comparison"] = "geometric_vs_direct"
        r2 = paired_exact_test(geom, scalar); r2.update(tag); r2["comparison"] = "geometric_vs_scalar"
        f1.append(r1); f2.append(r2)
    holm_bonferroni(f1); holm_bonferroni(f2)
    return f1, f2


def family_f3(rows):
    cells = e8_cells(rows)
    # (n_links, kind, label) that have both jac_only and state_only
    by_nkl = {}
    for (n_links, kind, label, cond) in cells:
        by_nkl.setdefault((n_links, kind, label), set()).add(cond)
    targets = [k for k, conds in by_nkl.items() if {"jac_only", "state_only"} <= conds]
    out = []
    for method in ("geometric_learned", "direct_controller"):
        for (n_links, kind, label) in sorted(targets):
            jac = e8_vec(rows, n_links, kind, label, "jac_only", method)
            state = e8_vec(rows, n_links, kind, label, "state_only", method)
            r = paired_exact_test(jac, state)
            r.update(dict(n_links=n_links, kind=kind, label=label, method=method,
                          comparison="jac_only_vs_state_only"))
            out.append(r)
    holm_bonferroni(out)
    return out


def family_f4(rows5):
    out = []
    for n_links in (2, 3, 4, 5, 6):
        vec = e5_vec(rows5, n_links, "constant_length", "vector")
        intended = e5_vec(rows5, n_links, "constant_length", "intended")
        r = paired_exact_test(vec, intended)
        r.update(dict(n_links=n_links, comparison="constant_length_geometric_vs_scalar"))
        out.append(r)
    holm_bonferroni(out)
    return out


def family_f5(rows3):
    out = []
    for n_links in (2, 3, 4, 5, 6):
        correct = e3_vec(rows3, n_links, "geometric_correct")
        shuffled = e3_vec(rows3, n_links, "geometric_shuffled")
        r = paired_exact_test(correct, shuffled)
        r.update(dict(n_links=n_links, comparison="shuffle_correct_vs_scrambled"))
        out.append(r)
    holm_bonferroni(out)
    return out


def fmt_row(r, extra_keys):
    tag = " ".join(f"{k}={r[k]}" for k in extra_keys)
    sig = "*" if r["sig_holm"] else " "
    return (f"{tag:55s} mean_a={r['mean_a']:6.1f} mean_b={r['mean_b']:6.1f} "
            f"diff={r['mean_diff']:7.1f} [{r['ci_lo']:7.1f},{r['ci_hi']:7.1f}] "
            f"r_rb={r['rank_biserial']:+.2f} p={r['p_exact']:.4f} p_holm={r['p_holm']:.4f} {sig}")


def main():
    e8_rows = load_e8()
    e3_rows = load_e3()
    e5_rows = load_e5()

    bad = check_scalar_identity(e8_rows)
    print(f"[pairing check] scalar identical across labels/conditions at fixed (n_links,seed): "
          f"{'OK, no mismatches' if not bad else 'MISMATCH ' + str(bad)}")

    f1, f2 = family_f1_f2(e8_rows)
    f3 = family_f3(e8_rows)
    f4 = family_f4(e5_rows)
    f5 = family_f5(e3_rows)

    print(f"\n=== F1: geometric_learned vs direct_controller (n={len(f1)} cells, succ_r0.05) ===")
    for r in sorted(f1, key=lambda r: (r["n_links"], r["kind"], r["label"], r["condition"])):
        print(fmt_row(r, ["n_links", "kind", "label", "condition"]))
    print(f"significant after Holm (of {len(f1)}): {sum(r['sig_holm'] for r in f1)}")

    print(f"\n=== F2: geometric_learned vs scalar (n={len(f2)} cells, succ_r0.05) ===")
    for r in sorted(f2, key=lambda r: (r["n_links"], r["kind"], r["label"], r["condition"])):
        print(fmt_row(r, ["n_links", "kind", "label", "condition"]))
    print(f"significant after Holm (of {len(f2)}): {sum(r['sig_holm'] for r in f2)}")

    print(f"\n=== F3: jac_only vs state_only (n={len(f3)} cells, succ_r0.05) ===")
    for r in sorted(f3, key=lambda r: (r["method"], r["n_links"], r["kind"], r["label"])):
        print(fmt_row(r, ["method", "n_links", "kind", "label"]))
    print(f"significant after Holm (of {len(f3)}): {sum(r['sig_holm'] for r in f3)}")

    print(f"\n=== F4: constant-length geometric vs scalar (n={len(f4)} cells, succ) ===")
    for r in sorted(f4, key=lambda r: r["n_links"]):
        print(fmt_row(r, ["n_links"]))
    print(f"significant after Holm (of {len(f4)}): {sum(r['sig_holm'] for r in f4)}")

    print(f"\n=== F5: shuffle correct vs scrambled (n={len(f5)} cells, succ) ===")
    for r in sorted(f5, key=lambda r: r["n_links"]):
        print(fmt_row(r, ["n_links"]))
    print(f"significant after Holm (of {len(f5)}): {sum(r['sig_holm'] for r in f5)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "result.json").write_text(json.dumps(
        dict(pairing_check_bad=bad, f1=f1, f2=f2, f3=f3, f4=f4, f5=f5), indent=2))
    print(f"\nwrote {OUT_DIR}/result.json")


if __name__ == "__main__":
    main()
