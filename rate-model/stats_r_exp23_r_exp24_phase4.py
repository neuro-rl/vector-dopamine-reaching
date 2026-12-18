"""Statistics for the deterministic rule's shuffle ablation (R-exp23) and
scaling sweep (R-exp24): does it reproduce the squared rule's own
already-published shuffle and scaling results (R-exp6, R-exp2)? Reuses
R-exp6/R-exp2's own archived rows (scalar baseline, squared/"vector" rule)
rather than retraining them, since their protocols already match.

Paired exact test (10 seeds, 2**10 enumeration, same convention as
stats_r_exp5_r_exp6_r_exp2.py -- small enough here to enumerate exactly, no
Monte Carlo approximation needed).

    micromamba run -n snn310 python stats_r_exp23_r_exp24_phase4.py
"""
import json
from pathlib import Path

import numpy as np

from stats_r_exp5_r_exp6_r_exp2 import paired_exact_test, holm_bonferroni, fmt_row

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "stats_r_exp23_r_exp24_phase4"
SEEDS = list(range(10))


def _find(glob):
    candidates = sorted(p for p in ROOT.glob(glob) if not p.name.endswith("_smoke"))
    if not candidates:
        raise FileNotFoundError(f"no run dir matching {glob} under {ROOT}")
    return candidates[-1]


def load_e3():
    # Pinned to the literal original run, not a glob: a second,
    # independently-reproduced run with the same r_exp6 name now also
    # exists on disk (2026-12-09), and candidates[-1] would silently
    # prefer it over this one otherwise. Same bit-identical numbers
    # either way (confirmed), but the path should still be unambiguous.
    d = json.loads((ROOT / "runs/20261205-233950_r_exp6_shuffled_credit/result.json").read_text())
    return d["results"]


def load_e13():
    d = json.loads((_find("runs/*_r_exp23_shuffled_credit_deterministic") / "result.json").read_text())
    return d["results"]


def load_e5():
    # Pinned to the frozen original run, same as stats_r_exp5_r_exp6_r_exp2.py's
    # E5_PATH: the constant_length/n_links=6/vector cell is chaotically
    # sensitive and not bit-reproducible run to run, so the fresh rerun
    # at runs/20261205-234002_r_exp2_constant_length (74.4%) does not
    # match the paper's reported 68.9% for that cell. See
    # runs/20261203-100300_r_exp2_constant_length_frozen_paper_source/NOTE.txt.
    # Frozen archival copy, not a run.py output -- bare list, no "results" wrapper.
    return json.loads((ROOT / "runs/20261203-100300_r_exp2_constant_length_frozen_paper_source"
                        "/result.json").read_text())


def load_e14():
    d = json.loads((_find("runs/*_r_exp24_constant_length_deterministic") / "result.json").read_text())
    return d["results"]


def vec_by_method(rows, n_links, method, field="succ"):
    by_seed = {r["seed"]: r[field] for r in rows if r["n_links"] == n_links and r["method"] == method}
    assert sorted(by_seed) == SEEDS, (n_links, method, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


def vec_by_variant(rows, n_links, sweep, variant, field="succ"):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["n_links"] == n_links and r["sweep"] == sweep and r["variant"] == variant}
    assert sorted(by_seed) == SEEDS, (n_links, sweep, variant, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


# ----------------------------------------------------------------------
# E13: deterministic shuffle ablation
# ----------------------------------------------------------------------

def e13_families(e3_rows, e13_rows, n_links_list):
    f_shuffle, f_vs_scalar, f_det_vs_squared = [], [], []
    for n_links in n_links_list:
        correct_det = vec_by_method(e13_rows, n_links, "geometric_correct_deterministic")
        shuffled_det = vec_by_method(e13_rows, n_links, "geometric_shuffled_deterministic")
        scalar = vec_by_method(e3_rows, n_links, "scalar")
        correct_sq = vec_by_method(e3_rows, n_links, "geometric_correct")

        r1 = paired_exact_test(correct_det, shuffled_det)
        r1.update(n_links=n_links, comparison="deterministic_correct_vs_shuffled")
        f_shuffle.append(r1)

        r2 = paired_exact_test(correct_det, scalar)
        r2.update(n_links=n_links, comparison="deterministic_correct_vs_scalar")
        f_vs_scalar.append(r2)

        r3 = paired_exact_test(correct_det, correct_sq)
        r3.update(n_links=n_links, comparison="deterministic_vs_squared_correct_routing")
        f_det_vs_squared.append(r3)
    holm_bonferroni(f_shuffle)
    holm_bonferroni(f_vs_scalar)
    holm_bonferroni(f_det_vs_squared)
    return f_shuffle, f_vs_scalar, f_det_vs_squared


# ----------------------------------------------------------------------
# E14: deterministic scaling (constant + variable length)
# ----------------------------------------------------------------------

def e14_families(e5_rows, e14_rows, n_links_list):
    out = {}
    for sweep in ("constant_length", "variable_length"):
        f_det_vs_scalar, f_det_vs_squared = [], []
        for n_links in n_links_list:
            det = vec_by_variant(e14_rows, n_links, sweep, "deterministic")
            scalar = vec_by_variant(e5_rows, n_links, sweep, "intended")
            squared = vec_by_variant(e5_rows, n_links, sweep, "vector")

            r1 = paired_exact_test(det, scalar)
            r1.update(n_links=n_links, sweep=sweep, comparison="deterministic_vs_scalar")
            f_det_vs_scalar.append(r1)

            r2 = paired_exact_test(det, squared)
            r2.update(n_links=n_links, sweep=sweep, comparison="deterministic_vs_squared")
            f_det_vs_squared.append(r2)
        holm_bonferroni(f_det_vs_scalar)
        holm_bonferroni(f_det_vs_squared)
        out[sweep] = dict(vs_scalar=f_det_vs_scalar, vs_squared=f_det_vs_squared)
    return out


def main():
    e3_rows = load_e3()
    e13_rows = load_e13()
    e5_rows = load_e5()
    e14_rows = load_e14()
    n_links_list = (2, 3, 4, 5, 6)

    print("=== E13: deterministic-rule shuffle ablation ===")
    f_shuffle, f_vs_scalar, f_det_vs_squared = e13_families(e3_rows, e13_rows, n_links_list)
    print("\n-- correct routing vs shuffled (deterministic rule) --")
    for r in f_shuffle:
        print(fmt_row(r, ["n_links"]))
    print(f"significant after Holm (of {len(f_shuffle)}): {sum(r['sig_holm'] for r in f_shuffle)}")
    print("\n-- correct routing (deterministic) vs scalar --")
    for r in f_vs_scalar:
        print(fmt_row(r, ["n_links"]))
    print(f"significant after Holm (of {len(f_vs_scalar)}): {sum(r['sig_holm'] for r in f_vs_scalar)}")
    print("\n-- deterministic vs squared, correct routing (not pre-registered, exploratory) --")
    for r in f_det_vs_squared:
        print(fmt_row(r, ["n_links"]))

    print("\n=== E14: deterministic-rule scaling ===")
    e14_out = e14_families(e5_rows, e14_rows, n_links_list)
    for sweep, fams in e14_out.items():
        print(f"\n-- {sweep}: deterministic vs scalar --")
        for r in fams["vs_scalar"]:
            print(fmt_row(r, ["n_links"]))
        print(f"significant after Holm (of {len(fams['vs_scalar'])}): {sum(r['sig_holm'] for r in fams['vs_scalar'])}")
        print(f"\n-- {sweep}: deterministic vs squared (not pre-registered, exploratory) --")
        for r in fams["vs_squared"]:
            print(fmt_row(r, ["n_links"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "result.json").write_text(json.dumps(dict(
        e13_shuffle=f_shuffle, e13_vs_scalar=f_vs_scalar, e13_det_vs_squared=f_det_vs_squared,
        e14=e14_out,
    ), indent=2))
    print(f"\nwrote {OUT_DIR}/result.json")


if __name__ == "__main__":
    main()
