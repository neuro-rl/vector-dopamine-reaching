"""Step 2 statistics: does the reason-to-learn finding survive against
the calibrated proportional controller (R-exp4), and how does that
controller compare to the original bang-bang one (R-exp5's
direct_controller)? Same exact-permutation paired test, rank-biserial
effect size, bootstrap CI, Holm-Bonferroni within each family, reusing
stats_r_exp5_r_exp6_r_exp2's machinery directly rather than re-implementing it.

    micromamba run -n snn310 python stats_r_exp4_check.py
"""
import json
from pathlib import Path

import numpy as np

from stats_r_exp5_r_exp6_r_exp2 import (
    E8_PATH, paired_exact_test, holm_bonferroni, fmt_row, e8_cells, e8_vec, load_e8,
)

E9_PATH = Path(__file__).resolve().parent / "runs/20261205-234015_r_exp4_proportional_controller_check/result.json"
OUT_DIR = Path(__file__).resolve().parent / "stats_r_exp4_check"
SEEDS = list(range(10))


def load_e9():
    return json.loads(E9_PATH.read_text())["results"]["rows"]


def e9_vec(rows, n_links, kind, label, condition, field="succ_r0.05"):
    by_seed = {r["seed"]: r[field] for r in rows
               if r["n_links"] == n_links and r["kind"] == kind and r["label"] == label
               and r["condition"] == condition}
    assert sorted(by_seed) == SEEDS, (n_links, kind, label, condition, sorted(by_seed))
    return np.array([by_seed[s] for s in SEEDS])


def main():
    e8_rows = load_e8()
    e9_rows = load_e9()
    cells = e8_cells(e8_rows)  # same (n_links, kind, label, condition) grid, both scripts share build_rows

    f6, f7 = [], []
    for (n_links, kind, label, cond) in cells:
        geom = e8_vec(e8_rows, n_links, kind, label, cond, "geometric_learned")
        bangbang = e8_vec(e8_rows, n_links, kind, label, cond, "direct_controller")
        prop = e9_vec(e9_rows, n_links, kind, label, cond)
        tag = dict(n_links=n_links, kind=kind, label=label, condition=cond)
        r6 = paired_exact_test(geom, prop); r6.update(tag); r6["comparison"] = "geometric_vs_proportional"
        r7 = paired_exact_test(prop, bangbang); r7.update(tag); r7["comparison"] = "proportional_vs_bangbang"
        f6.append(r6); f7.append(r7)
    holm_bonferroni(f6); holm_bonferroni(f7)

    print(f"=== F6: geometric_learned vs calibrated proportional controller (n={len(f6)} cells, succ_r0.05) ===")
    for r in sorted(f6, key=lambda r: (r["n_links"], r["kind"], r["label"], r["condition"])):
        print(fmt_row(r, ["n_links", "kind", "label", "condition"]))
    print(f"significant after Holm (of {len(f6)}): {sum(r['sig_holm'] for r in f6)}")

    print(f"\n=== F7: calibrated proportional controller vs original bang-bang direct controller (n={len(f7)} cells, succ_r0.05) ===")
    for r in sorted(f7, key=lambda r: (r["n_links"], r["kind"], r["label"], r["condition"])):
        print(fmt_row(r, ["n_links", "kind", "label", "condition"]))
    print(f"significant after Holm (of {len(f7)}): {sum(r['sig_holm'] for r in f7)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "result.json").write_text(json.dumps(dict(f6=f6, f7=f7), indent=2))
    print(f"\nwrote {OUT_DIR}/result.json")


if __name__ == "__main__":
    main()
