"""Regenerates paper/figures/data/lambda_gate_dist.csv and
lambda_gate_spread.csv (Figure fig:lambda-gate, Table tab:lambda-spread)
from E11's raw per-seed run (runs/*_r_exp21_lambda_gate/result.json,
part2_dose_response, gate_type=lambda, sigma=0.4) for the SDs and means,
and from the archived stats_r_exp21_lambda_gate/result.json for the SD
ratio's bootstrap CI.

Why two sources: stats_r_exp21_lambda_gate.py's part2_spread_effect
computes every SD with ddof=1 (sample SD). The paper's Statistical
Methodology section now states every reported SD is the population value
(ddof=0), so every SD here is recomputed with ddof=0 from the raw per-seed
data, matching Table tab:lambda-spread. The SD ratio and its CI are
unaffected by ddof (a same-n ratio of two ddof=1 SDs equals the ratio of
the same two ddof=0 SDs exactly, confirmed below). A fresh bootstrap draws
a different Monte Carlo sample than the one already in
stats_r_exp21_lambda_gate/result.json's spread_effect field, so its CI
would not match Table tab:lambda-spread's CI column (also sourced from
that file) to the last digit. Reusing that CI value directly, rather than
redrawing it, keeps one number for one quantity in both the table and the
figure.

No new experiment: reads the existing archived run and the existing
archived stats output, no retraining and no fresh bootstrap.

    micromamba run -n snn310 python gather_lambda_gate_figure_data.py
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT.parent.parent / "vector-dopamine-reaching-paper/paper/figures/data"
SEEDS = list(range(30))


def load_rows():
    run_dir = sorted(glob.glob(str(ROOT / "runs/*_r_exp21_lambda_gate")))[-1]
    data = json.loads((Path(run_dir) / "result.json").read_text())
    rows = [r for r in data["results"]["rows"]
            if r["part"] == "part2_dose_response" and r["gate_type"] == "lambda" and r["sigma"] == 0.4]
    print("source run:", run_dir)
    return rows


def load_spread_effect_ci():
    """The table's own CI column, read verbatim from the archived stats
    output, keyed by n_links."""
    d = json.loads((ROOT / "stats_r_exp21_lambda_gate/result.json").read_text())
    return {row["n_links"]: (row["sd_ratio_ci_lo"], row["sd_ratio_ci_hi"]) for row in d["spread_effect"]}


def vec(rows, n_links, lam, field="dist_mean"):
    sel = [r for r in rows if r["n_links"] == n_links and r["lam"] == lam]
    sel = sorted(sel, key=lambda r: r["seed"])
    assert [r["seed"] for r in sel] == SEEDS
    return np.array([r[field] for r in sel])


def main():
    rows = load_rows()
    n_links_list = sorted(set(r["n_links"] for r in rows))
    lambdas = sorted(set(r["lam"] for r in rows))
    ci_by_n_links = load_spread_effect_ci()

    dist_out = []
    for n_links in n_links_list:
        for lam in lambdas:
            v = vec(rows, n_links, lam)
            dist_out.append([n_links, lam, float(v.mean()), float(v.std(ddof=0))])

    spread_out = []
    for n_links in n_links_list:
        lo = vec(rows, n_links, 0.0)
        hi = vec(rows, n_links, 1.0)
        sd_lo0, sd_hi0 = lo.std(ddof=0), hi.std(ddof=0)
        sd_lo1, sd_hi1 = lo.std(ddof=1), hi.std(ddof=1)
        ratio0 = sd_hi0 / sd_lo0
        ratio1 = sd_hi1 / sd_lo1
        print(f"n_links={n_links} ratio ddof=0: {ratio0:.4f}  ddof=1: {ratio1:.4f}  "
              f"(ddof-invariance check, should match)")

        ci_lo, ci_hi = ci_by_n_links[n_links]
        spread_out.append([n_links, float(sd_lo0), float(sd_hi0), float(ratio0),
                            float(ci_lo), float(ci_hi)])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "lambda_gate_dist.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_links", "lam", "dist_mean", "dist_sd"])
        for row in dist_out:
            w.writerow(row)
    with open(OUT_DIR / "lambda_gate_spread.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_links", "sd_lambda0", "sd_lambda1", "sd_ratio", "ci_lo", "ci_hi"])
        for row in spread_out:
            w.writerow(row)
    print("wrote", OUT_DIR / "lambda_gate_dist.csv")
    print("wrote", OUT_DIR / "lambda_gate_spread.csv")


if __name__ == "__main__":
    main()
