"""Independent re-check of the statistics in the vector-dopamine paper.

Written from the paper's Methods text, not from the repo's stats scripts.
Run from anywhere:  python verify_paper_stats.py /path/to/repo-root
(repo-root is the folder that contains rate-model/, spiking-model/, nest-model/)
Needs numpy, scipy, pandas.
"""
import sys, json, glob, itertools
import numpy as np, pandas as pd
from scipy.stats import rankdata, friedmanchisquare, spearmanr

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RUNS = f"{ROOT}/rate-model/runs/"

# ---------------- statistics ----------------
def wilcoxon_pratt_exact(x, y):
    """Two-sided exact Wilcoxon signed-rank, Pratt zeros: rank |d| with zeros
    included (average ranks for ties), drop the zeros, then the exact null over
    all 2^n0 sign flips (computed by dynamic programming on doubled ranks)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    r = rankdata(np.abs(d)); nz = d != 0
    rr, s = r[nz], np.sign(d[nz])
    if len(rr) == 0:
        return 1.0
    t_obs, E = rr[s > 0].sum(), rr.sum() / 2
    r2 = np.rint(rr * 2).astype(int)
    dist = np.zeros(r2.sum() + 1); dist[0] = 1.0
    for v in r2:
        new = dist.copy(); new[v:] += dist[:-v]; dist = new
    dist /= dist.sum()
    T = np.arange(len(dist)) / 2.0
    return float(dist[np.abs(T - E) >= abs(t_obs - E) - 1e-9].sum())

def rank_biserial(x, y, pratt=True):
    """Matched-pairs rank-biserial (Kerby). pratt=True ranks with zeros
    included and then drops them (consistent with the test above);
    pratt=False drops zeros first and re-ranks."""
    d = np.asarray(x, float) - np.asarray(y, float)
    if pratt:
        r = rankdata(np.abs(d)); nz = d != 0; r, d = r[nz], d[nz]
    else:
        d = d[d != 0]; r = rankdata(np.abs(d))
    return 0.0 if len(d) == 0 else float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())

def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); adj = np.empty(m); run = 0.0
    for i, k in enumerate(np.argsort(ps)):
        run = max(run, (m - i) * ps[k]); adj[k] = min(1.0, run)
    return adj

def boot_ci(x, y, B=20000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return np.percentile(d[idx].mean(1), [2.5, 97.5])

# ---------------- loading ----------------
def load(name, key=None):
    f = glob.glob(RUNS + "*" + name + "*/result.json"); assert len(f) == 1, (name, f)
    j = json.load(open(f[0])); r = j if isinstance(j, list) else j["results"]
    return pd.DataFrame(r[key] if key else r)

def pick(df, col="succ", **k):
    m = np.logical_and.reduce([(df[a] == b).values for a, b in k.items()])
    return df[m].sort_values("seed")[col].values

def show(title, rows):
    print(f"\n=== {title}")
    for r in rows: print("  " + r)

# ---------------- checks ----------------
e2 = load("r_exp2_constant_length_frozen")          # scalar + squared, both lengths
e24 = load("r_exp24")                                 # primary, both lengths
e3 = load("r_exp3"); e3 = e3[e3.gate == "ungated"]    # direct controller, variable
dcc = load("direct_controller_constant_length")       # direct controller, constant
J = range(2, 7)

# Table tab:constant-length (means)
rows = []
for n in J:
    v = [pick(e2, sweep="variable_length", variant="intended", n_links=n).mean(),
         pick(e24, sweep="variable_length", n_links=n).mean(),
         pick(e2, sweep="variable_length", variant="vector", n_links=n).mean(),
         pick(e2, sweep="constant_length", variant="intended", n_links=n).mean(),
         pick(e24, sweep="constant_length", n_links=n).mean(),
         pick(e2, sweep="constant_length", variant="vector", n_links=n).mean(),
         pick(e3, method="direct_controller", n_links=n).mean(),
         pick(dcc, n_links=n).mean()]
    rows.append(f"{n}: " + "  ".join(f"{x:5.1f}" for x in v))
show("tab:constant-length  var scalar/primary/squared | const scalar/primary/squared | direct var/const", rows)

def family(title, pairs):
    ps = [wilcoxon_pratt_exact(a, b) for _, a, b in pairs]
    show(title, [f"n={n}: {a.mean():5.1f} vs {b.mean():5.1f}  p={p:.4f}  Holm={h:.4f}  rb={rank_biserial(a, b):+.2f}"
                 for (n, a, b), p, h in zip(pairs, ps, holm(ps))])

family("Constant length: PRIMARY vs scalar (paper: +0.89, +1.00 at 5, 6; Holm 0.039, 0.0098)",
       [(n, pick(e24, sweep="constant_length", n_links=n), pick(e2, sweep="constant_length", variant="intended", n_links=n)) for n in J])
family("Constant length: SQUARED vs scalar (paper says Holm-significant at 4 and 5, +0.89)",
       [(n, pick(e2, sweep="constant_length", variant="vector", n_links=n), pick(e2, sweep="constant_length", variant="intended", n_links=n)) for n in J])
family("Length family, SQUARED: constant vs variable length",
       [(n, pick(e2, sweep="constant_length", variant="vector", n_links=n), pick(e2, sweep="variable_length", variant="vector", n_links=n)) for n in J])
family("Primary vs direct controller, variable length (paper: 6 joints +0.62, p=0.090)",
       [(n, pick(e24, sweep="variable_length", n_links=n), pick(e3, method="direct_controller", n_links=n)) for n in J])
family("Primary vs direct controller, constant length (paper: 6 joints +1.00, p=0.0020)",
       [(n, pick(e24, sweep="constant_length", n_links=n), pick(dcc, n_links=n)) for n in J])

# Table tab:shuffle
for rule, name, c, s in [("Squared", "20261209-173056_r_exp6", "geometric_correct", "geometric_shuffled"),
                         ("Primary", "r_exp23", "geometric_correct_deterministic", "geometric_shuffled_deterministic")]:
    d = load(name)
    pairs = [(n, pick(d, method=c, n_links=n), pick(d, method=s, n_links=n)) for n in J]
    ps = [wilcoxon_pratt_exact(a, b) for _, a, b in pairs]
    show(f"tab:shuffle {rule}", [f"n={n}: correct {a.mean():.1f} shuffled {b.mean():.1f} p={p:.4f} Holm={h:.4f} rb={rank_biserial(a,b):+.2f} CI={np.round(boot_ci(a,b),1)}"
                                 for (n, a, b), p, h in zip(pairs, ps, holm(ps))])

# Table tab:deterministic
d7 = load("r_exp7", "rows"); d8 = load("r_exp8", "rows")
show("tab:deterministic  squared / action-noise-only / primary, and signed-noise range",
     [f"{n}: {pick(d7, variant='squared', n_links=n).mean():.1f}  {pick(d8, n_links=n).mean():.1f}  {pick(d7, variant='deterministic', n_links=n).mean():.1f}   signed {pick(d7, variant='signed', n_links=n).mean():.1f}" for n in J])
family("Action-noise-only vs primary (paper: no significant difference)",
       [(n, pick(d8, n_links=n), pick(e24, sweep="variable_length", n_links=n)) for n in J])

# Model mismatch, squared-rule grid
a = load("r_exp5_jacobian", "part_a"); M = "succ_r0.05"
cell = lambda meth, n, lab, cond: pick(a, M, method=meth, n_links=n, label=lab, condition=cond)
rows = []
for cond in ("state_only", "combined"):
    for lab in ["angle=+0.01", "angle=+0.02", "angle=+0.05", "angle=+0.1", "angle=+0.3"]:
        L, D, S = cell("geometric_learned", 5, lab, cond), cell("direct_controller", 5, lab, cond), cell("scalar", 5, lab, cond)
        rows.append(f"{cond:10s} {lab}: learned {L.mean():.1f}+-{L.std():.1f}  direct {D.mean():.1f}+-{D.std():.1f}  "
                    f"rb vs direct {rank_biserial(L,D):+.2f} (zeros-dropped {rank_biserial(L,D,False):+.2f})  "
                    f"rb vs scalar {rank_biserial(L,S):+.2f} (zeros-dropped {rank_biserial(L,S,False):+.2f})  CI vs scalar {np.round(boot_ci(L,S),1)}")
show("State-error paragraph, 5 joints (SD = population)", rows)

# Primary-rule rerun
r22 = load("r_exp22", "rows")
sq = pick(r22, M, n_links=5, condition="exact", rule="squared"); pr = pick(r22, M, n_links=5, condition="exact", rule="deterministic")
show("Primary-rule rerun", [f"5 joints exact: squared {sq.mean():.1f} primary {pr.mean():.1f} rb {rank_biserial(sq,pr):+.2f}",
                            f"weight norm by rule: {r22.groupby('rule').weight_norm.mean().round(0).to_dict()}",
                            f"action saturation by rule: {r22.groupby('rule').action_saturation_frac.mean().round(3).to_dict()}"])

# Lambda gate
r21 = load("r_exp21", "rows"); p2 = r21[r21.part == "part2_dose_response"]
fr, sp, rows = [], [], []
for n in (3, 4, 5, 6):
    w = p2[p2.n_links == n].pivot(index="seed", columns="lam", values="dist_mean")
    ch, p = friedmanchisquare(*[w[c].values for c in w.columns]); fr.append(p)
    rho = np.array([spearmanr(w.columns.values, w.loc[s].values)[0] for s in w.index])
    sp.append(wilcoxon_pratt_exact(rho, np.zeros_like(rho)))
    rows.append((n, ch, rho.mean(), w[0.0].std(ddof=0), w[1.0].std(ddof=0)))
show("Lambda gate (Friedman chi2 / Holm, Spearman mean rho / exact Holm, SD0 SD1 ratio)",
     [f"n={n}: chi2={ch:.1f} Holm={hf:.2g} | rho={rm:+.2f} Holm={hs:.2g} | {s0:.4f} {s1:.4f} {s1/s0:.2f}"
      for (n, ch, rm, s0, s1), hf, hs in zip(rows, holm(fr), holm(sp))])
print(f"  diverged runs: {int(r21.diverged.sum())} of {len(r21)}")

# Uniform-scale check (Limits section)
b = load("r_exp5_jacobian", "part_b"); b["d"] = (b.succ_exact - b.succ_jac_uniform).abs()
show("Uniform-scale check: max weight difference and max per-seed success difference",
     [f"n={n}: max|dw|={g.max_abs_w_diff.max():.1f}  max|dsucc|={g.d.max():.1f} points" for n, g in b.groupby("n_links")])

# Spiking table
f = sorted(glob.glob(f"{ROOT}/spiking-model/runs/20261203*fragility_sweep/result.json"))[0]
j = json.load(open(f))["results"]
show("tab:spiking-frozen (mean +- SEM; SEM shown with n-1 and with n)",
     [f"{n}: " + "  ".join(f"{k} {np.mean(v):.2f} +- {np.std(v, ddof=1)/np.sqrt(len(v)):.2f} / {np.std(v)/np.sqrt(len(v)):.2f}"
                           for k, v in [(k, j[f'n_links={n}'][k + '_succ_per_seed']) for k in ('scalar', 'vector')]) for n in J])
