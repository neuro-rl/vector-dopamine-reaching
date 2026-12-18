# This repo's side of the figure pipeline

The paper lives in a separate, private repo. This folder is where that
paper's raw numbers are gathered and
versioned on THIS side, since `runs/` itself is gitignored (`*/runs/`)
and would otherwise leave no durable record of which run produced which
published number.

```
rate-model/runs/*/result.json      -\
spiking-model/runs/*/result.json    >  gather_from_runs.py  ->  data/*.csv
                                    /
spiking-model/scripts/data/*.csv   ->  copied here  (not cited in the paper; the
                                        script that produced it has since been deleted)
```

`data/*.csv` here is committed (small, plain text) even though the
`runs/` directories it was pulled from are not. The paper repo copies
these same CSVs verbatim into its own `paper/figures/data/` and only
plots from them -- it never reads this repo's `runs/` directly. See
that repo's `paper/figures/README.md` for the plotting half.

## Regenerating

```
micromamba run -n snn310 python paper/figures/gather_from_runs.py
```

reads `rate_scaling.csv`, `readout_noise.csv`, `spiking_fraction.csv`,
`physics_boundary.csv` out of the run directories named in its own
`RUN_DIRS` dict. After re-running an experiment, point the matching
`RUN_DIRS` entry at the new run's directory first.

`fi_curve.csv` and `biotime_vs_steps.csv` are not from `runs/` -- they
were computed by `spiking-model/scripts/s_exp2_compute_mechanism_data.py`
(a direct simulation of the LIF neuron, not an experiment result), not
cited in the current paper and since deleted (recoverable from git
history if ever needed again). The CSVs themselves are kept as leftover
output -- see `spiking-model/scripts/README.md`.

## Then, to update the paper itself

Copy `paper/figures/data/*.csv` from here into the paper repo's own
`paper/figures/data/`, then in that repo:

```
micromamba run -n snn310 python paper/figures/make_figures.py
```
