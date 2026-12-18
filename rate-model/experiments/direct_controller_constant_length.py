"""Direct controller (E1's untrained Jacobian controller, no learning,
no weights) evaluated under the constant-total-length environment
(Section~sec:constant-length of the manuscript, L_total=2.0, same as
E5/E14), to extend Table tab:constant-length's Direct ctrl. column,
which previously only had the variable-length (link_length=1 fixed)
numbers. Cheap: reuses r_exp3_direct_controller's own
direct_controller_factory and the shared phase2_harness.measure(),
no training at all, same 10 seeds (0-9) and n_episodes=150 default as
every other exact-condition cell in this battery.

A later check (2026-12-07) pointed out Table tab:constant-length's
Direct ctrl. column was compared against the primary/squared rule's
CONSTANT-length numbers while itself being a VARIABLE-length result --
an apples-to-oranges comparison. This script produces the missing
constant-length controller numbers directly, not by estimation.
"""
import json
import time
from pathlib import Path

import numpy as np

from experiments.r_exp3_direct_controller import direct_controller_factory
from phase2_harness import measure

N_LINKS = (2, 3, 4, 5, 6)
SEEDS = list(range(10))
ACTION_LIMIT = 1.0
L_TOTAL = 2.0
N_EPISODES = 150


def run():
    t0 = time.time()
    rows = []
    for n_links in N_LINKS:
        link_length = L_TOTAL / n_links
        for seed in SEEDS:
            m = measure(n_links, seed, direct_controller_factory(ACTION_LIMIT),
                        n_episodes=N_EPISODES, link_length=link_length)
            rows.append(dict(n_links=n_links, seed=seed, link_length=link_length, **m))
    print(f"done in {time.time()-t0:.1f}s")
    print()
    for n_links in N_LINKS:
        sel = [r for r in rows if r["n_links"] == n_links]
        succ = np.mean([r["succ"] for r in sel])
        sd = np.std([r["succ"] for r in sel], ddof=0)
        print(f"n_links={n_links}  succ_mean={succ:.1f}%  succ_sd={sd:.1f}")
    return rows


if __name__ == "__main__":
    rows = run()
    out_dir = Path(__file__).resolve().parent.parent / "runs" / (
        time.strftime("%Y%m%d-%H%M%S") + "_direct_controller_constant_length")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(dict(
        kind="direct_controller_constant_length",
        config=dict(n_links=N_LINKS, seeds=SEEDS, action_limit=ACTION_LIMIT,
                    l_total=L_TOTAL, n_episodes=N_EPISODES),
        results=rows), indent=2))
    print(f"wrote {out_dir / 'result.json'}")
