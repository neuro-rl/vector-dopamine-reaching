"""Paper Results #3: spiking fraction-learned sweep, scalar vs vector
dopamine, opponent spiking toy. eta calibrated SEPARATELY per condition
(their natural signal magnitudes differ by ~15-20x -- see
experiments/s_exp1_fragility_sweep.py's docstring). Same numbers as the
original standalone script, config now separate from the sweep code.
"""
KIND = "fragility_sweep"

CONFIG = dict(
    n_links=(2, 3, 4, 5, 6),
    seeds=list(range(10)),
    n_episodes=600,
    m=5,  # neurons per joint
    eta={"scalar": 7.5e-5, "vector": 1.5e-6},
    last_n=100,
    learned_threshold=10.0,
    max_workers=20,
    debug_spike_interval=100,  # 0 to disable; see experiments/s_exp1_fragility_sweep.py's debug_seed note
    debug_dir="runs/_latest_debug",  # run.py overwrites this to the real run dir
)
