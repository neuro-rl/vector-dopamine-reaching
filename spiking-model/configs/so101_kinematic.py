"""Spiking network on the real SO-101 geometry, kinematic only -- the
spiking-model counterpart to rate-model's configs/so101_kinematic.py.
Not one of the paper's three locked results (see this repo's README) --
built so the spike-overlay video shows the real robot shape instead of
the abstract planar arm, per direct request .

eta grid is a fresh guess (spiking magnitudes differ enormously from the
rate policy's, same reason s_exp1_fragility_sweep.py calibrates scalar/vector
separately) -- NOT reused from configs/s_exp1_fragility_sweep.py's abstract-arm
values, since geometry changed too (one variable at a time doesn't apply
across repos' calibrations, only within one). Widen if calibration picks
a grid edge, same lesson as rate-model's own so101_kinematic.py.
"""
KIND = "so101_kinematic_spiking"

CONFIG = dict(
    m=5,
    etas_grid={
        "scalar": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
        "vector": [1e-7, 3e-7, 1e-6, 3e-6, 1e-5],
    },
    calib_seeds=[500, 501, 502],
    seeds=list(range(10)),
    n_episodes=600,
    n_eval_episodes=200,
    max_steps=100,
    q_step=0.08,
    success_radius=0.015,
    video_episodes=6,
    video_dir="runs/_latest_video",
)
