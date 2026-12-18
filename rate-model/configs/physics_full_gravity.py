"""Reproduces the original gravity-loaded physics diagnostic through the
new generalized experiments/physics_training.py, as a sanity check that the
generalization didn't change the result, and as the direct comparison
point for configs/physics_zero_gravity.py -- identical in every field
except gravity.

Known result from the original run (10 seeds, 1500 train episodes, 200
frozen episodes): scalar FROZEN mean_succ=2.5% mean_d=117.7mm; vector
FROZEN mean_succ=2.3% mean_d=94.1mm; kinematic-trained-deployed baseline
3.3% success / ~130-460mm. Neither condition beat the baseline -- the
honest finding reported in the paper's physics-boundary sentence.
"""
KIND = "physics_training"

CONFIG = dict(
    gravity=-9.81,
    torque=1.91229675,  # REAL_TORQUE_NM, see env_pybullet.py
    n_targets=300,
    pool_seed=12345,
    etas_grid={
        "intended": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "vector": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
    },
    calib_seeds=[1, 2, 3],
    calib_episodes=300,
    seeds=list(range(100, 110)),
    n_episodes=1500,
    n_frozen_episodes=200,
    max_steps=60,
    q_step=0.08,
    success_radius=0.015,
    sigma=0.4,
    video_episodes=6,
    video_dir="runs/_latest_video",
)
