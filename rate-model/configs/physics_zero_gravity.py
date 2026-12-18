"""Zero-gravity physics variant: same real PyBullet physics
engine, same real target pool, same real 1.91 N*m torque limit as the
original full-gravity diagnostic (configs/physics_full_gravity.py) --
gravity is the ONLY thing that changes, set to 0 instead of -9.81. Tests whether
gravity specifically (not torque, not the task) was what collapsed the
earlier physics-trained result to ~baseline.

Not one of the paper's three locked kinematic results -- this is
Discussion-only context (see this repo's README and paper.tex's own
honest-boundary framing), same as the full-gravity diagnostic it's
paired with.
"""
KIND = "physics_training"

CONFIG = dict(
    gravity=0.0,
    torque=1.91229675,  # REAL_TORQUE_NM, see env_pybullet.py -- kept real, per instruction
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
    video_dir="runs/_latest_video",  # run.py overwrites this to the real run dir
)
