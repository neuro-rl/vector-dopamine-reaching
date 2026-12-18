"""Isolates torque the same way configs/physics_zero_gravity.py isolated
gravity: gravity back to real (-9.81), torque limit removed
instead (set far above anything the arm could need, effectively
unconstrained) -- the option originally declined when gravity was first
isolated ("keep the real 1.91 N*m limit"). Everything else identical to
configs/physics_full_gravity.py, including which targets are reachable
(pool_torque stays pinned to the real 1.91 N*m, so this run reaches from
the exact same target set as every other physics_training config, not a
larger one unlocked by the unconstrained rollout torque).

Together with physics_zero_gravity.py and physics_full_gravity.py, this
gives three of the four corners of the (gravity, torque) grid -- real/
real, zero/real, real/unconstrained -- enough to say which variable, if
either alone, explains the physics-trained collapse.
"""
KIND = "physics_training"

CONFIG = dict(
    gravity=-9.81,
    torque=1000.0,  # effectively unconstrained, vs the real 1.91229675 N*m
    pool_torque=1.91229675,  # REAL_TORQUE_NM -- same target set as every other physics_training config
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
