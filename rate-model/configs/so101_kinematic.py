"""The real-SO-101-geometry kinematic demo (not one of the paper's three
locked results -- see this repo's README). Single fixed target (center
of the real target box), small start-pose jitter, matching
rate_scaling.py's task structure exactly so geometry is the only thing
that changed.

eta grid widened and calib seeds raised from 3 to 6 after a direct check:
the original [0.01,0.03,0.1,0.3,1.0] grid picked eta=1.0
for "intended" as a GRID-EDGE artifact (56% tail succ at 3 calib seeds)
-- a wider check found eta=2.0 genuinely peaks higher (88% at 6 calib
seeds, a real curve: 1.5->69%, 2.0->88%, 2.5->70%, 3.0->67%, not noise).
3 calib seeds was not enough to tell a real peak from a lucky seed draw
at this eta scale; 6 was.
"""
KIND = "so101_kinematic"

CONFIG = dict(
    etas_grid={
        "intended": [0.01, 0.03, 0.1, 0.3, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0],
        "vector": [0.01, 0.03, 0.1, 0.3, 1.0],
    },
    calib_seeds=[500, 501, 502, 503, 504, 505],
    seeds=list(range(10)),
    n_episodes=600,
    n_frozen_episodes=200,
    max_steps=100,
    q_step=0.08,
    success_radius=0.015,
    video_episodes=6,  # set to None/0 to skip rendering
    video_dir="runs/_latest_video",  # run.py overwrites this to the real run dir
)
