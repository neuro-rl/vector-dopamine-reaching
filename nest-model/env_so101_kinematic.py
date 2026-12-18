"""Pure-kinematic reacher env on the REAL SO-101 geometry (no PyBullet, no
gravity, no physics) -- same fast-rate-policy training loop as env.py's
abstract PlanarReacherEnv, but the arm is so101_arm.py's real URDF-chain
SO101PlanarArm (3 active DOF: shoulder_pan, shoulder_lift, elbow_flex)
instead of an abstract equal-length n-link planar arm.

Point of this file: show the vector-vs-scalar credit effect ported onto
the actual robot's shape, kinematically. Gravity/inertia transfer stays
the paper's acknowledged open boundary (see experiment_pybullet_physics_
frozen.py) -- this is deliberately NOT that, it is the kinematic rung
with real geometry instead of an abstract arm.

so101_arm.py/urdf_kin.py (this directory) are the two real-kinematics
files kept from the full production network -- see this repo's README.
Imported directly, no path tricks needed: this file's own arm.py (the
abstract PlanarArm) has a different name, so there is no collision.
"""
import numpy as np

from so101_arm import SO101PlanarArm


class ArmKinematics:
    """Adapter exposing the PlanarArm-style interface credit.py/train.py
    expect (forward_kinematics(q), jacobian(q)) over so101_arm.py's real
    SO101PlanarArm -- byte-identical in spirit to env_pybullet.py's own
    ArmKinematics, duplicated here to avoid that file's pybullet import."""

    def __init__(self):
        self._arm = SO101PlanarArm(include_shoulder_pan=True)
        self.joint_limit = None  # unused, kept for interface parity; see lo/hi
        self.success_radius = 0.015  # so101_arm.py's own SUCCESS_RADIUS constant

    def forward_kinematics(self, q):
        return self._arm.fk(q)

    def jacobian(self, q):
        return self._arm.jacobian(q)

    @property
    def lo(self):
        return self._arm._lo

    @property
    def hi(self):
        return self._arm._hi

    def sample_target_box(self, rng):
        return rng.uniform(self._arm.target_lo, self._arm.target_hi)


class SO101KinematicReacherEnv:
    """Same reward/termination convention as env.py's PlanarReacherEnv,
    and -- one variable at a time -- the SAME single-fixed-target, small-
    start-jitter task structure, so the only thing that changes relative
    to the already-established abstract-arm result (experiment_vector_
    credit.py) is the arm's geometry, not the task's difficulty. target
    defaults to the center of the real target box (arm.target_lo/hi),
    reachable from the home pose q=0 (measured distance ~0.14 m). A
    resample_target_each_reset=True mode is kept for a harder,
    generalized-reaching follow-up, but is NOT the default and was not
    used for the result reported alongside experiment_vector_credit.py."""

    def __init__(self, rng, max_steps=100, q_step=0.08, success_radius=0.015,
                 start_jitter=0.3, target=None, resample_target_each_reset=False):
        self.arm = ArmKinematics()
        self.arm.success_radius = success_radius
        self.n_links = 3  # shoulder_pan, shoulder_lift, elbow_flex
        self.max_steps = max_steps
        self.q_step = q_step
        self.success_radius = success_radius
        self.start_jitter = start_jitter
        self.resample_target_each_reset = resample_target_each_reset
        self.rng = rng
        self._fixed_target = (np.array(target) if target is not None
                               else (self.arm._arm.target_lo + self.arm._arm.target_hi) / 2)

    def reset(self):
        self.q = np.clip(self.rng.uniform(-self.start_jitter, self.start_jitter, size=self.n_links),
                          self.arm.lo, self.arm.hi)
        self.target = (self.arm.sample_target_box(self.rng) if self.resample_target_each_reset
                       else self._fixed_target.copy())
        self.step_count = 0
        self.d_prev = float(np.linalg.norm(self.target - self.arm.forward_kinematics(self.q)))
        return self.q.copy(), self.target.copy()

    def step(self, action):
        q_before = self.q.copy()
        hand_before = self.arm.forward_kinematics(q_before)
        J = self.arm.jacobian(q_before)
        dq = action * self.q_step
        q_new = np.clip(q_before + dq, self.arm.lo, self.arm.hi)
        actual_dq = q_new - q_before
        self.q = q_new

        hand_now = self.arm.forward_kinematics(self.q)
        d_now = float(np.linalg.norm(self.target - hand_now))
        reward = self.d_prev - d_now

        direction = self.target - hand_before
        dist_before = np.linalg.norm(direction)
        unit_dir = direction / dist_before if dist_before > 1e-9 else np.zeros_like(direction)
        per_joint_reward = (unit_dir @ J) * actual_dq

        self.d_prev = d_now
        self.step_count += 1
        success = d_now < self.success_radius
        terminated = success or self.step_count >= self.max_steps
        info = {"per_joint_reward": per_joint_reward, "d_now": d_now}
        return (self.q.copy(), self.target.copy()), reward, terminated, success, info
