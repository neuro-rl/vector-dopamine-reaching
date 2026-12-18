"""PyBullet-physics-backed reacher env for the fast rate policy:
"train the fast rate policy in PyBullet
physics, vector dopamine" -- tests whether putting gravity/inertia INTO
the training loop (instead of training kinematically then deploying into
physics, which scored 3.3%) closes that gap. NEST is not involved
anywhere in this file.

Reuses, unchanged:
- so101_arm.py's SO101PlanarArm for forward_kinematics()/jacobian() (the
  "or the URDF kinematics" option the spec explicitly allows instead of
  PyBullet's own calculateJacobian) -- same analytic/URDF-chain kinematics
  the real reach task's policy and credit.py's joint_error_direction
  already trust, dimension-agnostic (3xN Jacobian, 3D hand/target) so
  credit.py needs zero changes. so101_arm.py/urdf_kin.py are the two
  real-kinematics files this repo kept (not the full NEST production
  network they also happen to back there) -- see this repo's README.
- the real reach task's own URDF-cache path and active/locked joint
  name constants -- same URDF, same joint-name mapping, same position-
  control convention (locked joints held at 0 under position control, not
  left passive).
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

from so101_arm import SO101PlanarArm

# Offscreen camera for optional video capture, framed for this env's own
# target-pool workspace (x 0.10-0.47, y -0.30-0.30, z -0.13-0.38, see
# sample_holdable_targets' bbox) -- a wider/lower view than the real
# deploy bridge's camera since this arm swings further down under gravity.
_CAM_W, _CAM_H = 480, 360
_CAM_VIEW = p.computeViewMatrix(
    cameraEyePosition=[0.55, -0.55, 0.35], cameraTargetPosition=[0.25, 0.0, 0.05],
    cameraUpVector=[0, 0, 1])
_CAM_PROJ = p.computeProjectionMatrixFOV(fov=50, aspect=_CAM_W / _CAM_H, nearVal=0.05, farVal=3.0)

# URDF cache + joint-name constants -- simple, stable path/name constants,
# not independently re-derived logic.
_REPO_ASSETS = Path(__file__).resolve().parent.parent / "assets"
_PYBULLET_URDF_DIR = Path(__file__).resolve().parent / "_pybullet_urdf_cache"
_PYBULLET_URDF_PATH = _PYBULLET_URDF_DIR / "so101_new_calib.urdf"
_LOCKED_JOINT_NAMES = ("wrist_flex", "wrist_roll", "gripper")
_ACTIVE_JOINT_NAMES = ("shoulder_lift", "elbow_flex", "shoulder_pan")


def _ensure_urdf_cache():
    _PYBULLET_URDF_DIR.mkdir(exist_ok=True)
    real_urdf = _REPO_ASSETS / "so101_new_calib.urdf"
    if (not _PYBULLET_URDF_PATH.exists()
            or _PYBULLET_URDF_PATH.stat().st_mtime < real_urdf.stat().st_mtime):
        shutil.copy(real_urdf, _PYBULLET_URDF_PATH)
    mesh_link = _PYBULLET_URDF_DIR / "assets"
    if not mesh_link.is_symlink():
        mesh_link.symlink_to(_REPO_ASSETS / "stl")

# Real STS3215 stall torque, best-supported variant (C001 @ 7.4V, matches
# DFRobot's own ST3215 datasheet figure). The URDF's own effort="10" is a
# known upstream placeholder (TheRobotStudio SO-ARM100 issue #146), not a
# calibrated spec -- see assets/NOTICE.md.
REAL_TORQUE_NM = 19.5 * 0.0980665  # kgf*cm -> N*m, ~1.912 N*m

PHYSICS_DT = 1.0 / 240.0
PHYSICS_SUBSTEPS = 12  # 12 * (1/240)s = 0.05s, matches the real reach task's own cadence


class ArmKinematics:
    """Adapter exposing the PlanarArm-style interface credit.py/train.py
    expect (forward_kinematics(q), jacobian(q)) over so101_arm.py's real
    SO101PlanarArm, so credit.py (REINFORCECredit/VectorCredit/
    joint_error_direction) is reused byte-identical, unmodified."""

    def __init__(self):
        self._arm = SO101PlanarArm(include_shoulder_pan=True)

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

    def inverse_kinematics(self, xyz):
        return self._arm.inverse_kinematics(xyz)


def _connect_kinematic_client():
    """A dedicated DIRECT client used ONLY to evaluate static holding
    torque for candidate targets (calculateInverseDynamics at zero
    velocity/acceleration) -- never stepped, so target-pool construction
    can't disturb (or be disturbed by) a training env's live physics.

    Also builds _dof_order: calculateInverseDynamics' pos/vel/acc arrays
    are indexed over MOVABLE (non-fixed) joints only, in joint-index
    order -- CONFIRMED empirically (passing arrays sized to
    getNumJoints(), 7, including the fixed gripper_frame_joint, raises
    "please check arguments"; sized to 6, excluding it, works, and the
    returned per-index torques are physically sensible: e.g. at q=0,
    shoulder_lift reads about -0.54 N*m, elbow_flex about -0.45 N*m,
    both the right sign/magnitude for "hold this link up against
    gravity," shoulder_pan about 0 (no gravity torque about a vertical
    axis) -- not asserted, actually checked)."""
    _ensure_urdf_cache()
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    body = p.loadURDF(str(_PYBULLET_URDF_PATH), useFixedBase=True, physicsClientId=cid)
    joint_idx = {}
    dof_order = []
    for i in range(p.getNumJoints(body, physicsClientId=cid)):
        info = p.getJointInfo(body, i, physicsClientId=cid)
        name = info[1].decode()
        joint_idx[name] = i
        if info[2] != p.JOINT_FIXED:
            dof_order.append(name)
    return cid, body, joint_idx, dof_order


def _static_holding_torque(cid, body, dof_order, q_active):
    """Gravity-compensation torque (N*m) at each active joint to hold
    q_active still (zero velocity, zero acceleration) -- PyBullet's
    calculateInverseDynamics at v=a=0 returns EXACTLY the static holding
    torque (pure gravity term, no Coriolis/inertial contribution), not an
    approximation of it."""
    n = len(dof_order)
    pos = [0.0] * n
    for name, qi in zip(_ACTIVE_JOINT_NAMES, q_active):
        pos[dof_order.index(name)] = float(qi)
    vel = [0.0] * n
    acc = [0.0] * n
    torques = p.calculateInverseDynamics(body, pos, vel, acc, physicsClientId=cid)
    return np.array([torques[dof_order.index(name)] for name in _ACTIVE_JOINT_NAMES])


def sample_holdable_targets(n_targets, torque_limit, rng, max_proposals=200_000):
    """Fixed pool of n_targets end-effector positions that are (a)
    kinematically reachable (SO101PlanarArm.inverse_kinematics returns at
    least one solution) and (b) have at least one IK solution whose static
    gravity-holding torque is within torque_limit at every active joint --
    i.e. a configuration genuinely exists where the servos (real or
    placeholder, whichever torque_limit is passed) could hold the arm
    still AT that target, not just swing through it. Targets are sampled
    from SO101PlanarArm's own target_lo/target_hi box (the same box the
    real reach task draws from), rejection-filtered for holdability --
    not a separately-invented region.

    Returns (targets (n_targets,3) array, accept_rate, (lo,hi) bounding
    box of the accepted targets) -- accept_rate and the bounding box are
    exactly "which region was used," reported, not assumed."""
    arm = ArmKinematics()
    cid, body, joint_idx, dof_order = _connect_kinematic_client()
    targets = []
    n_proposed = 0
    try:
        while len(targets) < n_targets and n_proposed < max_proposals:
            n_proposed += 1
            xyz = arm.sample_target_box(rng)
            sols = arm.inverse_kinematics(xyz)
            for q_sol in sols:
                tau = _static_holding_torque(cid, body, dof_order, q_sol)
                if np.all(np.abs(tau) <= torque_limit):
                    targets.append(xyz)
                    break
    finally:
        p.disconnect(physicsClientId=cid)
    if len(targets) < n_targets:
        raise RuntimeError(
            f"sample_holdable_targets: only found {len(targets)}/{n_targets} holdable "
            f"targets in {n_proposed} proposals at torque_limit={torque_limit:.3f} N*m")
    targets = np.array(targets)
    accept_rate = len(targets) / n_proposed
    bbox = (targets.min(axis=0), targets.max(axis=0))
    return targets, accept_rate, bbox


class PyBulletPhysicsReacherEnv:
    """Physics-aware reacher env for the fast policy -- same conceptual
    interface as reacher_toy/env.py's PlanarReacherEnv (reset()->(q,target),
    step(action)->((q,target),reward,done,success,info), .arm, .rng,
    .max_steps) so train.py's run_episode() runs over it unmodified. The
    ONLY thing physics changes vs. PlanarReacherEnv is how q evolves
    (PyBullet position-control under gravity/inertia/finite servo torque,
    not an idealized instantaneous q_new=clip(q+action*q_step))."""

    def __init__(self, rng, target_pool, torque, max_steps=60, q_step=0.08,
                 success_radius=0.015, video_dir=None, video_episodes=None,
                 gravity=-9.81):
        self.rng = rng
        self.arm = ArmKinematics()
        self.n_links = 3
        self.max_steps = max_steps
        self.q_step = q_step
        self.success_radius = success_radius
        self.target_pool = target_pool
        self.torque = torque
        self.gravity = gravity

        _ensure_urdf_cache()
        self._client = p.connect(p.DIRECT)
        p.setGravity(0, 0, gravity, physicsClientId=self._client)
        p.setTimeStep(PHYSICS_DT, physicsClientId=self._client)
        self._body = p.loadURDF(str(_PYBULLET_URDF_PATH), useFixedBase=True,
                                 physicsClientId=self._client)
        self._joint_idx = {}
        for i in range(p.getNumJoints(self._body, physicsClientId=self._client)):
            info = p.getJointInfo(self._body, i, physicsClientId=self._client)
            self._joint_idx[info[1].decode()] = i
        for idx in self._joint_idx.values():
            p.setJointMotorControl2(self._body, idx, p.VELOCITY_CONTROL, force=0,
                                     physicsClientId=self._client)

        # Optional video capture -- off by default (every prior call is
        # unaffected). Visual-only target marker (no mass/collision).
        self._video_dir = video_dir
        self._video_episodes = video_episodes
        self._episode_idx = -1
        self._frame_count = 0
        if self._video_dir is not None:
            Path(self._video_dir).mkdir(parents=True, exist_ok=True)
            _marker_shape = p.createVisualShape(
                p.GEOM_SPHERE, radius=success_radius, rgbaColor=[1, 0, 0, 0.85],
                physicsClientId=self._client)
            self._target_marker = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=_marker_shape,
                basePosition=[0, 0, 0], physicsClientId=self._client)

    def _maybe_capture_frame(self):
        if self._video_dir is None:
            return
        if self._video_episodes is not None and self._episode_idx >= self._video_episodes:
            return
        _, _, rgba, _, _ = p.getCameraImage(
            _CAM_W, _CAM_H, viewMatrix=_CAM_VIEW, projectionMatrix=_CAM_PROJ,
            renderer=p.ER_TINY_RENDERER, physicsClientId=self._client)
        frame_bgr = cv2.cvtColor(np.asarray(rgba, dtype=np.uint8).reshape(_CAM_H, _CAM_W, 4),
                                  cv2.COLOR_RGBA2BGR)
        self._frame_count += 1
        cv2.imwrite(str(Path(self._video_dir) / f"ep{self._episode_idx:03d}_f{self._frame_count:06d}.png"),
                    frame_bgr)

    def _set_motor_targets(self, q_active):
        for name, target in zip(_ACTIVE_JOINT_NAMES, q_active):
            p.setJointMotorControl2(
                self._body, self._joint_idx[name], p.POSITION_CONTROL,
                targetPosition=float(target), force=self.torque,
                physicsClientId=self._client)
        for name in _LOCKED_JOINT_NAMES:
            p.setJointMotorControl2(
                self._body, self._joint_idx[name], p.POSITION_CONTROL,
                targetPosition=0.0, force=self.torque,
                physicsClientId=self._client)

    def _read_active_q(self):
        return np.array([
            p.getJointState(self._body, self._joint_idx[name],
                             physicsClientId=self._client)[0]
            for name in _ACTIVE_JOINT_NAMES])

    def reset(self):
        self._episode_idx += 1
        q0 = self.rng.uniform(self.arm.lo, self.arm.hi)
        for name, qi in zip(_ACTIVE_JOINT_NAMES, q0):
            p.resetJointState(self._body, self._joint_idx[name], float(qi),
                               physicsClientId=self._client)
        for name in _LOCKED_JOINT_NAMES:
            p.resetJointState(self._body, self._joint_idx[name], 0.0,
                               physicsClientId=self._client)
        self._set_motor_targets(q0)
        self.q = q0
        self.target = self.target_pool[self.rng.integers(len(self.target_pool))]
        self.step_count = 0
        self.d_prev = float(np.linalg.norm(self.target - self.arm.forward_kinematics(self.q)))
        if self._video_dir is not None:
            p.resetBasePositionAndOrientation(
                self._target_marker, self.target.tolist(), [0, 0, 0, 1],
                physicsClientId=self._client)
        self._maybe_capture_frame()
        return self.q.copy(), self.target.copy()

    def step(self, action):
        q_before = self.q.copy()
        dq = np.asarray(action, dtype=float) * self.q_step
        q_target = np.clip(q_before + dq, self.arm.lo, self.arm.hi)
        self._set_motor_targets(q_target)
        for _ in range(PHYSICS_SUBSTEPS):
            p.stepSimulation(physicsClientId=self._client)
        self._maybe_capture_frame()
        q_now = self._read_active_q()
        self.q = q_now
        hand_now = self.arm.forward_kinematics(self.q)
        d_now = float(np.linalg.norm(self.target - hand_now))
        reward = self.d_prev - d_now
        self.d_prev = d_now
        self.step_count += 1
        success = d_now < self.success_radius
        terminated = success or self.step_count >= self.max_steps
        info = {"d_now": d_now}
        return (self.q.copy(), self.target.copy()), reward, terminated, success, info

    def close(self):
        p.disconnect(physicsClientId=self._client)
