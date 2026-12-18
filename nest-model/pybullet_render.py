"""Reusable PyBullet-as-renderer-only video capture for any kinematic
rollout on the real SO-101 geometry. No physics: every frame's joint
angles are SET directly via resetJointState, stepSimulation is never
called, so gravity/mass/torque never engage -- this renders a (q,
target) trajectory that some other, physics-free model already
computed (e.g. env_so101_kinematic.py's analytic fk/jacobian), it does
not simulate one.

Meant to be reused after ANY experiment in this repo that produces a
frozen rollout on the real SO-101 geometry -- pass trained weights and
an env in, get a stitched mp4 out. Keeps every experiment script free
of camera/mesh/ffmpeg plumbing; call record_kinematic_rollout_video()
from a --video-dir flag the way experiment_so101_kinematic.py does.
"""
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

from env_pybullet import (
    _ensure_urdf_cache, _PYBULLET_URDF_PATH, _LOCKED_JOINT_NAMES,
    _ACTIVE_JOINT_NAMES, _CAM_W, _CAM_H, _CAM_VIEW, _CAM_PROJ,
)


class KinematicPuppetRenderer:
    """Loads the real SO-101 URDF into PyBullet purely as a renderer --
    joint angles are SET (resetJointState), never SIMULATED
    (stepSimulation is never called, so gravity/mass/torque/contact never
    engage). Use this to visualize a (q, target) trajectory that some
    other, physics-free model already computed."""

    def __init__(self, success_radius=0.015):
        _ensure_urdf_cache()
        self._client = p.connect(p.DIRECT)
        self._body = p.loadURDF(str(_PYBULLET_URDF_PATH), useFixedBase=True,
                                 physicsClientId=self._client)
        self._joint_idx = {}
        for i in range(p.getNumJoints(self._body, physicsClientId=self._client)):
            info = p.getJointInfo(self._body, i, physicsClientId=self._client)
            self._joint_idx[info[1].decode()] = i
        marker_shape = p.createVisualShape(
            p.GEOM_SPHERE, radius=success_radius, rgbaColor=[1, 0, 0, 0.85],
            physicsClientId=self._client)
        self._target_marker = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=marker_shape,
            basePosition=[0, 0, 0], physicsClientId=self._client)

    def set_pose(self, q_active, target_xyz):
        for name, qi in zip(_ACTIVE_JOINT_NAMES, q_active):
            p.resetJointState(self._body, self._joint_idx[name], float(qi),
                               physicsClientId=self._client)
        for name in _LOCKED_JOINT_NAMES:
            p.resetJointState(self._body, self._joint_idx[name], 0.0,
                               physicsClientId=self._client)
        p.resetBasePositionAndOrientation(
            self._target_marker, [float(v) for v in target_xyz], [0, 0, 0, 1],
            physicsClientId=self._client)

    def capture_frame(self, out_path):
        _, _, rgba, _, _ = p.getCameraImage(
            _CAM_W, _CAM_H, viewMatrix=_CAM_VIEW, projectionMatrix=_CAM_PROJ,
            renderer=p.ER_TINY_RENDERER, physicsClientId=self._client)
        frame_bgr = cv2.cvtColor(np.asarray(rgba, dtype=np.uint8).reshape(_CAM_H, _CAM_W, 4),
                                  cv2.COLOR_RGBA2BGR)
        cv2.imwrite(str(out_path), frame_bgr)

    def close(self):
        p.disconnect(self._client)


def record_kinematic_rollout_video(env, w, policy_features, out_dir, label,
                                    n_episodes=6, fps=20, action_limit=1.0):
    """Frozen (deterministic, mu-only) rollout of weights `w` through
    `env` (any env.py-style kinematic env: .reset()->(q,target),
    .step(action)->((q,target),r,done,success,info), .max_steps,
    .success_radius), capturing one PyBullet-rendered frame per step,
    stitched into '<out_dir>/<label>.mp4'. `policy_features` is the
    policy class's own `.features(q, target)` staticmethod, so this
    stays policy-agnostic (not tied to LinearGaussianPolicy specifically).
    Returns (mp4_path, [(final_dist, success), ...] per episode)."""
    out_dir = Path(out_dir)
    frame_dir = out_dir / f"frames_{label}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    renderer = KinematicPuppetRenderer(success_radius=env.success_radius)
    frame_i = 0
    results = []
    try:
        for ep in range(n_episodes):
            q, target = env.reset()
            renderer.set_pose(q, target)
            renderer.capture_frame(frame_dir / f"f{frame_i:06d}.png")
            frame_i += 1
            info = {"d_now": None}
            success = False
            for _ in range(env.max_steps):
                phi = policy_features(q, target)
                a = np.clip(w @ phi, -action_limit, action_limit)
                (q, target), r, done, success, info = env.step(a)
                renderer.set_pose(q, target)
                renderer.capture_frame(frame_dir / f"f{frame_i:06d}.png")
                frame_i += 1
                if done:
                    break
            results.append((info["d_now"], success))
    finally:
        renderer.close()

    out_mp4 = out_dir / f"{label}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-pattern_type", "glob",
        "-i", str(frame_dir / "f*.png"), "-pix_fmt", "yuv420p", str(out_mp4),
    ], check=True, capture_output=True)
    shutil.rmtree(frame_dir)
    return out_mp4, results
