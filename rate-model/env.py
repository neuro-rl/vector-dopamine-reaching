"""Minimal reacher environment: fixed target at a set fraction of the
arm's own max reach, reward = per-step hand-to-target distance reduction.

per_joint_reward (returned in info, NOT used by the first experiment's
learning signal): the same exact Jacobian-linearized additive decomposition
the real codebase uses -- unit_dir @ J[:, i] * actual_dq[i] -- kept here so
a later per-joint-credit experiment is a drop-in swap, not a rewrite.
"""
import numpy as np
from arm import PlanarArm


class PlanarReacherEnv:
    def __init__(self, n_links, rng, target_frac=0.6, target_angle=np.pi / 4,
                 max_steps=40, action_scale=0.08, joint_limit=np.pi,
                 success_radius=0.05, start_jitter=0.3, terminate_on_success=True,
                 link_length=1.0):
        self.arm = PlanarArm(n_links, link_length=link_length, joint_limit=joint_limit,
                              success_radius=success_radius)
        self.n_links = n_links
        self.max_steps = max_steps
        self.action_scale = action_scale
        self.start_jitter = start_jitter
        self.terminate_on_success = terminate_on_success
        self.rng = rng
        r = target_frac * self.arm.max_reach
        self.target = np.array([r * np.cos(target_angle), r * np.sin(target_angle)])

    def reset(self):
        self.q = self.rng.uniform(-self.start_jitter, self.start_jitter, size=self.n_links)
        self.step_count = 0
        self.d_prev = float(np.linalg.norm(self.target - self.arm.forward_kinematics(self.q)))
        return self.q.copy(), self.target.copy()

    def step(self, action):
        q_before = self.q.copy()
        hand_before = self.arm.forward_kinematics(q_before)
        J = self.arm.jacobian(q_before)
        dq = action * self.action_scale
        q_new = np.clip(q_before + dq, -self.arm.joint_limit, self.arm.joint_limit)
        actual_dq = q_new - q_before
        self.q = q_new

        hand_now = self.arm.forward_kinematics(self.q)
        d_now = float(np.linalg.norm(self.target - hand_now))
        reward = self.d_prev - d_now

        direction = self.target - hand_before
        dist_before = np.linalg.norm(direction)
        unit_dir = direction / dist_before if dist_before > 1e-9 else np.zeros(2)
        per_joint_reward = (unit_dir @ J) * actual_dq

        self.d_prev = d_now
        self.step_count += 1
        success = d_now < self.arm.success_radius
        terminated = self.step_count >= self.max_steps
        if self.terminate_on_success and success:
            terminated = True
        info = {"per_joint_reward": per_joint_reward, "d_now": d_now}
        return (self.q.copy(), self.target.copy()), reward, terminated, success, info
