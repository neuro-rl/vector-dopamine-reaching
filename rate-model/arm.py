"""Planar n-link serial arm: forward kinematics + exact Jacobian."""
import numpy as np


class PlanarArm:
    def __init__(self, n_links, link_length=1.0, joint_limit=np.pi, success_radius=0.05):
        """link_length: scalar (every link the same, the original behavior,
        unchanged) or an array-like of length n_links (per-link lengths --
        for a model-mismatch condition that perturbs individual links
        unevenly rather than by one uniform scale factor, since a uniform
        scale leaves the Jacobian's NORMALIZED direction unchanged and so
        cannot test Jacobian error in isolation; see
        decomposed_dvec/experiments/r_exp5_jacobian_state_decomposition.py)."""
        self.n_links = n_links
        self.link_length = link_length
        self._link_lengths = np.broadcast_to(np.asarray(link_length, dtype=float), (n_links,))
        self.joint_limit = joint_limit
        self.success_radius = success_radius
        self.max_reach = float(self._link_lengths.sum())

    def _joint_positions(self, q):
        """(n_links,) cumulative-angle joint positions, position[-1] == hand."""
        cum_angles = np.cumsum(q)
        xs = np.cumsum(self._link_lengths * np.cos(cum_angles))
        ys = np.cumsum(self._link_lengths * np.sin(cum_angles))
        return xs, ys

    def forward_kinematics(self, q):
        xs, ys = self._joint_positions(q)
        return np.array([xs[-1], ys[-1]])

    def jacobian(self, q):
        """(2, n_links). q_i is relative to link i-1's direction (cumsum convention),
        so changing q_i rigidly rotates links i..n-1 about joint i's own pivot --
        the standard revolute-serial-manipulator column formula, exact, not
        a small-angle approximation."""
        xs, ys = self._joint_positions(q)
        hand = np.array([xs[-1], ys[-1]])
        J = np.zeros((2, self.n_links))
        for i in range(self.n_links):
            pivot = np.array([xs[i - 1], ys[i - 1]]) if i > 0 else np.zeros(2)
            r = hand - pivot
            J[:, i] = [-r[1], r[0]]
        return J
