"""Per-joint error-direction credit signal for the spiking toy's vector-
dopamine condition -- the SAME
transpose signal validated in the rate toy (reacher_toy/credit.py),
unit-normalized identically. No pseudo-inverse here: that refinement was
tried in the rate toy and made things WORSE (singularity instability),
so it is not reused.
"""
import numpy as np


def joint_error_direction(arm, q, target):
    """dvec = -(J^T @ e), UNIT-NORMALIZED (||dvec||=1 every step, every
    joint count) -- e = hand - target (output-minus-setpoint error
    convention), both at q, the PRE-action configuration (same q used to
    build this step's input encoding, not the post-step one). Identical
    math/convention/sign-derivation to reacher_toy/credit.py's transpose
    method; re-verified here (see experiment_vector_dopamine.py's own
    sanity check) rather than assumed carried over.
    """
    hand = arm.forward_kinematics(q)
    e = hand - target
    J = arm.jacobian(q)
    dvec = -(J.T @ e)
    norm = np.linalg.norm(dvec)
    return dvec / norm if norm > 1e-9 else np.zeros_like(dvec)
