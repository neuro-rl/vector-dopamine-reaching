"""REINFORCE three-factor credit: dw_j = eta * xi_j * phi(s) * (r - baseline).
Memoryless (no eligibility trace) -- one shared scalar (r - baseline)
modulates every joint's own local (xi_j, phi(s)) product.

Swap point for later: an eligibility-trace credit class exposing the same
update(policy, phi, xi, r) interface can replace this one without
touching env.py/policy.py/train.py.
"""
import numpy as np


class REINFORCECredit:
    def __init__(self, eta, baseline_alpha=0.05, normalize_deviation=False, dev_var_alpha=0.02, epsilon=0.1):
        self.eta = eta
        self.baseline_alpha = baseline_alpha
        self.baseline = 0.0
        # normalize_deviation (realized-normalized credit variant): per-
        # joint EMA of deviation**2 (textbook REINFORCE score = deviation
        # / variance -- "realized" alone used variance=1 implicitly, which
        # is wrong when the deviation includes Poisson decode noise much
        # larger/more variable than xi's). False (default): every prior
        # behavior (intended/realized variants) byte-identical.
        # dev_var_alpha/epsilon calibrated via a short pilot sweep
        # (scratchpad, 5 seeds x 2 link counts x 6 (eps,alpha) combos):
        # dev_var inited at a neutral prior of 1.0 (not the first noisy
        # single-sample deviation**2 -- that lazy-init caused occasional
        # catastrophic early-training amplification when the first sample
        # happened to be small) using eps=0.1/alpha=0.02, the combo with
        # the fewest 2-link+3-link blow-ups in the sweep -- still not
        # fully stable (see experiment_credit_variant3's own result/
        # report), kept as the best-calibrated setting, not a perfect fix.
        self.normalize_deviation = normalize_deviation
        self.dev_var_alpha = dev_var_alpha
        self.epsilon = epsilon
        self.dev_var = None

    def update(self, policy, phi, deviation, r):
        delta = r - self.baseline
        if self.normalize_deviation:
            if self.dev_var is None:
                self.dev_var = np.ones_like(deviation)
            dev = deviation / (self.dev_var + self.epsilon)
            self.dev_var += self.dev_var_alpha * (deviation ** 2 - self.dev_var)
        else:
            dev = deviation
        policy.w += self.eta * delta * dev[:, None] * phi[None, :]
        self.baseline += self.baseline_alpha * (r - self.baseline)


def joint_error_direction(arm, q, target, method="transpose"):
    """dvec, UNIT-NORMALIZED (||dvec||=1 every step, every joint count,
    every method) -- e = hand - target (output-minus-setpoint error
    convention), both at q -- the PRE-action configuration (same q the
    policy's mu was computed from, not the post-step one). dvec_k is the
    direction joint k should move to reduce reach error: perturbing q by
    +eps*dvec moves the hand toward target (verified numerically, see
    experiment_vector_credit.py's own sanity check), to first order via
    the exact analytic Jacobian (arm.jacobian), not a finite-difference
    approximation.

    method="transpose" (default): dvec = -(J^T @ e), the greedy
    Jacobian-transpose controller -- correlated with error reduction but
    NOT, in general, the coordinated/least-effort joint combination that
    achieves it (biased toward a mediocre, uncoordinated reach,
    especially for a redundant arm, n_links>2, where many joint
    combinations reduce the error equally well and transpose does not
    pick a good one).

    method="pinv": dvec = pinv(J) @ (-e), the resolved-rate / Moore-
    Penrose pseudo-inverse controller -- the least-norm EXACT local
    (instantaneous-linearization) solution to J@dq = -e, not a greedy
    heuristic. For a non-redundant arm (n_links<=2, J square and
    generically invertible) pinv(J) IS inv(J): this method is exactly
    unbiased at the linearization level there. Expected to be less
    biased than "transpose" at every joint count, most so where
    "transpose" struggles most (higher n_links, more redundancy).

    Normalization matters for BOTH methods: raw, un-normalized dvec grows
    steeply with joint count under "transpose" (measured: max-abs ~1.7 at
    n_links=2 up to ~19 at n_links=6), so at a FIXED eta the un-normalized
    signal gives vector credit a joint-count-dependent effective learning
    rate -- tiny steps at low joints, huge steps at high joints -- which
    can produce a low-joints-bad/high-joints-fine shape that is a
    learning-rate artifact, not a statement about credit quality.
    Normalizing to unit norm removes that confound, keeping eta's
    effective step size constant across the sweep AND across methods, so
    "transpose" vs "pinv" differ only in DIRECTION quality (bias), not
    also in step size. (Edge case: if e is ~0 -- already at the target --
    the raw vector is ~0 and would divide by ~0; returned as the zero
    vector instead, since there is no error left to correct.)
    """
    hand = arm.forward_kinematics(q)
    e = hand - target
    J = arm.jacobian(q)
    if method == "pinv":
        dvec = np.linalg.pinv(J) @ (-e)
    else:
        dvec = -(J.T @ e)
    norm = np.linalg.norm(dvec)
    return dvec / norm if norm > 1e-9 else np.zeros_like(dvec)


def joint_error_direction_noisy_outcome(arm, q, target, rng, rate_gain=5.0):
    """Insulation-mechanism check: identical
    to joint_error_direction(method="transpose") EXCEPT the hand position
    used to form e is read through the SAME Poisson spike-count encode/
    decode channel that corrupts PoissonReadoutPolicy's executed action
    (same rate_gain=5.0, so it's the same noise magnitude/type, now routed
    into vector's geometry read instead of only the action). J is still
    computed from the true, uncorrupted q -- only the "outcome" (hand
    position / error) is corrupted (feeding the noisy executed outcome,
    not a full noisy-proprioception rewrite).

    If vector's performance degrades toward scalar's under this corrupted-
    dvec condition, the earlier Poisson-bridge insulation was because
    vector reads a CLEAN geometry signal untouched by the noise, not
    because vector credit is magically immune to noisy inputs in general.
    If it stays robust even here, the insulation story needs revision.

    pos_limit = arm.max_reach (n_links * link_length): the natural bound
    on hand-position magnitude, scaling with joint count the same way
    action_limit scales the action-channel encode in PoissonReadoutPolicy.
    """
    hand = arm.forward_kinematics(q)
    pos_limit = arm.max_reach
    rate = rate_gain * (hand + pos_limit)
    counts = rng.poisson(np.clip(rate, 0.0, None))
    hand_noisy = counts / rate_gain - pos_limit
    e = hand_noisy - target
    J = arm.jacobian(q)
    dvec = -(J.T @ e)
    norm = np.linalg.norm(dvec)
    return dvec / norm if norm > 1e-9 else np.zeros_like(dvec)


class VectorCredit:
    """Per-joint credit (the project's scaling-claim test):
    replaces REINFORCECredit's single shared scalar advantage (r -
    baseline) with a per-joint advantage derived from joint_error_direction
    above. No reward/baseline involved at all -- this is a DIFFERENT
    credit signal, not a modification of the REINFORCE one.

    A_k = dvec_k * deviation_k -- deviation ALONE flips sign with the
    exploration noise and cancels on average; squaring it (by reusing the
    same deviation factor in the weight update below) makes the update
    consistently push mean_k toward dvec_k's direction, scaled by how
    much joint k actually explored this step.

    dW_k = eta * A_k * deviation_k / sigma^2 * phi
         = eta * dvec_k * deviation_k^2 / sigma^2 * phi

    deviation here is xi (the known Gaussian exploration noise), NOT the
    spec's literal (a-mu): traced and confirmed this session that (a-mu)
    creates an unbounded positive-feedback loop. dvec always pushes mu
    the SAME direction (no reward-driven sign reversal to stop it, unlike
    REINFORCE's r-baseline), so mu eventually exceeds the policy's own
    [-1,1] action clip; once it does, a=clip(mu+xi) stops tracking mu,
    so (a-mu) stops being small bounded noise and becomes approximately
    -mu -- large AND growing. Squared, feeding the same always-positive
    dvec direction, that diverges to NaN within a handful of episodes
    regardless of eta (confirmed: n_links=6 diverged at episode 26 even
    at eta=1e-4). This experiment has no Poisson-decode stage, so xi and
    (a-mu) are numerically IDENTICAL except when clipping fires -- which
    is exactly the unstable regime -- so using xi is a bug fix, not a
    deviation from intent, and it keeps the deviation convention
    identical to the scalar baseline's own "intended" default, isolating
    the credit signal as the only difference between the two conditions.
    """
    def __init__(self, eta):
        self.eta = eta

    def update(self, policy, phi, deviation, dvec):
        policy.w += (self.eta * dvec * deviation ** 2
                     / (policy.sigma ** 2))[:, None] * phi[None, :]
