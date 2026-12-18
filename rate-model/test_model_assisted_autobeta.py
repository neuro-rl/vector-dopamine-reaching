"""Model-assisted RL, auto-tuned beta: the
closing test for the Jacobian control-variate on scalar REINFORCE.

Correction to the earlier fixed-beta run's diagnosis, so the record stays
accurate: d_j = -(J^T e)_j / ||e|| does NOT blow up near the target (as
||e||->0 it approaches -(J^T e_hat), bounded, and the numerator ->0 too at
exactly zero error -- not a singularity). The fixed betas swept there
(0.3, 1.0, 3.0) were simply past the optimal coefficient, Cov/Var of the
control variate against the thing it's meant to cancel -- past-optimal is
exactly where a control variate starts ADDING variance instead of removing
it, and the leave-one-out sum has more terms as joints grow, so the
over-correction gets worse at high joint count. That is a coefficient
problem, not a mechanism failure.

This script estimates beta online, per joint, as a running regression
coefficient: beta_k = Cov(delta_scalar, CV_k) / Var(CV_k), both tracked via
EMA. At the true optimal beta a control variate provably cannot raise
variance above the base estimator's own -- so model_auto's credit_var
should come out <= scalar's, by construction, not larger. Hard stop after
this: if model_auto only matches scalar, that's the honest negative, the
Jacobian is too weak a predictor on a redundant arm to buy scaling even at
the best possible coefficient. If it beats scalar, that's upside. Either
way the proximity-gate result (test_vector_proximity_gate.py /
test_gate_joint_sweep_10seed.py, d_stop=0.5) is the paper's settling result
regardless -- this run is not load-bearing for it.

credit.py is NOT modified. Reuses ModelAssistedCredit's sensitivity(),
greedy_rollout() and measure() from test_model_assisted_credit.py verbatim
(importing, not copying) so the beta=0/vector reference numbers are
directly comparable to that run's table.
"""
import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import VectorCredit, joint_error_direction
from test_model_assisted_credit import (
    ModelAssistedCredit, greedy_rollout, measure,
    SIGMA, ETA, BASELINE_ALPHA, ACTION_LIMIT, EPS,
)

SEEDS = (0, 4, 7)
N_LINKS_GRID = (2, 3, 4, 5, 6)
CHECKPOINTS = (600, 1500, 3000, 6000)
N_MAX = CHECKPOINTS[-1]
NOISE_LOG_WINDOW = 200
STAT_ALPHA = 0.01
WARMUP_STEPS = 500


class AutoBetaCredit:
    """Same update as ModelAssistedCredit, but beta is a per-joint running
    regression coefficient instead of a fixed sweep value."""

    def __init__(self, eta, baseline_alpha, stat_alpha=STAT_ALPHA, eps=EPS, warmup=WARMUP_STEPS):
        self.eta = eta
        self.baseline_alpha = baseline_alpha
        self.stat_alpha = stat_alpha
        self.eps = eps
        self.warmup = warmup
        self.baseline = 0.0
        self.cv_mean = None
        self.cov = None
        self.var = None
        self.n_updates = 0
        self.beta_log = []

    def update(self, policy, phi, xi, r, d):
        n_links = xi.shape[0]
        if self.cv_mean is None:
            self.cv_mean = np.zeros(n_links)
            self.cov = np.zeros(n_links)
            self.var = np.zeros(n_links)

        delta_scalar = r - self.baseline
        prod = d * xi
        leave_one_out = prod.sum() - prod  # per-joint sum_{j!=k} d_j*xi_j

        self.n_updates += 1
        self.cv_mean += self.stat_alpha * (leave_one_out - self.cv_mean)
        cv_centered = leave_one_out - self.cv_mean
        self.cov += self.stat_alpha * (delta_scalar * cv_centered - self.cov)
        self.var += self.stat_alpha * (cv_centered ** 2 - self.var)

        if self.n_updates > self.warmup:
            beta = self.cov / (self.var + self.eps)
        else:
            beta = np.zeros(n_links)
        self.beta_log.append(beta.copy())

        effective_delta = delta_scalar - beta * leave_one_out
        policy.w += (self.eta * effective_delta * xi / (policy.sigma ** 2))[:, None] * phi[None, :]
        self.baseline += self.baseline_alpha * (r - self.baseline)
        return effective_delta


def train(condition, n_links, seed):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, terminate_on_success=False)
    feature_dim = 2 * n_links + 2
    policy = LinearGaussianPolicy(n_links, feature_dim, SIGMA, ACTION_LIMIT, rng)
    if condition == "vector":
        learner = VectorCredit(ETA)
    elif condition == "scalar":
        learner = ModelAssistedCredit(ETA, BASELINE_ALPHA, beta=0.0)
    else:
        learner = AutoBetaCredit(ETA, BASELINE_ALPHA)

    wnorms = {}
    noise_samples = []
    ckpt_idx = 0
    for ep in range(1, N_MAX + 1):
        log_noise = ep > N_MAX - NOISE_LOG_WINDOW
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            if condition == "vector":
                dvec_unit = joint_error_direction(env.arm, q, target)
                (q, target), r, done, success, info = env.step(a)
                learner.update(policy, phi, xi, dvec_unit)
                if log_noise:
                    noise_samples.append(dvec_unit * xi ** 2)
            else:
                d = ModelAssistedCredit.sensitivity(env.arm, q, target, EPS)
                (q, target), r, done, success, info = env.step(a)
                effective_delta = learner.update(policy, phi, xi, r, d)
                if log_noise:
                    noise_samples.append(np.atleast_1d(effective_delta).copy()
                                          if condition != "scalar"
                                          else np.full(n_links, effective_delta))
            if done:
                break
        if ckpt_idx < len(CHECKPOINTS) and ep == CHECKPOINTS[ckpt_idx]:
            wnorms[CHECKPOINTS[ckpt_idx]] = np.linalg.norm(policy.w)
            ckpt_idx += 1
    noise_arr = np.array(noise_samples) if noise_samples else np.zeros((1, n_links))
    per_joint_var = noise_arr.var(axis=0).mean()
    beta_final = (np.mean(learner.beta_log[-NOISE_LOG_WINDOW:], axis=0)
                  if condition == "model_auto" and learner.beta_log else None)
    return policy.w, wnorms, per_joint_var, beta_final


def main():
    print("=== model-assisted RL, auto-tuned beta (regression coefficient Cov/Var) ===", flush=True)
    print(f"seeds={SEEDS}  n_links={N_LINKS_GRID}  terminate_on_success=False  {N_MAX} episodes", flush=True)
    for n_links in N_LINKS_GRID:
        print(f"--- n_links={n_links} ---", flush=True)
        for condition in ("scalar", "vector", "model_auto"):
            succs, helds, near_means, variances, wnorm_final, betas = [], [], [], [], [], []
            for seed in SEEDS:
                w, wnorms, per_joint_var, beta_final = train(condition, n_links, seed)
                succ, held, n_touched, near_mean = measure(w, seed, n_links)
                succs.append(succ)
                helds.append(held)
                near_means.append(near_mean)
                variances.append(per_joint_var)
                wnorm_final.append(wnorms.get(N_MAX, float("nan")))
                if beta_final is not None:
                    betas.append(np.mean(beta_final))
            beta_str = f"  beta_mean={np.mean(betas):7.3f}" if betas else ""
            print(f"  {condition:12s}  succ={np.nanmean(succs):5.1f}%  held_frac={np.nanmean(helds):.3f}  "
                  f"near|a|={np.nanmean(near_means):.3f}  credit_var={np.nanmean(variances):10.4g}  "
                  f"|w|_final={np.nanmean(wnorm_final):10.1f}{beta_str}", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
