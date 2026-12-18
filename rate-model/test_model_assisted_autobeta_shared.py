"""Model-assisted control variate, auto-tuned SHARED beta. Closing
test for model-assisted RL.

Same idea as every earlier pass: clean joint k's reward signal by
subtracting the model's estimate of what the OTHER joints contributed to
the shared reward. Only change from test_model_assisted_autobeta.py: beta
is a single scalar shared across all joints (not a per-joint running
coefficient), estimated as cov/var pooled across joints each step, and
explicitly clipped to [0, 5] (the earlier per-joint version never needed
the clip -- its betas were ~0.001-0.011 -- but it's included here as a
safety bound).

    d_j = -(J^T e)_j / (||e|| + eps)           per-joint model estimate (bounded)
    C_k = sum_{j!=k} d_j * xi_j                leave-one-out control variate
    beta = clip(EMA(mean_k[(r-b)*C_k]) / EMA(mean_k[C_k^2]), 0, 5)
    dW_k = eta * [(r-b) - beta*C_k] * xi_k/sigma^2 * phi

Expectation stated up front: at the auto-tuned beta, variance is at most
scalar's, so success should not fall below scalar. Worst case it matches
scalar (confirmed negative); best case it lifts scaling toward vector.
Hard stop after this -- last RL variant in this line of investigation.

credit.py is NOT modified. Reuses ModelAssistedCredit.sensitivity(),
greedy_rollout() and measure() from test_model_assisted_credit.py verbatim.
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
BETA_CLIP = (0.0, 5.0)


class SharedAutoBetaCredit:
    def __init__(self, eta, baseline_alpha, stat_alpha=STAT_ALPHA, eps=EPS, warmup=WARMUP_STEPS):
        self.eta = eta
        self.baseline_alpha = baseline_alpha
        self.stat_alpha = stat_alpha
        self.eps = eps
        self.warmup = warmup
        self.baseline = 0.0
        self.cov_ema = 0.0
        self.var_ema = 0.0
        self.n_updates = 0
        self.beta_log = []

    def update(self, policy, phi, xi, r, d):
        delta_scalar = r - self.baseline
        prod = d * xi
        c_k = prod.sum() - prod  # per-joint leave-one-out control variate

        self.n_updates += 1
        pooled_cov_sample = np.mean(delta_scalar * c_k)
        pooled_var_sample = np.mean(c_k ** 2)
        self.cov_ema += self.stat_alpha * (pooled_cov_sample - self.cov_ema)
        self.var_ema += self.stat_alpha * (pooled_var_sample - self.var_ema)

        if self.n_updates > self.warmup:
            beta = float(np.clip(self.cov_ema / (self.var_ema + self.eps), *BETA_CLIP))
        else:
            beta = 0.0
        self.beta_log.append(beta)

        effective_delta = delta_scalar - beta * c_k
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
        learner = SharedAutoBetaCredit(ETA, BASELINE_ALPHA)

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
    beta_final = (np.mean(learner.beta_log[-NOISE_LOG_WINDOW:])
                  if condition == "model_auto" and learner.beta_log else None)
    return policy.w, wnorms, per_joint_var, beta_final


def main():
    print("=== model-assisted RL, auto-tuned SHARED beta (clip [0,5]) ===", flush=True)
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
                    betas.append(beta_final)
            beta_str = f"  beta_mean={np.mean(betas):7.3f}" if betas else ""
            print(f"  {condition:12s}  succ={np.nanmean(succs):5.1f}%  held_frac={np.nanmean(helds):.3f}  "
                  f"near|a|={np.nanmean(near_means):.3f}  credit_var={np.nanmean(variances):10.4g}  "
                  f"|w|_final={np.nanmean(wnorm_final):10.1f}{beta_str}", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
