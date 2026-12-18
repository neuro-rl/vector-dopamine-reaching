"""Model-assisted RL: a Jacobian control variate on scalar REINFORCE.
Unbiased by construction -- the reward
still drives learning, the Jacobian only predicts and subtracts the OTHER
joints' estimated contribution to this step's reward, so joint k's own
signal is less contaminated by what every other joint happened to be
doing. No critic, no change of the actual advantage's expectation.

Per-joint reward sensitivity from the model (NOT the unit-normalized dvec
the vector condition uses -- divided by ||e||, the error magnitude,
instead):
    d_j = -(J^T e)_j / (||e|| + eps)

Update, per joint k, leave-one-out control variate over the OTHER joints:
    dW_k = eta * [ (r-b) - beta * sum_{j!=k} d_j*xi_j ] * xi_k/sigma^2 * phi

b: scalar EMA baseline of r, no critic. beta: the control-variate
coefficient, swept over {0.3, 1.0, 3.0}. "scalar" here is this exact
formula at beta=0 (plain REINFORCE, same /sigma^2 convention as this
experiment's model_assisted condition, for a controlled, formula-for-
formula comparison -- NOT credit.py's REINFORCECredit, which lacks the
/sigma^2 term). "vector" is credit.py's existing VectorCredit, unmodified,
kept only as the geometry reference.

Expectation stated honestly up front, not oversold: unbiased by
construction, so on average this cannot do worse than scalar. Whether it
lifts scaling toward vector depends on how well the Jacobian's leave-one-
out prediction is actually correlated with what the other joints did --
if the redundant arm's attribution is ambiguous, the variance reduction
(and thus the scaling gain) will be modest, but construction still
guarantees it cannot hurt on average.

credit.py is NOT modified.
"""
import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import VectorCredit, joint_error_direction

SIGMA, ETA, BASELINE_ALPHA, ACTION_LIMIT = 0.4, 0.1, 0.05, 1.0
NEAR_MULT = 3.0
SEEDS = (0, 4, 7)
N_LINKS_GRID = (2, 3, 4, 5, 6)
CHECKPOINTS = (600, 1500, 3000, 6000)
N_MAX = CHECKPOINTS[-1]
NOISE_LOG_WINDOW = 200
BETAS = (0.3, 1.0, 3.0)
EPS = 1e-6


class ModelAssistedCredit:
    def __init__(self, eta, baseline_alpha, beta, eps=EPS):
        self.eta = eta
        self.baseline_alpha = baseline_alpha
        self.beta = beta
        self.eps = eps
        self.baseline = 0.0

    @staticmethod
    def sensitivity(arm, q, target, eps):
        hand = arm.forward_kinematics(q)
        e = hand - target
        J = arm.jacobian(q)
        raw = -(J.T @ e)
        return raw / (np.linalg.norm(e) + eps)

    def update(self, policy, phi, xi, r, d):
        delta_scalar = r - self.baseline
        prod = d * xi
        leave_one_out = prod.sum() - prod  # per-joint sum_{j!=k} d_j*xi_j
        effective_delta = delta_scalar - self.beta * leave_one_out
        policy.w += (self.eta * effective_delta * xi / (policy.sigma ** 2))[:, None] * phi[None, :]
        self.baseline += self.baseline_alpha * (r - self.baseline)
        return effective_delta


def greedy_rollout(w, seed, n_links, terminate_on_success, n_episodes=150):
    env_rng = np.random.default_rng(900 + seed)
    env = PlanarReacherEnv(n_links, rng=env_rng, terminate_on_success=terminate_on_success)
    episodes = []
    for _ in range(n_episodes):
        q, target = env.reset()
        dists, actions = [], []
        success = False
        for _ in range(env.max_steps):
            phi = LinearGaussianPolicy.features(q, target)
            a = np.clip(w @ phi, -ACTION_LIMIT, ACTION_LIMIT)
            (q, target), r, done, success, info = env.step(a)
            dists.append(info["d_now"])
            actions.append(a.copy())
            if done:
                break
        episodes.append(dict(dists=np.array(dists), actions=np.array(actions),
                              success=success, success_radius=env.arm.success_radius))
    return episodes


def measure(w, seed, n_links):
    eval_real = greedy_rollout(w, seed, n_links, terminate_on_success=True)
    succ = np.mean([ep["success"] for ep in eval_real]) * 100
    eval_full = greedy_rollout(w, seed, n_links, terminate_on_success=False)
    held, near_mags = [], []
    for ep in eval_full:
        d, a, radius = ep["dists"], ep["actions"], ep["success_radius"]
        if (d < NEAR_MULT * radius).any():
            near_mags.extend(np.abs(a[d < NEAR_MULT * radius]).max(axis=1).tolist())
        if (d < radius).any():
            first_hit = np.argmax(d < radius)
            held.append((d[first_hit:] < radius).mean())
    held_frac = np.nanmean(held) if held else float("nan")
    near_mean = np.nanmean(near_mags) if near_mags else float("nan")
    return succ, held_frac, len(held), near_mean


def train(condition, n_links, seed, beta=0.0):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, terminate_on_success=False)
    feature_dim = 2 * n_links + 2
    policy = LinearGaussianPolicy(n_links, feature_dim, SIGMA, ACTION_LIMIT, rng)
    if condition == "vector":
        learner = VectorCredit(ETA)
    else:
        learner = ModelAssistedCredit(ETA, BASELINE_ALPHA, beta)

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
                    noise_samples.append(np.full(n_links, effective_delta))
            if done:
                break
        if ckpt_idx < len(CHECKPOINTS) and ep == CHECKPOINTS[ckpt_idx]:
            wnorms[CHECKPOINTS[ckpt_idx]] = np.linalg.norm(policy.w)
            ckpt_idx += 1
    noise_arr = np.array(noise_samples) if noise_samples else np.zeros((1, n_links))
    per_joint_var = noise_arr.var(axis=0).mean()
    return policy.w, wnorms, per_joint_var


def main():
    print("=== model-assisted RL: Jacobian control variate on scalar REINFORCE ===", flush=True)
    print(f"seeds={SEEDS}  n_links={N_LINKS_GRID}  terminate_on_success=False  {N_MAX} episodes  betas={BETAS}", flush=True)
    conditions = [("scalar", 0.0), ("vector", None)] + [(f"model_b={b:g}", b) for b in BETAS]
    for n_links in N_LINKS_GRID:
        print(f"--- n_links={n_links} ---", flush=True)
        for label, beta in conditions:
            cond_key = "vector" if label == "vector" else "model_assisted"
            succs, helds, near_means, variances, wnorm_final = [], [], [], [], []
            for seed in SEEDS:
                w, wnorms, per_joint_var = train(cond_key, n_links, seed, beta=beta if beta is not None else 0.0)
                succ, held, n_touched, near_mean = measure(w, seed, n_links)
                succs.append(succ)
                helds.append(held)
                near_means.append(near_mean)
                variances.append(per_joint_var)
                wnorm_final.append(wnorms.get(N_MAX, float("nan")))
            print(f"  {label:14s}  succ={np.nanmean(succs):5.1f}%  held_frac={np.nanmean(helds):.3f}  "
                  f"near|a|={np.nanmean(near_means):.3f}  credit_var={np.nanmean(variances):10.4g}  "
                  f"|w|_final={np.nanmean(wnorm_final):10.1f}", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
