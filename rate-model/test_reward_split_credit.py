"""Test the reward-split credit: the literal version of the original idea,
never tested on its own until now.

Three conditions, same task, same methodology, terminate_on_success=False
throughout (so settling can be measured the same way scaling is):

  scalar        REINFORCECredit    dW   = eta*(r-b)*xi*phi            RL, settles, does not scale (established)
  vector        VectorCredit       dW_k = eta*dvec_k*xi_k^2/sigma^2*phi geometry, scales, ratchets (established)
  reward_split  RewardSplitCredit  dW_k = eta*(r_k-b_k)*(xi_k/sigma^2)*phi  per-joint RL, UNTESTED until now

Why reward_split should not ratchet the way vector does (reasoning given up
front so it's checkable, not asserted): vector's modulator dvec_k is a
FIXED-SIGN geometric direction for a given state. Multiplying a fixed-sign
term by plain signed exploration noise xi_k averages to zero over many
steps (the noise cancels the signal), so vector squares xi_k to keep the
modulator always positive -- and that squaring is exactly the one-way
ratchet documented in credit.py's own VectorCredit docstring: xi_k**2 can
never be negative, so there is no reward-driven sign reversal once mu
overshoots.

reward_split's modulator is per_joint_reward r_k (env.py's existing
Jacobian-projected per-joint distance-reduction term), which is SIGNED and
depends on what the action actually did -- negative when joint k's move
made things worse. Plain signed xi_k works here, exactly REINFORCE's
standard score function, applied per joint instead of with one shared
scalar. No squaring, no structural reason to ratchet, in principle.

credit.py is NOT modified. RewardSplitCredit is standalone, defined here,
same convention as every previous script in this investigation.
"""
import copy
import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import REINFORCECredit, VectorCredit, joint_error_direction

SIGMA, ETA, BASELINE_ALPHA, ACTION_LIMIT = 0.4, 0.1, 0.05, 1.0
NEAR_MULT = 3.0
SEEDS = (0, 4, 7)
N_LINKS_GRID = (2, 3, 4, 5, 6)
CHECKPOINTS = (600, 1500, 3000, 6000)
N_MAX = CHECKPOINTS[-1]
NOISE_LOG_WINDOW = 200  # last N training episodes before the final checkpoint


class RewardSplitCredit:
    def __init__(self, eta, baseline_alpha=0.05):
        self.eta = eta
        self.baseline_alpha = baseline_alpha
        self.b = None

    def update(self, policy, phi, deviation, r_k):
        if self.b is None:
            self.b = np.zeros_like(r_k)
        delta_k = r_k - self.b
        policy.w += (self.eta * delta_k * deviation / (policy.sigma ** 2))[:, None] * phi[None, :]
        self.b += self.baseline_alpha * (r_k - self.b)
        return delta_k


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


def train(condition, n_links, seed):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, terminate_on_success=False)
    feature_dim = 2 * n_links + 2
    policy = LinearGaussianPolicy(n_links, feature_dim, SIGMA, ACTION_LIMIT, rng)
    if condition == "scalar":
        learner = REINFORCECredit(ETA, BASELINE_ALPHA)
    elif condition == "vector":
        learner = VectorCredit(ETA)
    else:
        learner = RewardSplitCredit(ETA, BASELINE_ALPHA)

    wnorms = {}
    noise_samples = []  # per-joint credit-signal samples, last NOISE_LOG_WINDOW episodes before N_MAX
    ckpt_idx = 0
    for ep in range(1, N_MAX + 1):
        log_noise = ep > N_MAX - NOISE_LOG_WINDOW
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            if condition == "scalar":
                (q, target), r, done, success, info = env.step(a)
                learner.update(policy, phi, xi, r)
                if log_noise:
                    noise_samples.append(np.full(n_links, r - learner.baseline))
            elif condition == "vector":
                dvec_unit = joint_error_direction(env.arm, q, target)
                (q, target), r, done, success, info = env.step(a)
                learner.update(policy, phi, xi, dvec_unit)
                if log_noise:
                    noise_samples.append(dvec_unit * xi ** 2)
            else:
                (q, target), r, done, success, info = env.step(a)
                r_k = info["per_joint_reward"]
                delta_k = learner.update(policy, phi, xi, r_k)
                if log_noise:
                    noise_samples.append(delta_k.copy())
            if done:
                break
        if ckpt_idx < len(CHECKPOINTS) and ep == CHECKPOINTS[ckpt_idx]:
            wnorms[CHECKPOINTS[ckpt_idx]] = np.linalg.norm(policy.w)
            ckpt_idx += 1
    noise_arr = np.array(noise_samples) if noise_samples else np.zeros((1, n_links))
    per_joint_var = noise_arr.var(axis=0).mean()  # mean over joints of each joint's own variance
    return policy.w, wnorms, per_joint_var


def main():
    print("=== reward-split credit: scalar vs vector vs reward_split ===", flush=True)
    print(f"seeds={SEEDS}  n_links={N_LINKS_GRID}  terminate_on_success=False  {N_MAX} episodes", flush=True)
    for n_links in N_LINKS_GRID:
        print(f"--- n_links={n_links} ---", flush=True)
        for condition in ("scalar", "vector", "reward_split"):
            succs, helds, near_means, variances = [], [], [], []
            wnorm_final = []
            for seed in SEEDS:
                w, wnorms, per_joint_var = train(condition, n_links, seed)
                succ, held, n_touched, near_mean = measure(w, seed, n_links)
                succs.append(succ)
                helds.append(held)
                near_means.append(near_mean)
                variances.append(per_joint_var)
                wnorm_final.append(wnorms.get(N_MAX, float("nan")))
            print(f"  {condition:13s}  succ={np.nanmean(succs):5.1f}%  held_frac={np.nanmean(helds):.3f}  "
                  f"near|a|={np.nanmean(near_means):.3f}  credit_var={np.nanmean(variances):10.4g}  "
                  f"|w|_final={np.nanmean(wnorm_final):10.1f}", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
