"""Mechanism data behind the paper's Figure~\\ref{fig:variance} (Section
5.1, "credit-signal variance climbing with joint count under the scalar
rule"). Measures the per-joint credit TERM actually applied in the
weight update, not success/distance -- same exact training config as
configs/rate_scaling.py (Figure 1 / fig:rate-scaling), so this is the
variance behind that same run, not a separate experiment.

Credit term recorded each step, matching each condition's own update
rule in credit.py:
  intended (scalar): delta = r - baseline, the ONE shared number handed
      to every joint that step (REINFORCECredit.update).
  vector (geometric): dvec_k * xi_k**2 per joint (VectorCredit.update,
      before the eta/sigma^2/phi factors -- those don't affect variance
      comparisons since both conditions share eta and sigma).
  reward_split: delta_k = r_k - baseline_k per joint (RewardSplitCredit,
      same per-joint-reward variant tested in Section 4.4's negative
      result; added here so its variance is measured under this run's
      exact config instead of the separate, differently-configured
      exploratory script (test_reward_split_credit.py: 3 seeds,
      terminate_on_success=False, 6000 episodes) that originally
      produced its numbers, whose scalar-variance numbers disagreed
      with this canonical run -- an internal contradiction now fixed.

Recorded over the last 100 episodes of training (same "steady state"
window credit_scaling.py's own succ/dist metrics use), not the noisy
early-training transient. credit_var per seed is the across-step
variance of that recorded series (vector: per-joint variance, then
averaged across joints). Reported as the mean +/- SEM over the same 10
seeds rate_scaling.py uses.

    micromamba run -n snn310 python compute_credit_variance.py
"""
import csv
from pathlib import Path

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import REINFORCECredit, VectorCredit, joint_error_direction


class RewardSplitCredit:
    """Standalone, matches test_reward_split_credit.py's definition exactly."""

    def __init__(self, eta, baseline_alpha):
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

N_LINKS_GRID = (2, 3, 4, 5, 6)
SEEDS = list(range(10))
N_EPISODES = 600
LAST_N = 100
SIGMA, ETA, BASELINE_ALPHA, ACTION_LIMIT = 0.4, 0.1, 0.05, 1.0
OUT_CSV = Path(__file__).resolve().parent / "mechanism_variance.csv"


def run_and_record(n_links, seed, variant):
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)
    feature_dim = 2 * n_links + 2
    policy = LinearGaussianPolicy(n_links, feature_dim, SIGMA, ACTION_LIMIT, rng)
    if variant == "vector":
        learner = VectorCredit(ETA)
    elif variant == "reward_split":
        learner = RewardSplitCredit(ETA, BASELINE_ALPHA)
    else:
        learner = REINFORCECredit(ETA, BASELINE_ALPHA)

    recorded = []
    for ep in range(N_EPISODES):
        record = ep >= N_EPISODES - LAST_N
        q, target = env.reset()
        for _ in range(env.max_steps):
            phi = policy.features(q, target)
            a, mu, xi = policy.act(phi)
            if variant == "vector":
                dvec = joint_error_direction(env.arm, q, target)
                (q, target), r, done, success, info = env.step(a)
                learner.update(policy, phi, xi, dvec)
                if record:
                    recorded.append(dvec * xi ** 2)
            elif variant == "reward_split":
                (q, target), r, done, success, info = env.step(a)
                r_k = info["per_joint_reward"]
                delta_k = learner.update(policy, phi, xi, r_k)
                if record:
                    recorded.append(delta_k.copy())
            else:
                (q, target), r, done, success, info = env.step(a)
                delta_pre = r - learner.baseline  # same delta the update below applies
                learner.update(policy, phi, xi, r)
                if record:
                    recorded.append(delta_pre)
            if done:
                break
    recorded = np.asarray(recorded)
    if variant == "intended":
        return recorded.var()
    return recorded.var(axis=0).mean()  # per-joint variance, averaged across joints


def main():
    rows = []
    for n_links in N_LINKS_GRID:
        for variant in ("intended", "vector", "reward_split"):
            per_seed = [run_and_record(n_links, seed, variant) for seed in SEEDS]
            per_seed = np.asarray(per_seed)
            mean, sem = per_seed.mean(), per_seed.std() / len(SEEDS) ** 0.5
            rows.append([n_links, variant, mean, sem])
            print(f"n_links={n_links}  variant={variant:9s}  "
                  f"credit_var={mean:.6g} (+/- {sem:.3g} SEM)", flush=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_links", "variant", "credit_var_mean", "credit_var_sem"])
        w.writerows(rows)
    print("wrote", OUT_CSV)


if __name__ == "__main__":
    main()
