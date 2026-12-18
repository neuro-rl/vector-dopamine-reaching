"""Minimal linear-Gaussian policy: mu_j = w_j . phi(s), a_j = mu_j + xi_j.

Swap point for later: replace with a D1-D2 opponent policy that exposes
the same act(phi) -> (a, mu, xi) interface -- train.py/credit.py don't
need to change.
"""
import numpy as np


class LinearGaussianPolicy:
    def __init__(self, n_links, feature_dim, sigma, action_limit, rng):
        self.n_links = n_links
        self.sigma = sigma
        self.action_limit = action_limit
        self.rng = rng
        self.w = np.zeros((n_links, feature_dim))

    @staticmethod
    def features(q, target):
        return np.concatenate([np.cos(q), np.sin(q), target])

    def act(self, phi):
        mu = self.w @ phi
        xi = self.rng.normal(0.0, self.sigma, size=self.n_links)
        a = np.clip(mu + xi, -self.action_limit, self.action_limit)
        return a, mu, xi

    def act_frozen(self, phi):
        """No exploration noise (xi=0) -- the greedy action a trained
        policy would take, same convention as every other frozen-rollout
        script in this repo (w @ phi, clipped, no rng draw)."""
        mu = self.w @ phi
        return np.clip(mu, -self.action_limit, self.action_limit)


class PoissonReadoutPolicy(LinearGaussianPolicy):
    """Rung 2 of the readout-corruption ladder: a_intended = clip(mu + xi), same as
    the base policy, then an independent Poisson spike-count decode stage
    corrupts it before it ever reaches the environment -- a_intended is
    affine-mapped to a non-negative rate, re-decoded from a sampled count,
    and re-clipped. xi (what credit.py learns from) stays the TRUE,
    known, noise-free Gaussian exploration deviation -- same convention
    as the real codebase's action_deviation (the credit rule sees the
    INTENDED perturbation, not whatever the readout actually did with
    it). This is the one new, independent, state-dependent (variance
    scales with rate, i.e. with the signal itself) noise source the
    credit rule cannot attribute -- the first spiking feature on the
    ladder, nothing else about env/policy-mean/credit changes."""
    def __init__(self, n_links, feature_dim, sigma, action_limit, rng, rate_gain=20.0,
                 neurons_per_joint=1):
        super().__init__(n_links, feature_dim, sigma, action_limit, rng)
        self.rate_gain = rate_gain
        # neurons_per_joint (neuron-budget sweep): M independent neurons per
        # joint, each an i.i.d. Poisson(rate) draw at the SAME per-neuron
        # rate_gain, decoded as their MEAN count -- population averaging,
        # Var(mean of M iid Poisson(rate)) = rate/M, the textbook 1/sqrt(M)
        # relative-noise-reduction this rung tests. M=1 (default) is
        # byte-identical to rung 2/3's single-draw readout (verified).
        self.neurons_per_joint = neurons_per_joint

    def act(self, phi):
        mu = self.w @ phi
        xi = self.rng.normal(0.0, self.sigma, size=self.n_links)
        a_intended = np.clip(mu + xi, -self.action_limit, self.action_limit)
        rate = self.rate_gain * (a_intended + self.action_limit)
        counts = self.rng.poisson(rate[:, None], size=(self.n_links, self.neurons_per_joint))
        mean_count = counts.mean(axis=1)
        a = mean_count / self.rate_gain - self.action_limit
        a = np.clip(a, -self.action_limit, self.action_limit)
        return a, mu, xi

    def act_frozen(self, phi):
        """Exploration noise off (xi=0), but the Poisson decode stage
        stays on -- that stage is the readout noise under test, not
        exploration, so a frozen rollout still passes the intended
        action through it."""
        mu = self.w @ phi
        a_intended = np.clip(mu, -self.action_limit, self.action_limit)
        rate = self.rate_gain * (a_intended + self.action_limit)
        counts = self.rng.poisson(rate[:, None], size=(self.n_links, self.neurons_per_joint))
        mean_count = counts.mean(axis=1)
        a = mean_count / self.rate_gain - self.action_limit
        return np.clip(a, -self.action_limit, self.action_limit)
