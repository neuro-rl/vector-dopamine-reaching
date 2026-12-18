"""E11 -- Generalized lambda-gate: replaces the noise-sensitivity
experiment with a continuous-lambda gate test. Supersedes E10
(S1/S2/S3 sigma sweep): E10's output was stopped and cleared (the main
paper experiments -- E1/E2/E3/E5/E6/E8/E9, calibration -- were never
touched), and E10's own code was later removed entirely once this
module's own smoke/real runs confirmed it was no longer needed (E10's
S1/S2/S3 are the lambda=1/lambda=0/"no action noise at all" special
cases of this generalized family). evaluate()/policy_factory, which
E10 originally defined and this module depended on, were moved to
phase2_harness.py (generic enough to belong in the shared harness)
before E10 was removed, so this import is not a dangling reference.

Generalized gate, continuous lambda in [0, 1]:

    dW_k = eta * dvec_k * G_k(lambda) * phi
    G_k(lambda) = 1 + lambda * (xi_k^2/sigma^2 - 1)

lambda=0 -> G=1 always (E10's S2, deterministic gate/stochastic action).
lambda=1 -> G = xi_k^2/sigma^2 (E10's S1, the original squared-noise rule).
E[G]=1 and Var[G]=2*lambda^2 for every lambda, verified numerically
(this repo, 2026-12-06, 2e6-sample Monte Carlo at sigma=0.4): matches
the predicted 2*lambda^2 to within MC noise at every lambda in
{0, 0.1, 0.25, 0.5, 0.75, 1.0} (see verify_gate_moments() below, same
check, callable directly).

Part 1 coupling fact (verified by reading, not assumed): in this
repo's actual training path (train.py's run_episode -> credit.VectorCredit),
`a, mu, xi = policy.act(phi)` draws ONE xi, used to form BOTH the
executed action `a = clip(mu + xi)` AND (unaltered) the credit gate
`deviation**2` inside VectorCredit.update(policy, phi, xi, dvec). So the
xi inside the original squared-noise gate IS the same noise added to
the action -- coupled, not a separately drawn noise. This is also
exactly what E10's S1/this module's lambda-family "coupled_chi2" gate
reproduces (gate computed from the SAME xi returned by policy.act, not
a fresh draw) -- it is the correct baseline for Part 3's controls
below, which deliberately break that coupling.

Three gate "shapes" (Part 3 controls), all mean 1 / variance 2, differing
in HOW the random draw is made:
  coupled_chi2    G = (xi/sigma)^2 -- xi is the SAME draw that formed
                  the executed action this step (lambda=1 of the family
                  above; the original rule).
  indep_chi2      G = z'^2, z' ~ N(0,1) drawn from an RNG stream
                  dedicated to the gate (see _gate_rng below) -- same
                  distribution as coupled_chi2, independent of the
                  action.
  bernoulli       G = 3*B, B ~ Bernoulli(1/3), also from the dedicated
                  gate RNG -- same mean/variance (3*(1/3)=1,
                  9*(1/3)*(2/3)=2), a genuinely different (two-point,
                  not continuous) shape.
No Gamma gate (deliberately omitted per spec: Gamma(1/2, 2) IS chi^2_1,
so it would just duplicate coupled_chi2/indep_chi2, not add information).

Every condition in every part keeps the action stochastic,
a=clip(mu+xi) every step -- there is no S3-style deterministic-action
condition anywhere in this experiment (out of scope per the spec;
E10 already covers that comparison if it's ever needed again).

The dedicated gate RNG is seeded as np.random.default_rng([seed, 777]),
a stream independent of the main (env+action) rng -- so for indep_chi2/
bernoulli, drawing from it never perturbs the sequence of env.reset()/
policy.act() calls: at a matched seed, env and action draws start
identical across coupled_chi2/indep_chi2/bernoulli, exactly as Part 3
requires ("same ξ realization" for the action across all three; only the
gate differs). They do not STAY identical, though -- G_k(lambda) feeds
directly into dW_k, so the three shapes apply different weight updates
from the very first step. That changes mu on every later step (mu is a
function of the current weights), which changes the executed a=clip(mu+xi)
even though xi itself is still the same draw -- so the action trajectory
(and therefore dvec, phi) diverges across the three shapes once training
has taken a single step, not just by some later knock-on effect.
"""
import time

import numpy as np
from env import PlanarReacherEnv
from policy import LinearGaussianPolicy
from credit import joint_error_direction
from phase2_harness import evaluate, policy_factory


def verify_gate_moments(sigma=0.4, n_samples=2_000_000, lambdas=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
                         seed=0):
    """E[G]=1, Var[G]=2*lambda^2, Monte Carlo (not a training run)."""
    rng = np.random.default_rng(seed)
    xi = rng.normal(0.0, sigma, n_samples)
    out = []
    for lam in lambdas:
        G = 1 + lam * ((xi / sigma) ** 2 - 1)
        out.append(dict(lam=lam, mean_G=float(G.mean()), var_G=float(G.var()),
                         predicted_var=2 * lam ** 2))
    return out


def _gate_rng(seed):
    return np.random.default_rng([seed, 777])


def _run_episode(env, policy, eta, gate_spec, sigma, rng_gate):
    """gate_spec: ("lambda", lam) | ("indep_chi2",) | ("bernoulli",).
    Action is always stochastic, a=clip(mu+xi). Returns the per-joint
    gate values actually applied this episode (for the empirical
    gate-variance diagnostic)."""
    q, target = env.reset()
    gates = []
    for _ in range(env.max_steps):
        phi = policy.features(q, target)
        dvec = joint_error_direction(env.arm, q, target)
        a, mu, xi = policy.act(phi)
        kind = gate_spec[0]
        if kind == "lambda":
            lam = gate_spec[1]
            gate = 1.0 + lam * ((xi / sigma) ** 2 - 1.0)
        elif kind == "indep_chi2":
            zp = rng_gate.normal(0.0, 1.0, size=policy.n_links)
            gate = zp ** 2
        elif kind == "bernoulli":
            b = rng_gate.binomial(1, 1.0 / 3.0, size=policy.n_links)
            gate = 3.0 * b
        else:
            raise ValueError(f"unknown gate_spec kind {kind!r}")
        gates.append(gate.copy())
        policy.w += (eta * dvec * gate)[:, None] * phi[None, :]
        (q, target), r, done, success, info = env.step(a)
        if done:
            break
    return gates


def train_run(n_links, seed, gate_spec, sigma, link_length, n_episodes, eta, action_limit):
    rng = np.random.default_rng(seed)
    rng_gate = _gate_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, link_length=link_length)
    policy = LinearGaussianPolicy(n_links, 2 * n_links + 2, sigma, action_limit, rng)
    all_gates = []
    for _ in range(n_episodes):
        gates = _run_episode(env, policy, eta, gate_spec, sigma, rng_gate)
        all_gates.extend(gates)
    diverged = bool(not np.all(np.isfinite(policy.w)))
    arr = np.asarray(all_gates)
    gate_var, gate_mean = float(np.var(arr)), float(np.mean(arr))
    return policy, diverged, gate_var, gate_mean


def _train_eval(n_links, seed, gate_spec, sigma, link_length, n_episodes, eta, action_limit,
                 n_eval_episodes):
    policy, diverged, gate_var, gate_mean = train_run(
        n_links, seed, gate_spec, sigma, link_length, n_episodes, eta, action_limit)
    ev = evaluate(n_links, seed, policy, link_length, n_eval_episodes)
    return dict(diverged=diverged, gate_var=gate_var, gate_mean=gate_mean, **ev)


def run_r_exp21_lambda_gate(cfg):
    seeds = cfg["seeds"]
    n_episodes = cfg["n_episodes"]
    n_eval_episodes = cfg["n_eval_episodes"]
    eta, action_limit = cfg["eta"], cfg["action_limit"]
    total_length = cfg["total_length"]
    sigma = cfg["sigma"]

    def link_length(n_links):
        return total_length / n_links

    t0 = time.time()
    moments = verify_gate_moments(sigma=sigma)
    print("=== Part 1: E[G]=1, Var[G]=2*lambda^2 (Monte Carlo, 2e6 samples) ===")
    for m in moments:
        print(f"  lambda={m['lam']:4.2f}  mean(G)={m['mean_G']:.5f}  "
              f"var(G)={m['var_G']:.5f} (predicted {m['predicted_var']:.5f})")
    print("[Part 1 coupling fact] verified by reading train.py/credit.py: the xi inside "
          "VectorCredit's squared gate IS the same draw used to form the executed action "
          "a=clip(mu+xi) -- coupled, not a separately drawn noise. See this module's own "
          "docstring for the exact call-path evidence.")

    rows = []

    # ---- Part 2: primary lambda dose-response ----
    print("\n=== Part 2: lambda dose-response ===", flush=True)
    for n_links in cfg["n_links_part2"]:
        ll = link_length(n_links)
        for lam in cfg["lambdas"]:
            for seed in seeds:
                r = _train_eval(n_links, seed, ("lambda", lam), sigma, ll, n_episodes, eta,
                                 action_limit, n_eval_episodes)
                rows.append(dict(part="part2_dose_response", n_links=n_links, lam=lam,
                                  gate_type="lambda", sigma=sigma, seed=seed, **r))
            sel = [r for r in rows if r["part"] == "part2_dose_response" and r["n_links"] == n_links
                   and r["lam"] == lam]
            print(f"n_links={n_links} lambda={lam:4.2f}  "
                  f"dist={np.mean([r['dist_mean'] for r in sel]):.4f} "
                  f"succ={np.mean([r['succ'] for r in sel]):5.1f}%  "
                  f"gate_var={np.mean([r['gate_var'] for r in sel]):.3f}  "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)

    # ---- Part 3: control, coupling and shape (lambda=1 variance only) ----
    print("\n=== Part 3: gate shape controls (lambda=1 variance, n in {4,5}) ===", flush=True)
    gate_types = [("coupled_chi2", ("lambda", 1.0)), ("indep_chi2", ("indep_chi2",)),
                  ("bernoulli", ("bernoulli",))]
    for n_links in cfg["n_links_part3"]:
        ll = link_length(n_links)
        for gate_name, gate_spec in gate_types:
            for seed in seeds:
                r = _train_eval(n_links, seed, gate_spec, sigma, ll, n_episodes, eta,
                                 action_limit, n_eval_episodes)
                rows.append(dict(part="part3_gate_shape", n_links=n_links, lam=1.0,
                                  gate_type=gate_name, sigma=sigma, seed=seed, **r))
            sel = [r for r in rows if r["part"] == "part3_gate_shape" and r["n_links"] == n_links
                   and r["gate_type"] == gate_name]
            print(f"n_links={n_links} gate_type={gate_name:12s}  "
                  f"dist={np.mean([r['dist_mean'] for r in sel]):.4f} "
                  f"succ={np.mean([r['succ'] for r in sel]):5.1f}%  "
                  f"gate_var={np.mean([r['gate_var'] for r in sel]):.3f}  "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)

    # ---- Part 4: secondary sigma robustness (lambda=1, small) ----
    print("\n=== Part 4: sigma robustness (lambda=1, n in {4,5}) ===", flush=True)
    for n_links in cfg["n_links_part4"]:
        ll = link_length(n_links)
        for sig in cfg["sigmas_part4"]:
            for seed in seeds:
                r = _train_eval(n_links, seed, ("lambda", 1.0), sig, ll, n_episodes, eta,
                                 action_limit, n_eval_episodes)
                rows.append(dict(part="part4_sigma_robustness", n_links=n_links, lam=1.0,
                                  gate_type="lambda", sigma=sig, seed=seed, **r))
            sel = [r for r in rows if r["part"] == "part4_sigma_robustness" and r["n_links"] == n_links
                   and r["sigma"] == sig]
            print(f"n_links={n_links} sigma={sig:<5}  "
                  f"dist={np.mean([r['dist_mean'] for r in sel]):.4f} "
                  f"succ={np.mean([r['succ'] for r in sel]):5.1f}%  "
                  f"gate_var={np.mean([r['gate_var'] for r in sel]):.3f}  "
                  f"({time.time()-t0:.1f}s elapsed)", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s")
    return dict(rows=rows, gate_moments_check=moments)
