"""Continuous three-factor (STDP eligibility x phasic per-joint dopamine)
learning rule for the spiking toy, replacing the crude episode-end single
commit (train.py) -- revised after the D1-only gate floored: the opponent
pathway is back in, because it supplies the thing a spiking synapse
cannot supply on its own.

Why the opponent is structurally required, not optional polish: an
eligibility trace from pair-based STDP is sign-blind about ACTION
direction -- it records "this synapse was co-active," nothing about
whether strengthening it should push the joint's decoded action up or
down. In the rate toy a weight can be positive or negative, so a single
weight carries that sign. Here, LIFActor already has exactly the
structure needed to carry it instead: self.pref is a FIXED, per-neuron
+1/-1 sign within each joint's M-neuron population (decode() already
combines them as (pref*counts).mean()). pref==+1 neurons are this
toy's D1 ("go", strengthening increases the action); pref==-1 neurons
are D2 ("no-go", strengthening decreases it). The first draft of this
rebuild delivered d_k identically to every neuron in joint k's
population regardless of pref -- which, since pref is a balanced 50/50
split, strengthens-or-weakens D1 and D2 synapses THE SAME WAY, pushing
the decoded action up and down in roughly equal measure every update.
That is a structural cancellation, not a weak signal: it explains why
training was statistically indistinguishable from an untrained (eta=0)
network at every eta tried. Multiplying the per-neuron dopamine by
pref[k, m] (so D1 gets +d_k, D2 gets -d_k, per the locked formula) fixes
the routing: a synapse feeding a +pref neuron now strengthens when d_k>0
(pushing the action up, correctly), and a synapse feeding a -pref neuron
weakens when d_k>0 (reducing its downward pull, also correctly).

Three timescales, all taken from the REAL NEST network's own
stdp_dopamine_synapse config (model/dopamine.py), not toy defaults:
  - STDP pairing kernel: tau_plus = tau_minus = 20 ms (lif_actor.py's
    tau_pre/tau_post -- already the toy's default, unchanged).
  - Eligibility decay: tau_c_d1 = 500 ms for pref==+1 (D1) synapses,
    tau_c_d2 = 120 ms for pref==-1 (D2) synapses -- both real network
    values, now both wired (the D1-only simplification is what broke
    the gate; see above).
  - Phasic dopamine pulse: tau_n = 4 ms. Delivered once per control step
    as a pulse of amplitude d_k (sign-routed via pref, see above), not
    sustained as a steady level. Because tau_n (4 ms) << tau_c (120/500
    ms), eligibility is effectively frozen across the pulse's own decay,
    so the net plasticity transferred by one pulse is exactly its time
    integral: integral_0^inf d_k * exp(-t/tau_n) dt = d_k * tau_n -- an
    analytic shortcut for that integral, not an approximation of a
    different answer.
  - Control step: 50 ms, activate_time's real default -- T=50 sub-steps
    at dt=1ms in LIFActor.simulate_window.

Per control step: c = c * step_decay(pref) + elig_window (persistent
eligibility, carried across control steps WITHIN an episode, decaying at
the pathway-appropriate rate per neuron). c is reset to zero at every
episode start. c is elementwise-capped at c_cap (the eligibility-cap
homeostasis measure the spec calls for), on top of the existing w_min/
w_max weight clip (LIFActor.apply_update, unchanged, reused as-is).

d_k: scalar condition broadcasts (r - baseline) to every joint's group,
sign-routed by pref; baseline is a PER-STEP running average of r (not
the old per-episode total_reward baseline -- dopamine is delivered every
control step now). vector condition computes dvec (credit.joint_error_
direction) from q at this step's START (clean body state, before the
action), broadcasting dvec_k to joint k's group, sign-routed by pref.
Everything else (encoding, LIF dynamics, decode, env) is identical
between conditions.
"""
import numpy as np
from env import PlanarReacherEnv
from lif_actor import LIFActor, RunningBaseline, encode_input_spikes
from credit import joint_error_direction

TAU_C_D1 = 500.0  # ms, D1 (pref==+1) eligibility decay (locked, real network value)
TAU_C_D2 = 120.0  # ms, D2 (pref==-1) eligibility decay (locked, real network value)
TAU_N = 4.0       # ms, phasic dopamine pulse decay (locked, real network value)
STEP_MS = 50.0    # ms, control step == activate_time default (locked)


def features(q, target):
    return np.concatenate([np.cos(q), np.sin(q), target])


def _step_decay_per_neuron(pref):
    """(n_links, M) decay factor for one control step, tau_c_d1 where
    pref==+1 (D1), tau_c_d2 where pref==-1 (D2)."""
    return np.where(pref > 0, np.exp(-STEP_MS / TAU_C_D1), np.exp(-STEP_MS / TAU_C_D2))


def run_episode(env, actor, baseline, eta, rate_mid, rate_gain, c_cap,
                 credit_variant="scalar", probe=None, spike_recorder=None):
    """spike_recorder: optional debug_util.SpikeRecorder (default None,
    every existing caller unaffected) -- when given, every control step's
    raw spike train is also recorded for later NPZ/PDF export. Never pass
    one on the hot training path; it changes nothing numerically (same
    simulate_window call, record_spikes just asks for the 4th return
    value too), but it does cost extra memory/time per step."""
    q, target = env.reset()
    c = np.zeros_like(actor.w)
    step_decay = _step_decay_per_neuron(actor.pref)[:, None, :]  # (n_links,1,M)
    total_reward = 0.0
    for step_idx in range(env.max_steps):
        phi = features(q, target)
        input_spikes = encode_input_spikes(phi, actor.rng, actor.T, actor.dt, rate_mid, rate_gain)
        if spike_recorder is not None:
            counts, elig_window, _, fired_bins = actor.simulate_window(input_spikes, record_spikes=True)
            spike_recorder.record_step(step_idx, fired_bins)
        else:
            counts, elig_window, _ = actor.simulate_window(input_spikes)
        action = actor.decode(counts)
        dvec = joint_error_direction(env.arm, q, target) if credit_variant == "vector" else None
        (q, target), r, done, success, info = env.step(action)
        total_reward += r

        c = c * step_decay + elig_window
        np.clip(c, -c_cap, c_cap, out=c)

        d_k = dvec if credit_variant == "vector" else np.full(env.n_links, r - baseline.value)
        dopamine_per_neuron = d_k[:, None] * actor.pref  # (n_links, M): +d_k on D1, -d_k on D2
        delta = c * dopamine_per_neuron[:, None, :]
        actor.apply_update(delta * TAU_N, eta)
        baseline.update(r)

        if probe is not None:
            probe["c_absmax"].append(float(np.abs(c).max()))
            probe["elig_absmax"].append(float(np.abs(elig_window).max()))
            probe["d_absmax"].append(float(np.abs(d_k).max()))
            probe["delta_absmax"].append(float(np.abs(delta * TAU_N).max()))

        if done:
            break
    return info["d_now"], success, total_reward


def train(n_links, seed, n_episodes, M, tau_m=20.0, V_th=0.3, V_reset=0.0, dt=1.0, T=50,
          tau_pre=20.0, tau_post=20.0, a_plus=1.0, a_minus=1.0, w_init_scale=0.1,
          w_min=-2.0, w_max=2.0, decode_gain=0.5, action_limit=1.0, eta=0.01,
          baseline_alpha=0.05, rate_mid=0.05, rate_gain=0.4, c_cap=1e6,
          credit_variant="scalar", probe=None, return_actor=False,
          debug_dir=None, debug_spike_interval=0, **env_kwargs):
    """debug_dir/debug_spike_interval (default None/0, every existing
    caller unaffected): every debug_spike_interval-th episode (including
    the last), record that episode's full spike train via
    debug_util.SpikeRecorder and save NPZ + rate/raster PDFs to debug_dir
    -- same convention as the production model's cfg.spike_pdf_interval,
    see model/main.py there. Adds real overhead only on episodes it
    actually records; every other episode is untouched."""
    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, **env_kwargs)
    n_input = 2 * n_links + 2
    actor = LIFActor(n_links, n_input, M, rng, tau_m=tau_m, V_th=V_th, V_reset=V_reset,
                      dt=dt, T=T, tau_pre=tau_pre, tau_post=tau_post, a_plus=a_plus,
                      a_minus=a_minus, w_init_scale=w_init_scale, w_min=w_min, w_max=w_max,
                      decode_gain=decode_gain, action_limit=action_limit)
    baseline = RunningBaseline(baseline_alpha)
    final_ds = np.empty(n_episodes)
    successes = np.empty(n_episodes, dtype=bool)
    rewards = np.empty(n_episodes)
    for ep in range(n_episodes):
        record_this_ep = (debug_spike_interval > 0
                           and (ep % debug_spike_interval == 0 or ep == n_episodes - 1))
        spike_recorder = None
        if record_this_ep:
            from debug_util import SpikeRecorder
            spike_recorder = SpikeRecorder(actor.pref, dt_ms=dt, step_ms=STEP_MS)
        final_ds[ep], successes[ep], rewards[ep] = run_episode(
            env, actor, baseline, eta, rate_mid, rate_gain, c_cap,
            spike_recorder=spike_recorder,
            credit_variant=credit_variant, probe=probe)
        if spike_recorder is not None:
            spike_recorder.save(debug_dir, ep)
    if return_actor:
        return final_ds, successes, rewards, actor
    return final_ds, successes, rewards


def frozen_eval(actor, n_links, n_episodes, seed, rate_mid=0.05, rate_gain=0.4):
    """Genuinely frozen evaluation: NO apply_update call anywhere in this
    loop, so the actor's weights never change -- unlike the "tail_succ"
    metric computed from the last-N-episode window of an ongoing train()
    call, which keeps calling apply_update throughout (confirmed directly:
    train_continuous.run_episode calls it unconditionally every step).
    The paper's own Methods text already claims final performance is
    reported this way ("a frozen, greedy rollout... not from the noisier
    numbers seen during training itself") -- this function is what makes
    that claim actually true for the spiking network, matching how
    rate-model's own frozen_succ already works. Uses a seed offset from
    the training seed (matches so101_kinematic.py's own seed=900+seed
    convention), not the same seed/rng stream training left off on, so
    this measures generalization to fresh episodes, not a continuation.

    Critically, NOT actor.rng either (a fresh local generator instead):
    actor.rng is the SAME object that's been continuously advancing
    through the whole training run, so calling this on a live actor
    right after training() silently continues that stream rather than
    restarting it. Anyone who reloads a SAVED checkpoint later
    (replay_checkpoint.py, the only way a reader could ever reproduce
    these numbers) necessarily gets a fresh actor with a fresh rng --
    checkpoints.py saves only w/pref, never rng state. Confirmed this is
    not a minor effect: on the n_links=2 vector sweep, continuing
    actor.rng gave seed 0 a 43.5% frozen score; a fresh stream on the
    EXACT SAME frozen weights gave 3.0%. Using a fresh stream here means
    this function reports the number a reader actually gets back from
    the saved checkpoint, not an artifact of the live process's own
    rng continuing to advance."""
    env_rng = np.random.default_rng(900 + seed)
    input_rng = np.random.default_rng(900_000 + seed)
    env = PlanarReacherEnv(n_links, rng=env_rng)
    succs = np.empty(n_episodes, dtype=bool)
    dists = np.empty(n_episodes)
    for ep in range(n_episodes):
        q, target = env.reset()
        success = False
        for _ in range(env.max_steps):
            phi = features(q, target)
            input_spikes = encode_input_spikes(phi, input_rng, actor.T, actor.dt, rate_mid, rate_gain)
            counts, _, _ = actor.simulate_window(input_spikes)
            action = actor.decode(counts)
            (q, target), r, done, success, info = env.step(action)
            if done:
                break
        succs[ep] = success
        dists[ep] = info["d_now"]
    return float(succs.mean()) * 100.0, float(dists.mean())
