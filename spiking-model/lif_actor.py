"""Minimal real spiking actor: Poisson input encoding, LIF neurons per
joint, population-vector spike-count readout, reward-modulated pair-based
STDP. No Gaussian exploration anywhere -- spiking stochasticity (Poisson
input + LIF threshold dynamics) IS the exploration.

Extensible by design: LIFActor owns one M-neuron population PER JOINT
with NO cross-joint or cross-population connections, encode_input_spikes
is a free function independent of the actor, and the STDP update lives
in one method (update_from_episode) -- a later D1-D2 opponent rung can
add a second population per joint (with cross-inhibition) without
touching encode_input_spikes or the env; lateral inhibition can add
within-population connections in simulate_window without touching
update_from_episode.
"""
import numpy as np


def encode_input_spikes(phi, rng, T, dt, rate_mid, rate_gain):
    """phi: (n_input,) feature vector (roughly in [-1,1]). Returns a
    (n_input, T) boolean spike train: each bin is an independent Bernoulli
    draw with p = clip(rate_mid + rate_gain*phi, 0, 1/dt) * dt -- the
    small-dt discrete-time approximation to a Poisson process, firing
    rate proportional to (offset to stay non-negative, like the rate
    toy's own Poisson-readout encode) the feature value."""
    rate = np.clip(rate_mid + rate_gain * phi, 0.0, None)
    p = np.clip(rate * dt, 0.0, 1.0)
    return rng.random((len(phi), T)) < p[:, None]


class LIFActor:
    def __init__(self, n_links, n_input, M, rng, tau_m=20.0, V_th=1.0, V_reset=0.0,
                 dt=1.0, T=20, tau_pre=20.0, tau_post=20.0, a_plus=1.0, a_minus=1.0,
                 w_init_scale=0.05, w_min=-2.0, w_max=2.0, decode_gain=1.0,
                 action_limit=1.0, tau_readout=20.0, decode_gain_v=1.0):
        self.n_links = n_links
        self.n_input = n_input
        self.M = M
        self.dt = dt
        self.T = T
        self.V_th = V_th
        self.V_reset = V_reset
        self.mem_decay = np.exp(-dt / tau_m)
        self.pre_decay = np.exp(-dt / tau_pre)
        self.post_decay = np.exp(-dt / tau_post)
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.w_min, self.w_max = w_min, w_max
        self.decode_gain = decode_gain
        self.action_limit = action_limit
        # LI instrument readout (execution-side only, no parameters, no
        # threshold, not part of the STDP-learned actor): per-joint leaky
        # integrator of the SAME pref-weighted population spikes used by
        # the count readout, just accumulated with a leak instead of a
        # flat sum -- the "voltage" readout proposed as the execution-
        # noise-averaging counterpart to batching's credit-noise averaging.
        self.li_decay = np.exp(-dt / tau_readout)
        self.decode_gain_v = decode_gain_v
        self.rng = rng
        self.w = rng.normal(0.0, w_init_scale, size=(n_links, n_input, M))
        # fixed per-neuron decode sign, balanced split within each joint's
        # population (same role as the real NEST actor's axis_aligned_pref
        # / rate toy's population-vector decode -- the SIGN is fixed, only
        # the input->neuron weights are learned).
        self.pref = np.empty((n_links, M))
        for j in range(n_links):
            signs = np.resize([1.0, -1.0], M)
            rng.shuffle(signs)
            self.pref[j] = signs

    def simulate_window(self, input_spikes, record_spikes=False):
        """input_spikes: (n_input, T) bool. Returns (counts (n_links,M),
        elig (n_links,n_input,M), V_li (n_links,)). elig is this window's
        STDP eligibility contribution, pre-before-post potentiating + the
        standard pair-based depression counterpart, both from TRACES AS OF
        THE END OF THE PREVIOUS BIN (a spike never credits itself). V_li
        is the per-joint leaky-integrator instrument readout: same
        pref-weighted population spikes as the count readout, accumulated
        with a leak across the window instead of flatly summed -- an
        alternative EXECUTION-side readout, computed alongside counts but
        not used by learning (STDP/elig is unaffected by which readout the
        caller decodes the action from).

        record_spikes=True (default False, every existing caller
        unaffected): also returns a 4th value, fired_bins, the raw
        (T, n_links, M) boolean spike train for this window -- the thing
        simulate_window otherwise discards every bin (only the summed
        counts survive). Debug/visualization use only, see debug_util.py;
        never enabled on the hot training path."""
        pre_trace = np.zeros(self.n_input)
        post_trace = np.zeros((self.n_links, self.M))
        V = np.zeros((self.n_links, self.M))
        elig = np.zeros((self.n_links, self.n_input, self.M))
        counts = np.zeros((self.n_links, self.M))
        V_li = np.zeros(self.n_links)
        fired_bins = np.empty((self.T, self.n_links, self.M), dtype=bool) if record_spikes else None
        for t in range(self.T):
            pre_t = input_spikes[:, t].astype(float)
            I_syn = np.einsum('i,lik->lk', pre_t, self.w)
            V = V * self.mem_decay + I_syn
            fired = V >= self.V_th
            counts += fired
            if record_spikes:
                fired_bins[t] = fired
            V_li = V_li * self.li_decay + (self.pref * fired).sum(axis=1)
            if pre_t.any():
                elig -= self.a_minus * pre_t[None, :, None] * post_trace[:, None, :]
            if fired.any():
                elig += self.a_plus * fired[:, None, :] * pre_trace[None, :, None]
            pre_trace = pre_trace * self.pre_decay + pre_t
            post_trace = post_trace * self.post_decay + fired.astype(float)
            V = np.where(fired, self.V_reset, V)
        if record_spikes:
            return counts, elig, V_li, fired_bins
        return counts, elig, V_li

    def decode(self, counts):
        """Population-vector readout: mean(pref_k * count_k) per joint,
        scaled and clipped -- bidirectional even though each neuron's own
        spike count is non-negative, because pref is signed."""
        a = self.decode_gain * (self.pref * counts).mean(axis=1)
        return np.clip(a, -self.action_limit, self.action_limit)

    def decode_voltage(self, V_li):
        """LI-instrument readout: scale+clip the leaky-integrated,
        pref-weighted spike voltage, divided by M (like decode()'s own
        .mean(axis=1)) so decode_gain_v is on the same per-neuron scale as
        decode_gain and comparable across the M sweep."""
        a = self.decode_gain_v * (V_li / self.M)
        return np.clip(a, -self.action_limit, self.action_limit)

    def update_from_episode(self, total_elig, dopamine, eta):
        self.w += eta * dopamine * total_elig
        np.clip(self.w, self.w_min, self.w_max, out=self.w)

    def apply_update(self, delta, eta):
        """Generic weight commit: delta is any already-accumulated
        (dopamine * eligibility)-shaped signal -- a single episode's
        (update_from_episode) or a batch's running sum/mean."""
        self.w += eta * delta
        np.clip(self.w, self.w_min, self.w_max, out=self.w)


class RunningBaseline:
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.value = 0.0

    def update(self, x):
        self.value += self.alpha * (x - self.value)
