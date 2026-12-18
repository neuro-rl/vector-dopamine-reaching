"""Real NEST spiking actor -- per-joint D1/D2 populations with
stdp_dopamine_synapse + volume_transmitter, same proven pattern as the
production model (model/dopamine.py's dopsyn/adopsyn/start_reward_per_
channel), built fresh and independently here (new parameters, no shared
code, no shared trained result) so there is no overlap with that
already-submitted paper. This is the GATE build: n_links=2 only, not yet
the full joint-count sweep -- see experiments/nest_gate.py.

Per joint k: one D1 population (dopsyn synapses, potentiates on +dopamine)
and one D2 population (adopsyn synapses, potentiates on -dopamine, same
shared volume_transmitter as D1 -- the sign split lives in the synapse
model's own A_plus/A_minus, exactly like the production model, NOT in a
per-neuron attribute the way the numpy LIFActor's `pref` works). Each
joint has its OWN DA population + volume_transmitter + pos/neg reward
generators, so d_k is delivered independently per joint (the per-channel
pattern, model/dopamine.py's start_reward_per_channel).

Input: n_input Poisson-rate-encoded features, relayed through parrot
neurons once, shared (fed identically) to every joint's D1 and D2
populations -- same convention as the numpy actor's single shared input
spike train reaching every joint's own weight block.
"""
import numpy as np
import nest


def encode_rates_hz(phi, rate_mid=0.05, rate_gain=0.4, scale=200.0):
    """phi -> non-negative Hz rates for the input Poisson generators.
    Same offset-to-stay-non-negative convention as the numpy actor's
    encode_input_spikes, just in real Hz instead of a per-bin probability."""
    rate01 = np.clip(rate_mid + rate_gain * phi, 0.0, None)
    return rate01 * scale


class NestSpikingActor:
    def __init__(self, n_links, n_input, seed, m_d1=5, m_d2=5, n_da=5,
                 tau_m=10.0, V_th=-55.0, V_reset=-70.0, t_ref=2.0, C_m=250.0,
                 da_tau_m=10.0, da_V_th=-55.0, da_V_reset=-70.0, da_t_ref=2.0,
                 da_C_m=250.0, da_I_e=0.0, tonic_rate_hz=200.0,
                 dopsyn_a_plus=0.02, dopsyn_a_minus=0.0, adopsyn_a_plus=0.0,
                 adopsyn_a_minus=0.02, tau_plus=20.0, tau_c=200.0,
                 tau_c_adopsyn=200.0, tau_n=20.0, wmin=0.0, wmax=500.0,
                 w_init=50.0, b_init=0.0, decode_gain=1.0, action_limit=1.0,
                 reward_scale=400.0, da_reward_weight=600.0,
                 da_tonic_weight=150.0, resolution=0.1):
        nest.set_verbosity("M_WARNING")
        nest.ResetKernel()
        nest.SetKernelStatus({"resolution": resolution, "rng_seed": seed,
                                "print_time": False})
        self.n_links = n_links
        self.n_input = n_input
        self.m_d1, self.m_d2, self.n_da = m_d1, m_d2, n_da
        self.decode_gain = decode_gain
        self.action_limit = action_limit
        self.reward_scale = reward_scale
        self.wmin, self.wmax = wmin, wmax

        neuron_params = dict(tau_m=tau_m, V_th=V_th, V_reset=V_reset,
                              t_ref=t_ref, C_m=C_m)
        da_params = dict(tau_m=da_tau_m, V_th=da_V_th, V_reset=da_V_reset,
                          t_ref=da_t_ref, C_m=da_C_m, I_e=da_I_e)

        # ---- shared input: Poisson generators -> parrot relay ----
        self.input_pg = nest.Create("poisson_generator", n_input)
        self.input_parrots = nest.Create("parrot_neuron", n_input)
        nest.Connect(self.input_pg, self.input_parrots, "one_to_one")

        _b_init = b_init

        self.d1_pops, self.d2_pops = [], []
        self.da_pops, self.vts = [], []
        self.pos_pg, self.neg_pg = [], []
        self.d1_recs, self.d2_recs, self.da_recs = [], [], []

        for k in range(n_links):
            vt = nest.Create("volume_transmitter", 1)
            nest.CopyModel("stdp_dopamine_synapse", f"dopsyn_j{k}", {
                "volume_transmitter": vt, "A_plus": dopsyn_a_plus,
                "A_minus": dopsyn_a_minus, "tau_plus": tau_plus,
                "Wmin": wmin, "Wmax": wmax, "tau_n": tau_n, "tau_c": tau_c,
                "b": _b_init,
            })
            nest.CopyModel("stdp_dopamine_synapse", f"adopsyn_j{k}", {
                "volume_transmitter": vt, "A_plus": adopsyn_a_plus,
                "A_minus": adopsyn_a_minus, "tau_plus": tau_plus,
                "Wmin": wmin, "Wmax": wmax, "tau_n": tau_n, "tau_c": tau_c_adopsyn,
                "b": _b_init,
            })

            d1 = nest.Create("iaf_psc_alpha", m_d1, neuron_params)
            d2 = nest.Create("iaf_psc_alpha", m_d2, neuron_params)
            # Per-connection randomized init (not a single uniform value):
            # D1 and D2 start with identical params/input otherwise, so a
            # shared scalar weight makes them perfect mirrors and decode()
            # is 0 by construction forever, not just at init. Matches the
            # numpy actor's own per-neuron rng.normal weight init.
            #
            # An exact-zero-mean-bias variant (D1/D2 weights drawn so each
            # group's OWN sum is exactly m_d1/m_d2 * w_init, not just equal
            # in expectation) was tried here and tested on the SO-101
            # kinematic demo (so101-kinematic bug investigation)
            # as the one principled fix for that task's joint-limit
            # saturation. It did not help -- all 3 joints still saturated
            # to their hard limits from episode 0 even with exact balance
            # confirmed at construction, so the mechanism there is not
            # initial D1/D2 weight imbalance. Reverted rather than kept,
            # since it did not earn adoption and this constructor is shared
            # with the already-locked 2-joint GATE/paper result.
            w_dist = nest.random.normal(mean=w_init, std=max(w_init * 0.2, 1e-6))
            nest.Connect(self.input_parrots, d1, "all_to_all",
                         {"synapse_model": f"dopsyn_j{k}",
                          "weight": w_dist, "delay": 1.0})
            nest.Connect(self.input_parrots, d2, "all_to_all",
                         {"synapse_model": f"adopsyn_j{k}",
                          "weight": w_dist, "delay": 1.0})

            # da_tonic_weight/da_reward_weight raised from 1.0/120.0: measured
            # empirically that the old values never crossed threshold (0Hz
            # DA output even under tonic drive alone) -- dopamine never
            # reached the volume_transmitter at all.
            da_pop = nest.Create("iaf_psc_alpha", n_da, da_params)
            tonic = nest.Create("poisson_generator", 1, {"rate": tonic_rate_hz})
            pos_pg = nest.Create("poisson_generator", 1, {"rate": 0.0})
            neg_pg = nest.Create("poisson_generator", 1, {"rate": 0.0})
            nest.Connect(tonic, da_pop, "all_to_all", {"weight": da_tonic_weight})
            nest.Connect(pos_pg, da_pop, "all_to_all", {"weight": da_reward_weight})
            nest.Connect(neg_pg, da_pop, "all_to_all", {"weight": -da_reward_weight})
            nest.Connect(da_pop, vt, syn_spec={"weight": 1.0})

            d1_rec = nest.Create("spike_recorder")
            d2_rec = nest.Create("spike_recorder")
            da_rec = nest.Create("spike_recorder")
            nest.Connect(d1, d1_rec)
            nest.Connect(d2, d2_rec)
            nest.Connect(da_pop, da_rec)

            self.d1_pops.append(d1); self.d2_pops.append(d2)
            self.da_pops.append(da_pop); self.vts.append(vt)
            self.pos_pg.append(pos_pg); self.neg_pg.append(neg_pg)
            self.d1_recs.append(d1_rec); self.d2_recs.append(d2_rec)
            self.da_recs.append(da_rec)

        self._clip_initial_weights()

        self._last_d1_n = [0] * n_links
        self._last_d2_n = [0] * n_links
        # Homeostatic target: each neuron's OWN total incoming synaptic
        # weight at construction time (per-neuron, not a population
        # average), so renormalize_weights() can hold it there later.
        self._homeo_target_sum = self._per_target_weight_sums()

    def _clip_initial_weights(self):
        """nest.random.normal draws passed straight into nest.Connect are
        not clipped to the synapse model's own Wmin/Wmax by NEST itself --
        a w_init/std combination whose tail reaches past Wmax (e.g.
        w_init=250, std=50, Wmax=200) silently starts some connections
        out of bounds. Checked and clipped once here, right after
        construction, so every run starts legal regardless of the grid
        row's w_init."""
        n_clipped = 0
        for k in range(self.n_links):
            for model in (f"dopsyn_j{k}", f"adopsyn_j{k}"):
                conns = nest.GetConnections(synapse_model=model)
                w = np.asarray(conns.get("weight"), dtype=float)
                out_of_bounds = (w < self.wmin) | (w > self.wmax)
                if out_of_bounds.any():
                    n_clipped += int(out_of_bounds.sum())
                    w = np.clip(w, self.wmin, self.wmax)
                    conns.set(weight=[float(x) for x in w])
                w_after = np.asarray(conns.get("weight"), dtype=float)
                assert (w_after >= self.wmin).all() and (w_after <= self.wmax).all(), \
                    f"{model}: initial weights still out of [{self.wmin}, {self.wmax}] after clipping"
        if n_clipped:
            print(f"[NestSpikingActor] clipped {n_clipped} initial weight(s) "
                  f"to [{self.wmin}, {self.wmax}]")

    def _per_target_weight_sums(self):
        sums = {}
        for k in range(self.n_links):
            for model in (f"dopsyn_j{k}", f"adopsyn_j{k}"):
                conns = nest.GetConnections(synapse_model=model)
                w = np.asarray(conns.get("weight"), dtype=float)
                tgt = np.asarray(conns.get("target"))
                sums[model] = {int(t): float(w[tgt == t].sum()) for t in np.unique(tgt)}
        return sums

    def set_input_rates(self, rates_hz):
        for i, r in enumerate(rates_hz):
            self.input_pg[i].rate = float(r)

    def run_window(self, duration_ms):
        with nest.RunManager():
            nest.Run(duration_ms)

    def mark_window_start(self):
        """Snapshots each joint's D1/D2 cumulative spike count -- call
        immediately before run_window(ACTIVATE_MS) so the following
        decode() counts only that activation window's spikes. Previously
        decode() re-snapshotted itself on every call, so a decode() that
        followed the PREVIOUS step's reward+settle windows (not reset in
        between) silently counted those windows' spikes too -- including
        the reward-delivery window, when dopamine is actively driving a
        D1/D2 firing asymmetry that has nothing to do with the next
        action."""
        for k in range(self.n_links):
            self._last_d1_n[k] = int(self.d1_recs[k].n_events)
            self._last_d2_n[k] = int(self.d2_recs[k].n_events)

    def decode(self):
        """Spike counts accumulated since the last mark_window_start()
        call (NEST's own cumulative n_events, diffed against that
        snapshot), population-vector style: action_k = decode_gain *
        (d1_count - d2_count) / (m_d1+m_d2). Does not itself move the
        snapshot forward -- call mark_window_start() again before the
        next activation window."""
        action = np.empty(self.n_links)
        for k in range(self.n_links):
            n1 = int(self.d1_recs[k].n_events)
            n2 = int(self.d2_recs[k].n_events)
            d1_new, d2_new = n1 - self._last_d1_n[k], n2 - self._last_d2_n[k]
            action[k] = self.decode_gain * (d1_new - d2_new) / (self.m_d1 + self.m_d2)
        return np.clip(action, -self.action_limit, self.action_limit)

    def deliver_dopamine(self, d_k):
        """Per-joint signed dopamine, same convention as model/dopamine.py's
        start_reward_per_channel: positive d_k drives that joint's pos_pg,
        negative drives neg_pg, magnitude scaled to a Hz rate."""
        for k in range(self.n_links):
            if d_k[k] >= 0:
                self.pos_pg[k][0].rate = float(np.clip(d_k[k] * self.reward_scale, 0.0, 1000.0))
                self.neg_pg[k][0].rate = 0.0
            else:
                self.neg_pg[k][0].rate = float(np.clip(-d_k[k] * self.reward_scale, 0.0, 1000.0))
                self.pos_pg[k][0].rate = 0.0

    def stop_dopamine(self):
        for k in range(self.n_links):
            self.pos_pg[k][0].rate = 0.0
            self.neg_pg[k][0].rate = 0.0

    def mean_n(self, synapse_model):
        """Mean dopamine trace 'n' across a synapse model's connections --
        the measured quantity an EMA baseline tracker recenters b against."""
        conns = nest.GetConnections(synapse_model=synapse_model)
        if len(conns) == 0:
            return 0.0
        return float(np.mean(nest.GetStatus(conns, "n")))

    def update_baseline_ema(self, alpha=0.1):
        """Independent, from-scratch EMA baseline tracker for each joint's
        dopsyn/adopsyn `b` (CommonSynapseProperty, shared by nest.SetDefaults
        across all of that model's connections) -- same general idea used in
        several of this project's other papers (plain unweighted mean(n),
        no eligibility weighting, deliberately simple for this bounded
        test): track the trace this circuit is ACTUALLY producing and
        recenter b toward it, instead of leaving b at one static guess that
        the realized n distribution may sit entirely on one side of."""
        if not hasattr(self, "_b_ema"):
            self._b_ema = {}
        for k in range(self.n_links):
            for model in (f"dopsyn_j{k}", f"adopsyn_j{k}"):
                n_val = self.mean_n(model)
                prev = self._b_ema.get(model, n_val)
                b = (1.0 - alpha) * prev + alpha * n_val
                self._b_ema[model] = b
                nest.SetDefaults(model, {"b": float(b)})

    def freeze_plasticity(self):
        """Sets A_plus=A_minus=0 on every dopsyn_j{k}/adopsyn_j{k}
        synapse model, so no further weight change can happen regardless
        of spikes or dopamine -- a true frozen/execution-only rollout
        (the rate policy's own "no further learning" convention).
        Unlike that policy, there is no separate apply_update call to
        simply skip here: NEST's stdp_dopamine_synapse updates weights
        automatically inside nest.Run itself, in response to spikes, so
        the synapse model's own learning-rate parameters have to be
        zeroed to stop it."""
        for k in range(self.n_links):
            for model in (f"dopsyn_j{k}", f"adopsyn_j{k}"):
                nest.SetDefaults(model, {"A_plus": 0.0, "A_minus": 0.0})

    def renormalize_weights(self):
        """Homeostatic divisive renormalization, call once per episode
        after STDP has run. Rescales each neuron's incoming weights so
        its TOTAL synaptic drive matches its own value at construction
        time (self._homeo_target_sum), then clips back to [Wmin,Wmax].
        This preserves the relative, informative pattern STDP imprints
        (which inputs end up up/down-weighted) while preventing a
        neuron's total input drive from drifting unbounded toward
        saturation -- the mechanism behind the SO-101 training bug: once
        every synapse onto a neuron sits near Wmax, that neuron fires at
        a near-constant rate regardless of its actual input, so the
        joint's action stops depending on state at all."""
        for k in range(self.n_links):
            for model in (f"dopsyn_j{k}", f"adopsyn_j{k}"):
                conns = nest.GetConnections(synapse_model=model)
                w = np.asarray(conns.get("weight"), dtype=float)
                tgt = np.asarray(conns.get("target"))
                targets = self._homeo_target_sum[model]
                for t, target_sum in targets.items():
                    mask = tgt == t
                    s = w[mask].sum()
                    if s > 1e-9:
                        w[mask] = np.clip(w[mask] * (target_sum / s), self.wmin, self.wmax)
                conns.set(weight=[float(x) for x in w])

    def mean_weights(self):
        """Diagnostic: mean dopsyn/adopsyn weight per joint, to confirm
        plasticity is actually moving weights during a gate check."""
        out = []
        for k in range(self.n_links):
            w1 = nest.GetConnections(synapse_model=f"dopsyn_j{k}").get("weight")
            w2 = nest.GetConnections(synapse_model=f"adopsyn_j{k}").get("weight")
            out.append((np.mean(w1), np.mean(w2)))
        return out

    def mean_firing_rates(self):
        """Diagnostic: mean firing rate (Hz, per neuron) of every D1, D2,
        and DA population, one triple per joint, using each spike_recorder's
        cumulative n_events over the kernel's total elapsed biological time
        (ms) -- recorders are never reset, so this is the lifetime-average
        rate, not a per-episode or per-window one. Useful for spotting the
        all-or-nothing regimes this project's SO-101 debugging ran into:
        a population stuck near 0 Hz (never crosses threshold) or pinned
        near the refractory ceiling (fires on every input bin regardless
        of state), either of which guts state-sensitivity."""
        t_s = nest.GetKernelStatus("biological_time") / 1000.0
        if t_s <= 0:
            return [(0.0, 0.0, 0.0)] * self.n_links
        out = []
        for k in range(self.n_links):
            d1_hz = self.d1_recs[k].n_events / (self.m_d1 * t_s)
            d2_hz = self.d2_recs[k].n_events / (self.m_d2 * t_s)
            da_hz = self.da_recs[k].n_events / (self.n_da * t_s)
            out.append((d1_hz, d2_hz, da_hz))
        return out

    def spike_events(self):
        """Raw spike events recorded so far on every population's
        recorder (D1, D2, and DA, per joint) -- NEST accumulates these
        for the recorder's whole lifetime, not reset per control step or
        per episode, so a caller wanting a sliding window (e.g. a video)
        filters by time itself. Returns {pop_name: (times_ms, senders)}."""
        out = {}
        for k in range(self.n_links):
            for name, rec in ((f"d1_j{k}", self.d1_recs[k]),
                               (f"d2_j{k}", self.d2_recs[k]),
                               (f"da_j{k}", self.da_recs[k])):
                ev = rec.get("events")
                out[name] = (np.asarray(ev["times"]), np.asarray(ev["senders"]))
        return out

    def get_weights(self):
        """Full per-connection weight snapshot (one array per dopsyn_j{k}/
        adopsyn_j{k} synapse model, in nest.GetConnections' own creation
        order) plus the EMA baseline state -- enough to exactly restore
        this actor's learned state via set_weights() on a freshly built
        actor with the SAME n_links/m_d1/m_d2/n_input (same Connect calls
        in the same order, so the order matches; only the values, drawn
        from w_dist at construction time, differ until overwritten)."""
        out = {}
        for k in range(self.n_links):
            for model in (f"dopsyn_j{k}", f"adopsyn_j{k}"):
                conns = nest.GetConnections(synapse_model=model)
                out[model] = np.asarray(conns.get("weight"), dtype=float)
        out["_b_ema"] = dict(getattr(self, "_b_ema", {}))
        return out

    def set_weights(self, weights):
        """Inverse of get_weights(). Overwrites every dopsyn_j{k}/
        adopsyn_j{k} connection's weight in place and restores the EMA
        baseline b for each synapse model (both the tracker's own state
        and the live nest.SetDefaults value), so training can resume, or
        a frozen rollout can run, exactly where get_weights() left off."""
        for k in range(self.n_links):
            for model in (f"dopsyn_j{k}", f"adopsyn_j{k}"):
                conns = nest.GetConnections(synapse_model=model)
                conns.set(weight=[float(w) for w in weights[model]])
        self._b_ema = dict(weights.get("_b_ema", {}))
        for model, b in self._b_ema.items():
            nest.SetDefaults(model, {"b": float(b)})
