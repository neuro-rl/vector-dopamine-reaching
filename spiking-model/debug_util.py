"""Spike debug recording -- NPZ + rate/raster PDFs per population,
adapted for this project's LIFActor (pure numpy, no NEST) instead of
real spike_recorder objects. NPZ format:
{label}_times/{label}_senders/labels/n_bins. PDF conventions include
an adaptive bin-width floor to avoid a matplotlib/freetype crash at
very narrow time spans, and rate normalization by Hz per neuron that
actually fired, not per neuron in the population.

This network has no separate cortex/critic/DA population -- "population"
here means each joint's D1 group (pref==+1) and D2 group (pref==-1), the
real structure LIFActor has. Use via SpikeRecorder, passed as
run_episode's spike_recorder= argument (train_continuous.py); every
existing caller that omits it is completely unaffected.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class SpikeRecorder:
    """Accumulates one episode's spikes, one control step at a time, from
    LIFActor.simulate_window(..., record_spikes=True)'s 4th return value
    (fired_bins, shape (T, n_links, M)). Senders are a flat, stable
    per-(joint, D1/D2-group, within-group index) id -- not a NEST GID,
    just something unique and sortable for the raster y-axis."""

    def __init__(self, pref, dt_ms, step_ms):
        self.pref = pref  # (n_links, M)
        self.dt_ms = dt_ms
        self.step_ms = step_ms
        self.n_links, self.M = pref.shape
        self._times = {}   # label -> list of float ms
        self._senders = {}  # label -> list of int
        for l in range(self.n_links):
            for pop in ("d1", "d2"):
                self._times[f"joint{l}_{pop}"] = []
                self._senders[f"joint{l}_{pop}"] = []

    def record_step(self, step_idx, fired_bins):
        """fired_bins: (T, n_links, M) bool, from one control step's
        simulate_window call."""
        T = fired_bins.shape[0]
        step_t0 = step_idx * self.step_ms
        for l in range(self.n_links):
            d1_idx = np.where(self.pref[l] > 0)[0]
            d2_idx = np.where(self.pref[l] <= 0)[0]
            for pop, idx in (("d1", d1_idx), ("d2", d2_idx)):
                if len(idx) == 0:
                    continue
                t_bins, n_idx = np.nonzero(fired_bins[:, l, idx])
                if len(t_bins) == 0:
                    continue
                label = f"joint{l}_{pop}"
                self._times[label].extend((step_t0 + t_bins * self.dt_ms).tolist())
                self._senders[label].extend(idx[n_idx].tolist())

    def save(self, output_folder, episode, n_bins=50):
        """Writes <output_folder>/ep{episode}_spikes.npz plus a raster and
        a rate PDF covering every joint's D1/D2 populations. Returns the
        NPZ path."""
        os.makedirs(output_folder, exist_ok=True)
        labels = sorted(self._times.keys())
        data = {}
        for label in labels:
            data[f"{label}_times"] = np.asarray(self._times[label], dtype=np.float32)
            data[f"{label}_senders"] = np.asarray(self._senders[label], dtype=np.int64)
        npz_path = os.path.join(output_folder, f"ep{episode}_spikes.npz")
        np.savez_compressed(npz_path, labels=np.array(labels), n_bins=n_bins, **data)
        print(f"[OK] Spike data saved to: {npz_path}")

        label_map = {l: l.replace("joint", "Joint ").replace("_d1", " D1").replace("_d2", " D2")
                     for l in labels}
        plot_spike_raster_pdf(npz_path, os.path.join(output_folder, f"ep{episode}_raster.pdf"),
                               label_map=label_map, subtitle=f"Episode {episode}: spike raster")
        plot_spike_bins_only_pdf(npz_path, os.path.join(output_folder, f"ep{episode}_rates.pdf"),
                                  populations=label_map, subtitle=f"Episode {episode}: firing rate")
        return npz_path


def load_spike_data(path):
    data = np.load(path, allow_pickle=True)
    labels = list(data["labels"])
    n_bins = int(data["n_bins"])
    events = {label: (data[f"{label}_times"], data[f"{label}_senders"]) for label in labels}
    return events, n_bins


def plot_spike_raster_pdf(spike_data_file, output_pdf, populations=None, label_map=None,
                            time_window=None, subtitle=None, base_width=10.0, row_height=1.2):
    all_events, _ = load_spike_data(spike_data_file)
    if populations is not None:
        all_events = {k: v for k, v in all_events.items() if k in populations}
    n_rows = len(all_events)
    if n_rows == 0:
        print("[WARN] No matching populations found.")
        return

    fig, axes = plt.subplots(n_rows, 1, figsize=(base_width, row_height * n_rows),
                               sharex=True, constrained_layout=True)
    if n_rows == 1:
        axes = [axes]

    for ax, (tech_name, (times, senders)) in zip(axes, all_events.items()):
        if time_window is not None:
            t0, t1 = time_window
            mask = (times >= t0) & (times <= t1)
            times, senders = times[mask], senders[mask]
        if len(times) > 0:
            ax.plot(times, senders, ".", markersize=2)
        else:
            ax.text(0.5, 0.5, "No spikes", transform=ax.transAxes, ha="center", va="center")
        display_label = label_map[tech_name] if label_map and tech_name in label_map else tech_name
        ax.set_ylabel(display_label, rotation=0, labelpad=40)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("Time (ms)")
    if subtitle:
        fig.suptitle(subtitle, y=1.02)
    plt.savefig(output_pdf)
    plt.close(fig)
    print(f"[OK] Raster PDF saved to: {output_pdf}")


def plot_spike_bins_only_pdf(spike_data_file, output_pdf, populations=None, subtitle=None,
                               base_width=12.0):
    all_events, n_bins = load_spike_data(spike_data_file)
    selected = (list(all_events.items()) if populations is None
                else [(k, all_events[k]) for k in populations if k in all_events])
    n_recorders = len(selected)
    if n_recorders == 0:
        print("[WARN] No matching populations found.")
        return

    fig, axes = plt.subplots(n_recorders, 1, figsize=(base_width, 1.1 * n_recorders + 1.5),
                               sharex=True)
    if n_recorders == 1:
        axes = [axes]
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    valid_times = [t for (_, (t, _)) in selected if len(t) > 0]
    if len(valid_times) == 0:
        min_t, max_t = 0.0, 1.0
    else:
        all_times = np.hstack(valid_times)
        min_t, max_t = float(all_times.min()), float(all_times.max())
        if max_t == min_t:
            max_t = min_t + 1.0

    # Adaptive bin width floor (ported bug fix, upstream): a
    # fixed bin COUNT can shrink bins to near-zero width on a narrow
    # window, producing a Hz axis so extreme it crashes matplotlib's
    # freetype text renderer. Floor the bin width instead.
    MIN_BIN_WIDTH_MS = 5.0
    span_ms = max(max_t - min_t, 1e-9)
    effective_n_bins = max(1, min(n_bins, int(span_ms / MIN_BIN_WIDTH_MS)))
    bins = np.linspace(min_t, max_t, effective_n_bins + 1)
    bin_width_ms = bins[1] - bins[0]
    bin_width_s = bin_width_ms / 1000.0

    for i, ax in enumerate(axes):
        key, (times, senders) = selected[i]
        color = color_cycle[i % len(color_cycle)]
        label = key if populations is None else populations.get(key, key)
        if len(times) == 0:
            ax.text(0.5, 0.5, f"{label}: no spikes", ha="center", va="center")
            ax.set_yticks([])
            continue
        counts, _ = np.histogram(times, bins=bins)
        n_neurons = len(np.unique(senders))
        rates_hz = counts / (n_neurons * bin_width_s)
        ax.bar(bins[:-1], rates_hz, width=bin_width_ms, align="edge", color=color, alpha=0.8,
               edgecolor="black", linewidth=0.5)
        ax.set_ylabel(f"{label}\n(Hz)", rotation=0, labelpad=35, ha="center")

    axes[-1].set_xlabel("Time (ms)")
    if subtitle:
        fig.suptitle(subtitle)
    plt.tight_layout()
    plt.savefig(output_pdf)
    plt.close(fig)
    print(f"[OK] Spike-bin PDF (Hz per neuron) saved to: {output_pdf}")
