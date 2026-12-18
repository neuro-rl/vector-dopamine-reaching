"""Episode video with spikes shown as separate boxes next to the arm
(a sliding-window raster "box" per population, laid out via gridspec
beside the main view), for this project's abstract 2D
planar arm (arm.py) and LIFActor's actual populations (each joint's D1
and D2 group, color-coded in one box per joint, not a separate cortex/
critic/DA view since none of those exist in this network).

Deliberately a fresh, bespoke rollout loop (not train_continuous.
run_episode): video rendering needs per-step access to the arm pose AND
the raw spike train to keep a sliding window, and it must NOT update any
weights (a frozen/execution-only pass), which run_episode always does.
Reuses LIFActor.simulate_window(..., record_spikes=True) and .decode()
directly, same as run_episode does internally, just without the
apply_update call.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lif_actor import encode_input_spikes
from env import PlanarReacherEnv
from train_continuous import features, STEP_MS


def _draw_arm_panel(ax, arm, q, target, trail):
    xs, ys = arm._joint_positions(q)
    xs, ys = np.concatenate([[0.0], xs]), np.concatenate([[0.0], ys])
    ax.plot(xs, ys, "o-", color="tab:blue", linewidth=2, markersize=5)
    ax.plot(*target, "*", color="tab:red", markersize=14)
    circ = plt.Circle(target, arm.success_radius, color="tab:red", fill=False, linestyle="--")
    ax.add_patch(circ)
    if len(trail) > 1:
        tx, ty = zip(*trail)
        ax.plot(tx, ty, "-", color="tab:blue", alpha=0.3, linewidth=1)
    r = arm.max_reach * 1.1
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal")
    ax.set_title("Arm")


def _draw_spike_box(ax, times, links, is_d1, now_ms, window_ms, joint_idx):
    mask = (links == joint_idx) & (times >= now_ms - window_ms)
    t, d1 = times[mask], is_d1[mask]
    ax.scatter(t[d1], np.zeros(d1.sum()) + 0.6, s=4, color="tab:blue")
    ax.scatter(t[~d1], np.zeros((~d1).sum()) + 0.3, s=4, color="tab:red")
    ax.set_xlim(now_ms - window_ms, now_ms)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.3, 0.6], ["D2", "D1"])
    ax.set_title(f"Joint {joint_idx}", fontsize=9)
    ax.tick_params(labelsize=7)


def render_spike_video(actor, n_links, seed, out_dir, label, n_episodes=3, window_ms=200,
                        fps=20, rate_mid=0.05, rate_gain=0.4, success_radius=0.05,
                        max_steps=40):
    """Frozen (no weight update) rollout of `actor`, rendering each
    control step as one frame: the arm panel plus one spike-raster box
    per joint, color-coded D1 (blue) / D2 (red). Stitches to
    '<out_dir>/<label>.mp4'. Returns (mp4_path, [(final_dist, success), ...])."""
    out_dir = Path(out_dir)
    frame_dir = out_dir / f"frames_{label}"
    frame_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng, success_radius=success_radius, max_steps=max_steps)

    all_times, all_links, all_is_d1 = [], [], []
    results = []
    frame_i = 0
    for ep in range(n_episodes):
        q, target = env.reset()
        trail = [tuple(env.arm.forward_kinematics(q))]
        success = False
        for step_idx in range(env.max_steps):
            phi = features(q, target)
            input_spikes = encode_input_spikes(phi, actor.rng, actor.T, actor.dt, rate_mid, rate_gain)
            counts, _, _, fired_bins = actor.simulate_window(input_spikes, record_spikes=True)
            action = actor.decode(counts)
            (q, target), r, done, success, info = env.step(action)
            trail.append(tuple(env.arm.forward_kinematics(q)))

            now_ms = (ep * max_steps + step_idx) * STEP_MS
            t_bins, links, neurons = np.nonzero(fired_bins)
            all_times.append(now_ms + t_bins * actor.dt)
            all_links.append(links)
            all_is_d1.append(actor.pref[links, neurons] > 0)

            times_arr = np.concatenate(all_times) if all_times else np.array([])
            links_arr = np.concatenate(all_links) if all_links else np.array([])
            is_d1_arr = np.concatenate(all_is_d1) if all_is_d1 else np.array([], dtype=bool)

            fig = plt.figure(figsize=(10, 2.2 * max(n_links, 1)))
            gs = fig.add_gridspec(n_links, 2, width_ratios=[2.2, 1])
            ax_arm = fig.add_subplot(gs[:, 0])
            _draw_arm_panel(ax_arm, env.arm, q, target, trail)
            for j in range(n_links):
                ax_box = fig.add_subplot(gs[j, 1])
                _draw_spike_box(ax_box, times_arr, links_arr, is_d1_arr, now_ms + STEP_MS,
                                 window_ms, j)
            fig.suptitle(f"episode {ep} step {step_idx} d={info['d_now']:.3f}")
            fig.tight_layout()
            fig.savefig(frame_dir / f"f{frame_i:06d}.png", dpi=100)
            plt.close(fig)
            frame_i += 1
            if done:
                break
        results.append((info["d_now"], success))

    out_mp4 = out_dir / f"{label}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-pattern_type", "glob",
        "-i", str(frame_dir / "f*.png"), "-pix_fmt", "yuv420p", str(out_mp4),
    ], check=True, capture_output=True)
    shutil.rmtree(frame_dir)
    return out_mp4, results
