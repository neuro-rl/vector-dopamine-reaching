"""Demo video: the real SO-101 arm/hand (rendered via pybullet_render.
py's KinematicPuppetRenderer, no physics, pose set directly from a
frozen NEST rollout's q) reaching a given target, with real NEST spikes
(D1 blue / D2 red / DA orange, per joint, sliding-window raster) shown
alongside -- adapted from spiking-model/spike_video.py's box-per-joint
layout, with the abstract 2D arm panel swapped for the real PyBullet
render and the numpy LIFActor's recorded fired_bins swapped for NEST's
own spike_recorder events (actor.spike_events()), plus a DA row this
project's earlier numpy toy never had a real population for at all.

Frozen = actor.freeze_plasticity() (A_plus=A_minus=0 on every dopsyn/
adopsyn model), not "no apply_update call": NEST's stdp_dopamine_synapse
updates weights automatically inside nest.Run itself, so there is no
separate update step to simply skip the way the numpy actor's
update_from_episode is skipped elsewhere in this project.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from PIL import Image

from env_so101_kinematic import SO101KinematicReacherEnv
from experiments.nest_gate import features
from credit import joint_error_direction
from nest_actor import encode_rates_hz
from pybullet_render import KinematicPuppetRenderer

ACTIVATE_MS = 50.0
REWARD_MS = 20.0
SETTLE_MS = 5.0
STEP_MS = ACTIVATE_MS + REWARD_MS + SETTLE_MS


def _draw_spike_panel(fig, axes, events, n_links, now_ms, window_ms):
    for k, ax in enumerate(axes):
        ax.clear()
        t_d1, _ = events[f"d1_j{k}"]
        t_d2, _ = events[f"d2_j{k}"]
        t_da, _ = events[f"da_j{k}"]
        for t, y, color in ((t_d1, 0.82, "tab:blue"), (t_d2, 0.5, "tab:red"),
                            (t_da, 0.18, "tab:orange")):
            m = t >= now_ms - window_ms
            ax.scatter(t[m], np.full(m.sum(), y), s=5, color=color)
        ax.set_xlim(now_ms - window_ms, now_ms)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.18, 0.5, 0.82], ["DA", "D2", "D1"], fontsize=7)
        ax.set_title(f"Joint {k}", fontsize=9)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("time (ms)", fontsize=8)
    fig.tight_layout()


def render_nest_so101_video(actor, out_dir, label, target=None, n_episodes=2, window_ms=600,
                              fps=12, max_steps=100, q_step=0.08, success_radius=0.015,
                              reward_scale=400.0, credit_variant="vector", seed=0):
    """Frozen rollout (actor.freeze_plasticity() already called by the
    caller -- not done here, so a caller can choose to keep learning on
    if it wants) of `actor` on SO101KinematicReacherEnv(target=target),
    rendering one composite frame per control step: PyBullet's real
    SO-101 pose (left) + a sliding spike raster, D1/D2/DA per joint
    (right). Stitches to '<out_dir>/<label>.mp4'. Returns
    (mp4_path, [(final_dist, success), ...])."""
    out_dir = Path(out_dir)
    frame_dir = out_dir / f"frames_{label}"
    frame_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    env = SO101KinematicReacherEnv(rng, max_steps=max_steps, q_step=q_step,
                                     success_radius=success_radius, target=target)
    renderer = KinematicPuppetRenderer(success_radius=success_radius)
    n_links = env.n_links

    fig, axes = plt.subplots(n_links, 1, figsize=(3.6, 1.15 * n_links), dpi=100)
    if n_links == 1:
        axes = [axes]
    canvas = fig.canvas

    results = []
    frame_i = 0
    now_ms = 0.0
    pb_path = frame_dir / "_pb.png"
    try:
        for ep in range(n_episodes):
            q, target_now = env.reset()
            info = {"d_now": None}
            success = False
            for _ in range(max_steps):
                phi = features(q, target_now)
                actor.set_input_rates(encode_rates_hz(phi))
                actor.mark_window_start()
                actor.run_window(ACTIVATE_MS)
                now_ms += ACTIVATE_MS
                action = actor.decode()
                dvec = joint_error_direction(env.arm, q, target_now) if credit_variant == "vector" else None
                (q, target_now), r, done, success, info = env.step(action)
                d_k = dvec if credit_variant == "vector" else None
                if d_k is not None:
                    actor.deliver_dopamine(d_k)
                actor.run_window(REWARD_MS)
                now_ms += REWARD_MS
                actor.stop_dopamine()
                actor.run_window(SETTLE_MS)
                now_ms += SETTLE_MS

                renderer.set_pose(q, target_now)
                renderer.capture_frame(pb_path)
                pb_img = cv2.imread(str(pb_path))

                _draw_spike_panel(fig, axes, actor.spike_events(), n_links, now_ms, window_ms)
                canvas.draw()
                buf = np.asarray(canvas.buffer_rgba())
                spike_img = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
                spike_img = cv2.resize(spike_img, (spike_img.shape[1], pb_img.shape[0]))

                combined = np.hstack([pb_img, spike_img])
                cv2.imwrite(str(frame_dir / f"f{frame_i:06d}.png"), combined)
                frame_i += 1
                if done:
                    break
            results.append((info["d_now"], success))
    finally:
        renderer.close()
        plt.close(fig)
        if pb_path.exists():
            pb_path.unlink()

    out_mp4 = out_dir / f"{label}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-pattern_type", "glob",
        "-i", str(frame_dir / "f*.png"), "-pix_fmt", "yuv420p", str(out_mp4),
    ], check=True, capture_output=True)
    shutil.rmtree(frame_dir)
    return out_mp4, results


def _draw_arm_panel(ax, arm, q, target, trail):
    """Byte-identical in spirit to spiking-model/spike_video.py's own
    helper of the same name -- duplicated, not imported, same convention
    every small shared piece in this repo already follows."""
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


def render_nest_gate_video(actor, n_links, out_dir, label, n_episodes=4, window_ms=600,
                             fps=12, reward_scale=400.0, credit_variant="vector", seed=0):
    """Frozen rollout (actor.freeze_plasticity() already called by the
    caller) on the ABSTRACT PlanarReacherEnv -- the GATE/calibrate task
    this actor was actually trained on (n_links=2 in every checkpoint
    saved so far), not the real SO-101 geometry render_nest_so101_video
    renders. Composites a plain 2D arm panel (same drawing helper as
    spiking-model's own render_spike_video) with the same D1/D2/DA
    sliding-window raster render_nest_so101_video uses, side by side via
    gridspec -- no PyBullet/cv2 needed here, unlike the SO-101 renderer,
    since the abstract arm is just two line segments."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
    from env import PlanarReacherEnv
    from nest_gate import features, ACTIVATE_MS as GATE_ACTIVATE_MS, REWARD_MS as GATE_REWARD_MS, \
        SETTLE_MS as GATE_SETTLE_MS
    from credit import joint_error_direction
    from nest_actor import encode_rates_hz

    out_dir = Path(out_dir)
    frame_dir = out_dir / f"frames_{label}"
    frame_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    env = PlanarReacherEnv(n_links, rng=rng)

    fig = plt.figure(figsize=(8.5, 1.3 * max(n_links, 2)))
    gs = fig.add_gridspec(n_links, 2, width_ratios=[1.6, 1])
    ax_arm = fig.add_subplot(gs[:, 0])
    spike_axes = [fig.add_subplot(gs[k, 1]) for k in range(n_links)]
    canvas = fig.canvas

    results = []
    frame_i = 0
    now_ms = 0.0
    try:
        for ep in range(n_episodes):
            q, target = env.reset()
            trail = [tuple(env.arm.forward_kinematics(q))]
            info = {"d_now": None}
            success = False
            for _ in range(env.max_steps):
                phi = features(q, target)
                actor.set_input_rates(encode_rates_hz(phi))
                actor.mark_window_start()
                actor.run_window(GATE_ACTIVATE_MS)
                now_ms += GATE_ACTIVATE_MS
                action = actor.decode()
                dvec = joint_error_direction(env.arm, q, target) if credit_variant == "vector" else None
                (q, target), r, done, success, info = env.step(action)
                trail.append(tuple(env.arm.forward_kinematics(q)))
                if dvec is not None:
                    actor.deliver_dopamine(dvec)
                actor.run_window(GATE_REWARD_MS)
                now_ms += GATE_REWARD_MS
                actor.stop_dopamine()
                actor.run_window(GATE_SETTLE_MS)
                now_ms += GATE_SETTLE_MS

                ax_arm.clear()
                _draw_arm_panel(ax_arm, env.arm, q, target, trail)
                ax_arm.set_title(f"episode {ep} d={info['d_now']:.3f}")
                _draw_spike_panel(fig, spike_axes, actor.spike_events(), n_links, now_ms, window_ms)
                canvas.draw()
                buf = np.asarray(canvas.buffer_rgba())
                img = Image.fromarray(buf).convert("RGB")
                img.save(frame_dir / f"f{frame_i:06d}.png")
                frame_i += 1
                if done:
                    break
            results.append((info["d_now"], success))
    finally:
        plt.close(fig)

    out_mp4 = out_dir / f"{label}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-pattern_type", "glob",
        "-i", str(frame_dir / "f*.png"), "-pix_fmt", "yuv420p", str(out_mp4),
    ], check=True, capture_output=True)
    shutil.rmtree(frame_dir)
    return out_mp4, results
