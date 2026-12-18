"""Reload a saved checkpoint (checkpoints.py, written automatically by
fragility_sweep/so101_kinematic runs) and run a frozen evaluation and/or
render a demo video from it -- with NO retraining, no apply_update call
anywhere on this path. The spiking-model counterpart to rate-model's own
replay_checkpoint.py, same CLI shape.

    python replay_checkpoint.py runs/<run>/checkpoints/vector_n4_seed0.npz --eval
    python replay_checkpoint.py runs/<run>/checkpoints/vector_n4_seed0.npz --video out/

Same exact LIF hyperparameters as training (tau_m=20, V_th=0.3,
V_reset=0.0, dt=1, T=50, Table 2 in the paper) -- not stored in the
checkpoint itself (only topology/credit/seed are), since every run in
this repo uses train_continuous.py's own defaults unchanged.
"""
import argparse

import numpy as np

from checkpoints import load_checkpoint
from lif_actor import LIFActor, encode_input_spikes
from train_continuous import frozen_eval

# decode_gain=0.5 (not LIFActor's own class default of 1.0) matches
# train_continuous.train()'s own default -- missing it here was a real
# bug, found and fixed: it silently doubled every decoded
# action's magnitude relative to what the checkpoint was actually
# trained under, making every replayed eval look far worse than the
# checkpoint's real frozen performance (confirmed directly: one
# checkpoint read back as 3% success with decode_gain defaulted to 1.0,
# vs the correct 46.5% with decode_gain=0.5 explicit, identical weights).
LIF_KW = dict(tau_m=20.0, V_th=0.3, V_reset=0.0, dt=1.0, T=50, w_init_scale=0.1, decode_gain=0.5)
RATE_MID, RATE_GAIN = 0.05, 0.4


def _build_actor(n_links, n_input, m, rng):
    return LIFActor(n_links, n_input, m, rng, **LIF_KW)


def _frozen_eval_abstract(w, pref, n_links, m, n_episodes, seed):
    """Thin wrapper around train_continuous.frozen_eval (the same
    function s_exp1_fragility_sweep.py itself now uses) -- not a separate
    implementation, so the two never drift apart again."""
    rng = np.random.default_rng(seed)
    actor = _build_actor(n_links, 2 * n_links + 2, m, rng)
    actor.w, actor.pref = w, pref
    succ_pct, dist = frozen_eval(actor, n_links, n_episodes, seed)
    return succ_pct / 100.0, dist, actor


def _frozen_eval_so101(w, pref, m, n_episodes, seed):
    import sys
    sys.path.insert(0, "experiments")
    from so101_kinematic import N_LINKS, FEATURE_DIM, eval_actor
    rng = np.random.default_rng(seed)
    actor = _build_actor(N_LINKS, FEATURE_DIM, m, rng)
    actor.w, actor.pref = w, pref
    succ, dist = eval_actor(actor, seed=seed, max_steps=100, q_step=0.08,
                             success_radius=0.015, n_episodes=n_episodes)
    return succ, dist, actor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="path to a .npz checkpoint file")
    ap.add_argument("--eval", action="store_true", help="run a frozen evaluation")
    ap.add_argument("--n-eval-episodes", type=int, default=200)
    ap.add_argument("--video", type=str, default=None, help="directory to render a demo video into "
                     "(abstract-arm checkpoints only -- see note below for SO-101 ones)")
    ap.add_argument("--n-video-episodes", type=int, default=3)
    ap.add_argument("--eval-seed", type=int, default=None,
                     help="defaults to the checkpoint's own seed (meta['seed']), the same "
                          "seed frozen_eval used originally when the checkpoint was written -- "
                          "pass an explicit value here for an independent-seed evaluation")
    args = ap.parse_args()

    w, pref, meta = load_checkpoint(args.checkpoint)
    eval_seed = args.eval_seed if args.eval_seed is not None else meta["seed"]
    print(f"loaded checkpoint: {meta['kind']} variant={meta.get('variant', meta.get('credit_variant'))} "
          f"seed={meta['seed']}  (eval_seed={eval_seed}"
          f"{', override' if args.eval_seed is not None else ', checkpoint default'})")

    if meta["kind"] == "fragility_sweep":
        n_links, m = meta["n_links"], meta["m"]
        if args.eval or not args.video:
            succ, dist, actor = _frozen_eval_abstract(w, pref, n_links, m, args.n_eval_episodes, eval_seed)
            print(f"frozen eval ({args.n_eval_episodes} episodes): succ={succ:.3f} d={dist:.4f}")
        if args.video:
            from spike_video import render_spike_video
            rng = np.random.default_rng(eval_seed)
            actor = _build_actor(n_links, 2 * n_links + 2, m, rng)
            actor.w, actor.pref = w, pref
            label = f"{meta['variant']}_n{n_links}_seed{meta['seed']}_replay"
            mp4_path, results = render_spike_video(actor, n_links, eval_seed, args.video, label,
                                                     n_episodes=args.n_video_episodes)
            n_succ = sum(1 for _, s in results if s)
            print(f"video: {mp4_path} ({n_succ}/{len(results)} episodes reached the target)")

    elif meta["kind"] == "so101_kinematic_spiking":
        m = meta["m"]
        if args.eval or not args.video:
            succ, dist, actor = _frozen_eval_so101(w, pref, m, args.n_eval_episodes, eval_seed)
            print(f"frozen eval ({args.n_eval_episodes} episodes): succ={succ:.3f} d={dist:.4f}")
        if args.video:
            raise SystemExit(
                "--video is not supported for so101_kinematic_spiking checkpoints yet: "
                "spike_video.py's render_spike_video() is built for the abstract PlanarReacherEnv "
                "only, not the real SO-101 geometry (no PyBullet+spike-raster compositor exists "
                "here, unlike nest-model's spike_video.py). Use --eval for a frozen numeric check, "
                "or see nest-model/spike_video.py as the pattern to port if this is needed.")

    else:
        raise SystemExit(f"unknown checkpoint kind: {meta['kind']!r}")


if __name__ == "__main__":
    main()
