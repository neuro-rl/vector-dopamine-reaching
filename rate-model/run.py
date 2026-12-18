"""rate-model/run.py -- generic CLI entrypoint: load a config module
from configs/, apply any CLI overrides, dispatch to the matching
experiments/<kind>.py function, and write everything (stdout log +
JSON results, and a demo video where the config asks for one) into a
timestamped runs/<timestamp>_<config-name>[_smoke]/ directory. Config
files hold the hyperparameters; experiments/ holds the sweep logic;
run.py never hardcodes either.

Run from inside rate-model/ (so its own sibling modules -- train.py,
policy.py, credit.py, env*.py -- resolve as plain top-level imports,
same convention every experiments/*.py function module already relies
on):

    python run.py --config configs/rate_scaling.py
    python run.py --config configs/so101_kinematic.py --smoke
    python run.py --config configs/poisson_readout.py --n-episodes 300 --n-seeds 5

--smoke scales any run down to a few episodes/seeds -- confirms the
config/dispatch/env/credit/policy wiring resolves end to end before
committing to a real run, it is not a result.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

DISPATCH = {
    "credit_scaling": ("experiments.credit_scaling", "run_scaling_sweep"),
    "so101_kinematic": ("experiments.so101_kinematic", "run_so101_kinematic"),
    "physics_training": ("experiments.physics_training", "run_physics_training"),
    "r_exp3_direct_controller": ("experiments.r_exp3_direct_controller", "run_r_exp3_direct_controller"),
    "r_exp16_model_mismatch": ("experiments.r_exp16_model_mismatch", "run_r_exp16_model_mismatch"),
    "r_exp6_shuffled_credit": ("experiments.r_exp6_shuffled_credit", "run_r_exp6_shuffled_credit"),
    "r_exp7_squared_noise_ablation": ("experiments.r_exp7_squared_noise_ablation", "run_r_exp7_squared_noise_ablation"),
    "r_exp8_action_noise_only": ("experiments.r_exp8_action_noise_only", "run_r_exp8_action_noise_only"),
    "r_exp2_constant_length": ("experiments.r_exp2_constant_length", "run_r_exp2_constant_length"),
    "r_exp13_gate_factorial": ("experiments.r_exp13_gate_factorial", "run_r_exp13_gate_factorial"),
    "r_exp5_jacobian_state_decomposition": ("experiments.r_exp5_jacobian_state_decomposition", "run_r_exp5_jacobian_state_decomposition"),
    "r_exp4_proportional_controller_check": ("experiments.r_exp4_proportional_controller_check", "run_r_exp4_proportional_controller_check"),
    "r_exp21_lambda_gate": ("experiments.r_exp21_lambda_gate", "run_r_exp21_lambda_gate"),
    "r_exp22_deterministic_mismatch": ("experiments.r_exp22_deterministic_mismatch", "run_r_exp22_deterministic_mismatch"),
    "r_exp23_shuffled_credit_deterministic": ("experiments.r_exp23_shuffled_credit_deterministic", "run_r_exp23_shuffled_credit_deterministic"),
    "r_exp24_constant_length_deterministic": ("experiments.r_exp24_constant_length_deterministic", "run_r_exp24_constant_length_deterministic"),
}


class Tee:
    """Writes to both the real stdout and a log file -- so a run's
    console output and runs/<...>/out.log always agree, with no separate
    "remember to redirect" step for each experiment script."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def _load_config(config_path):
    spec = importlib.util.spec_from_file_location("_config", config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.KIND, dict(mod.CONFIG)


def _relativize_paths(obj, root):
    """Rewrites any string under `obj` that starts with the absolute
    `root` path to be relative to it, recursively -- used only on the
    copy written to result.json, so the machine-specific absolute paths
    used for actual file I/O during the run (cfg["checkpoint_dir"] etc.,
    read by experiments/*.py in this same process) are never touched."""
    root_str = str(root)
    if isinstance(obj, dict):
        return {k: _relativize_paths(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_relativize_paths(v, root) for v in obj]
    if isinstance(obj, str) and obj.startswith(root_str):
        return str(Path(obj).relative_to(root))
    return obj


def _apply_smoke(kind, cfg):
    cfg = dict(cfg)
    if kind == "credit_scaling":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["n_episodes"] = 5
    elif kind == "so101_kinematic":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["calib_seeds"] = cfg["calib_seeds"][:2]
        cfg["etas_grid"] = {k: v[:2] for k, v in cfg["etas_grid"].items()}
        cfg["n_episodes"] = 5
        cfg["n_frozen_episodes"] = 5
        cfg["video_episodes"] = 2 if cfg.get("video_episodes") else None
    elif kind == "physics_training":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["calib_seeds"] = cfg["calib_seeds"][:2]
        cfg["etas_grid"] = {k: v[:2] for k, v in cfg["etas_grid"].items()}
        cfg["n_episodes"] = 5
        cfg["calib_episodes"] = 5
        cfg["n_frozen_episodes"] = 5
        cfg["n_targets"] = 20
        cfg["video_episodes"] = 2 if cfg.get("video_episodes") else None
    elif kind in ("r_exp3_direct_controller", "r_exp16_model_mismatch",
                  "r_exp6_shuffled_credit", "r_exp2_constant_length",
                  "r_exp13_gate_factorial"):
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["n_episodes"] = 5
    elif kind in ("r_exp7_squared_noise_ablation", "r_exp8_action_noise_only"):
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["n_episodes"] = 6
        cfg["checkpoints"] = (3, 6)
    elif kind == "r_exp5_jacobian_state_decomposition":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["n_episodes"] = 5
        cfg["n_eval_episodes"] = 5
        cfg["n_samples_part_b0"] = 20
        cfg["n_links_part_c"] = cfg["n_links_part_c"][:2]
    elif kind == "r_exp4_proportional_controller_check":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["calib_seeds"] = cfg["calib_seeds"][:2]
        cfg["n_eval_episodes"] = 5
    elif kind == "r_exp21_lambda_gate":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["lambdas"] = cfg["lambdas"][:2]
        cfg["n_links_part2"] = cfg["n_links_part2"][:2]
        cfg["n_links_part3"] = cfg["n_links_part3"][:1]
        cfg["n_links_part4"] = cfg["n_links_part4"][:1]
        cfg["sigmas_part4"] = cfg["sigmas_part4"][:2]
        cfg["n_episodes"] = 6
        cfg["n_eval_episodes"] = 5
    elif kind == "r_exp22_deterministic_mismatch":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["n_links"] = cfg["n_links"][:1]
        cfg["nonuniform_severities"] = cfg["nonuniform_severities"][:1]
        cfg["angle_offsets"] = cfg["angle_offsets"][:2]
        cfg["n_episodes"] = 6
        cfg["n_eval_episodes"] = 5
    elif kind == "r_exp23_shuffled_credit_deterministic":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["n_episodes"] = 5
    elif kind == "r_exp24_constant_length_deterministic":
        cfg["seeds"] = cfg["seeds"][:2]
        cfg["n_episodes"] = 5
    return cfg


def _apply_overrides(kind, cfg, args):
    cfg = dict(cfg)
    if args.n_episodes is not None:
        cfg["n_episodes"] = args.n_episodes
    if args.n_seeds is not None:
        cfg["seeds"] = cfg["seeds"][:args.n_seeds]
    if args.no_video:
        cfg["video_episodes"] = None
    return cfg


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, type):
        return obj.__name__  # e.g. a policy_cls in cfg["hp"]
    return repr(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to a configs/*.py file")
    ap.add_argument("--out", default=None, help="run dir name (default: timestamp_<config-stem>)")
    ap.add_argument("--smoke", action="store_true",
                     help="scale down to a few episodes/seeds, sanity-check wiring only")
    ap.add_argument("--n-episodes", type=int, default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    config_path = Path(args.config).resolve()
    kind, cfg = _load_config(config_path)
    if kind not in DISPATCH:
        raise SystemExit(f"unknown KIND={kind!r} in {config_path} (expected one of {list(DISPATCH)})")

    if args.smoke:
        cfg = _apply_smoke(kind, cfg)
    cfg = _apply_overrides(kind, cfg, args)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = args.out or f"{stamp}_{config_path.stem}" + ("_smoke" if args.smoke else "")
    run_dir = REPO_ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if "video_dir" in cfg and cfg.get("video_episodes"):
        cfg["video_dir"] = str(run_dir / "video")
    if kind in ("so101_kinematic", "physics_training"):
        cfg["checkpoint_dir"] = str(run_dir / "checkpoints")

    module_name, func_name = DISPATCH[kind]
    module = importlib.import_module(module_name)
    run_func = getattr(module, func_name)

    log_path = run_dir / "out.log"
    real_stdout = sys.stdout
    t0 = time.time()
    with open(log_path, "w") as log_file:
        sys.stdout = Tee(real_stdout, log_file)
        try:
            print(f"[run] config={config_path.name} kind={kind} "
                  f"run_dir={run_dir.relative_to(REPO_ROOT)} smoke={args.smoke}")
            results = run_func(cfg)
            wall_s = time.time() - t0
            print(f"\n[run] total wall time: {wall_s:.1f}s")
        finally:
            sys.stdout = real_stdout

    record = {"config": config_path.name, "kind": kind, "cfg": cfg, "results": results,
              "wall_s": wall_s}
    with open(run_dir / "result.json", "w") as f:
        json.dump(_relativize_paths(record, REPO_ROOT), f, indent=2, default=_json_default)

    print(f"[run] done -- {run_dir}")


if __name__ == "__main__":
    main()
