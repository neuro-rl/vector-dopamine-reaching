"""spiking-model/run.py -- generic CLI entrypoint, same role/shape as
rate-model/run.py: load a config module from configs/, apply any CLI overrides,
dispatch to the matching experiments/<kind>.py function, and write
stdout log + JSON results into a timestamped runs/<timestamp>_<config-
name>[_smoke]/ directory.

Run from inside spiking-model/:

    python run.py --config configs/s_exp1_fragility_sweep.py
    python run.py --config configs/s_exp1_fragility_sweep.py --smoke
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
    "fragility_sweep": ("experiments.s_exp1_fragility_sweep", "run_fragility_sweep"),
    "so101_kinematic_spiking": ("experiments.so101_kinematic", "run_so101_kinematic_spiking"),
}


class Tee:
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


def _apply_smoke(cfg):
    cfg = dict(cfg)
    cfg["seeds"] = cfg["seeds"][:2]
    cfg["n_episodes"] = 5
    cfg["n_frozen_episodes"] = 5
    cfg["max_workers"] = 4
    if cfg.get("debug_spike_interval"):
        cfg["debug_spike_interval"] = 2
    return cfg


def _apply_overrides(cfg, args):
    cfg = dict(cfg)
    if args.n_episodes is not None:
        cfg["n_episodes"] = args.n_episodes
    if args.n_seeds is not None:
        cfg["seeds"] = cfg["seeds"][:args.n_seeds]
    return cfg


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, type):
        return obj.__name__
    return repr(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to a configs/*.py file")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-episodes", type=int, default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    args = ap.parse_args()

    config_path = Path(args.config).resolve()
    kind, cfg = _load_config(config_path)
    if kind not in DISPATCH:
        raise SystemExit(f"unknown KIND={kind!r} in {config_path} (expected one of {list(DISPATCH)})")

    if args.smoke:
        cfg = _apply_smoke(cfg)
    cfg = _apply_overrides(cfg, args)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = args.out or f"{stamp}_{config_path.stem}" + ("_smoke" if args.smoke else "")
    run_dir = REPO_ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["checkpoint_dir"] = str(run_dir / "checkpoints")
    if "debug_dir" in cfg:
        cfg["debug_dir"] = str(run_dir / "debug")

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
