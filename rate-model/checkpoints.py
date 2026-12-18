"""Checkpoint save/load for trained policy weights. There is no NEST
kernel here and nothing to reset: a "network" in this repo is just a
numpy weight array, so a checkpoint is just that array plus enough
metadata to know what produced it and how to use it again.

Uses np.savez, not pickle: loading an .npz never executes arbitrary
code, which matters once these files might get shared or committed
alongside a run's results.
"""
import json
from pathlib import Path

import numpy as np


def save_checkpoint(path, w, meta):
    """path: .npz file to write (parent dirs created as needed). w: the
    trained weight array. meta: a small JSON-serializable dict (condition,
    seed, eta, config name, env kind, timestamp, ... whatever the caller
    wants to be able to tell checkpoints apart by later)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, w=np.asarray(w), meta=json.dumps(meta))


def load_checkpoint(path):
    """Returns (w, meta). Raises the same way np.load would on a missing
    or corrupt file -- callers that want a friendlier message should
    check Path(path).exists() themselves first."""
    data = np.load(path, allow_pickle=False)
    w = data["w"]
    meta = json.loads(str(data["meta"]))
    return w, meta
