"""Checkpoint save/load for a trained LIFActor -- same discipline as
rate-model/checkpoints.py, adapted for the fact that this actor needs
TWO arrays to be reconstructed (w, the learned input->neuron weights,
and pref, the fixed per-neuron +1/-1 D1/D2 sign split), not one.

Uses np.savez, not pickle: loading an .npz never executes arbitrary
code, which matters once these files might get shared or committed
alongside a run's results.
"""
import json
from pathlib import Path

import numpy as np


def save_checkpoint(path, w, pref, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, w=np.asarray(w), pref=np.asarray(pref), meta=json.dumps(meta))


def load_checkpoint(path):
    """Returns (w, pref, meta)."""
    data = np.load(path, allow_pickle=False)
    return data["w"], data["pref"], json.loads(str(data["meta"]))
