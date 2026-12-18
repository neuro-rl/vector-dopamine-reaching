"""Checkpoint save/load for a trained NestSpikingActor -- same np.savez,
not pickle, discipline as checkpoints.py, adapted for the fact that a
NEST actor's learned state is a dict of per-connection weight arrays
(one per dopsyn_j{k}/adopsyn_j{k} synapse model) plus the EMA baseline
dict, not a single array, via NestSpikingActor.get_weights()/
set_weights().
"""
import json
from pathlib import Path

import numpy as np


def save_nest_checkpoint(path, actor, meta):
    weights = actor.get_weights()
    b_ema = weights.pop("_b_ema")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=json.dumps(meta), b_ema=json.dumps(b_ema), **weights)


def load_nest_checkpoint(path):
    """Returns (weights, meta) -- weights is exactly what
    actor.set_weights(weights) expects."""
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    b_ema = json.loads(str(data["b_ema"]))
    weights = {k: data[k] for k in data.files if k not in ("meta", "b_ema")}
    weights["_b_ema"] = b_ema
    return weights, meta
