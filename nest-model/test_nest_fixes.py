"""Regression tests for the two bugs fixed in nest_actor.py /
experiments/n_exp1_nest_calibrate.py / experiments/nest_gate.py:
reward_scale never reaching the actor, and decode() counting spikes
from outside the current activation window. Run from inside
nest-model/ (micromamba run -n snn310 python -m pytest test_nest_fixes.py),
same convention every script here already relies on for its own imports.
"""
import numpy as np
import nest

from nest_actor import NestSpikingActor
from experiments.n_exp1_nest_calibrate import GRID, N_LINKS, N_INPUT


def test_reward_scale_wired():
    """Every GRID row's reward_scale must reach the actor it builds --
    previously n_exp1_nest_calibrate.py's run_one stripped reward_scale
    out of actor_kwargs before construction, so every actor silently
    used the class default (400.0) regardless of the row."""
    for name, params in GRID:
        actor = NestSpikingActor(N_LINKS, N_INPUT, seed=1, **params)
        assert actor.reward_scale == params["reward_scale"], (
            f"{name}: actor.reward_scale={actor.reward_scale} != "
            f"params['reward_scale']={params['reward_scale']}")


def test_decode_window_isolated():
    """decode() must count only spikes from the activation window just
    run (since the last mark_window_start()), not whatever accumulated
    during an earlier reward+settle window too. Runs a reward+settle
    window with strong dopamine and ongoing input first (so there IS
    D1/D2 activity before marking -- the old bug would have folded it
    into the next decode()), then marks, activates, decodes, and checks
    the result against an independent ground truth built from the raw
    spike timestamps."""
    actor = NestSpikingActor(n_links=1, n_input=4, seed=123, w_init=150.0)
    actor.set_input_rates([200.0, 200.0, 200.0, 200.0])

    # Reward + settle windows BEFORE marking: strong dopamine, input still
    # driving D1/D2 -- these spikes must NOT be counted by the decode()
    # that follows marking.
    actor.deliver_dopamine([1.0])
    actor.run_window(20.0)   # REWARD_MS
    actor.stop_dopamine()
    actor.run_window(5.0)    # SETTLE_MS

    t_mark = nest.GetKernelStatus("biological_time")
    actor.mark_window_start()
    actor.run_window(50.0)   # ACTIVATE_MS
    t_end = nest.GetKernelStatus("biological_time")
    action = actor.decode()

    events = actor.spike_events()
    d1_times, _ = events["d1_j0"]
    d2_times, _ = events["d2_j0"]

    # Sanity: the pre-mark reward+settle window actually produced spikes --
    # otherwise this test can't distinguish the fixed behavior from the bug.
    assert (d1_times <= t_mark).any() or (d2_times <= t_mark).any(), \
        "no spikes before mark_window_start() -- test is not exercising the bug"

    d1_in_window = int(np.sum((d1_times > t_mark) & (d1_times <= t_end)))
    d2_in_window = int(np.sum((d2_times > t_mark) & (d2_times <= t_end)))
    expected = actor.decode_gain * (d1_in_window - d2_in_window) / (actor.m_d1 + actor.m_d2)
    expected = float(np.clip(expected, -actor.action_limit, actor.action_limit))

    assert abs(float(action[0]) - expected) < 1e-9, (
        f"decode()={action[0]} does not match ground truth {expected} "
        f"computed from raw spike timestamps in the activation window")
