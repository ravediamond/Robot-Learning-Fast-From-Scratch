import numpy as np

from e12_async_chunks import blend, delay_steps, max_trigger_step, simulate


def test_delay_and_budget():
    assert delay_steps(0.2, 30) == 6 and delay_steps(0.1, 30) == 3 and delay_steps(0.21, 30) == 7
    assert max_trigger_step(50, 6, 0) == 44 and max_trigger_step(50, 6, 6) == 38 and max_trigger_step(4, 6, 0) < 0


def test_blend():
    old, new = np.zeros((5, 1)), np.ones((5, 1))
    out = blend(old, new, 3)[:, 0]
    assert np.allclose(out, [0.25, 0.5, 0.75, 1.0, 1.0])


def _policy(s):
    """A chunk planned at step s: row r is the action for absolute step s + r (value = that step)."""
    return (s + np.arange(10, dtype=float))[:, None]


def test_switch_index_keeps_time_alignment():
    actions, starved = simulate(_policy, 40, chunk_len=10, d=3, trigger_k=4)
    assert starved == 0
    assert np.allclose(actions[:, 0], np.arange(40))  # executed action t is always the one planned for step t


def test_starvation_when_triggered_too_late():
    actions, starved = simulate(_policy, 30, chunk_len=10, d=4, trigger_k=8)
    assert starved > 0
    _, ok = simulate(_policy, 30, chunk_len=10, d=4, trigger_k=max_trigger_step(10, 4, r0=4))
    assert ok == 0
