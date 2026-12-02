"""E12: running a slow VLA on a fast control loop: inference delay, async chunk switching, starvation.

Inferred design-to-code item (research report design prompt 4: "Bridge a 200 ms VLA to a 20-50 Hz control loop",
rank 14). Budget: 30 min.

Async scheme: the robot executes chunk actions at control_hz. Inference for a new chunk starts from the
observation at step s and the result is available `d` control steps later. The new chunk's row 0 was planned
for step s, so on arrival (step s + d) execution must start at row d of the new chunk (rows 0..d-1 are stale).
"""
import math

import numpy as np


def delay_steps(latency_s: float, control_hz: float) -> int:
    """Control steps that pass while inference runs (round up)."""
    # >>> SOLUTION
    return math.ceil(latency_s * control_hz - 1e-9)
    # <<< SOLUTION


def max_trigger_step(chunk_len: int, d: int, r0: int) -> int:
    """A chunk starts executing at its row r0 (the first chunk: r0 = 0; every later chunk: r0 = d, its stale rows
    skipped). We trigger the next inference after executing k of its actions; the next chunk arrives d steps later.
    We must not run out: k + d <= chunk_len - r0. Return the largest valid k (negative means impossible)."""
    # >>> SOLUTION
    return chunk_len - r0 - d
    # <<< SOLUTION


def blend(old_tail, new_aligned, overlap: int):
    """old_tail, new_aligned: (n, A), both planned for the same upcoming n steps. Linear crossfade over the first
    `overlap` steps (weight on new: 1/(overlap+1), 2/(overlap+1), ...), then pure new_aligned."""
    # >>> SOLUTION
    n = len(new_aligned)
    w = np.ones(n)
    k = min(overlap, n)
    w[:k] = np.arange(1, k + 1) / (overlap + 1)
    return (1 - w)[:, None] * old_tail + w[:, None] * new_aligned
    # <<< SOLUTION


def simulate(policy, steps: int, chunk_len: int, d: int, trigger_k: int):
    """Event simulation. policy(s) -> chunk (chunk_len, A) planned from the observation at step s.
    t = 0: blocking first inference (chunk from policy(0), executed from row 0, no delay counted).
    Afterwards: after executing trigger_k actions of the current chunk, start inference with s = current step;
    it arrives d steps later; switch to it at row d (no blending). If the current chunk runs out before arrival,
    record a starvation and repeat its last action until arrival.
    Returns (actions (steps, A), starved_steps int)."""
    # >>> SOLUTION
    cur, row = policy(0), 0
    since, pending, starved, out = 0, None, 0, []
    for t in range(steps):
        if pending is not None and t == pending[0]:
            cur, row, since, pending = pending[1], d, 0, None
        if pending is None and since == trigger_k:
            pending = (t + d, policy(t))
        if row < len(cur):
            out.append(cur[row])
            row += 1
            since += 1
        else:
            out.append(cur[-1])
            starved += 1
    return np.array(out), starved
    # <<< SOLUTION
