"""E12: multi-sensor time alignment and interval logic.

Inferred (Uma / PI data roles, GDM teleop design): cameras and joints run on different clocks and rates; LeRobot's
delta_timestamps does exactly this lookup with a tolerance. Budget: 30 min. Use numpy, vectorised where asked.
"""
import numpy as np


def align_nearest(ref_ts, sensor_ts, tol: float):
    """ref_ts: (N,) sorted, sensor_ts: (M,) sorted. For each ref time, the index of the nearest sensor time,
    or -1 if the nearest is further than tol. Ties: the earlier sensor frame. Vectorised (np.searchsorted),
    no Python loop over N."""
    # >>> SOLUTION
    ref_ts, sensor_ts = np.asarray(ref_ts, float), np.asarray(sensor_ts, float)
    j = np.searchsorted(sensor_ts, ref_ts)  # first sensor index >= ref
    left = np.clip(j - 1, 0, len(sensor_ts) - 1)
    right = np.clip(j, 0, len(sensor_ts) - 1)
    dl = np.abs(ref_ts - sensor_ts[left])
    dr = np.abs(sensor_ts[right] - ref_ts)
    idx = np.where(dl <= dr, left, right)
    best = np.minimum(dl, dr)
    return np.where(best <= tol, idx, -1)
    # <<< SOLUTION


def merge_intervals(intervals):
    """List of (start, end) -> sorted, merged list; touching intervals (end == next start) merge."""
    # >>> SOLUTION
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
    # <<< SOLUTION


def intersect_all(streams):
    """streams: list of interval lists (each: when one sensor was healthy). Returns the merged list of times
    where ALL sensors were healthy. Zero-length intersections are dropped."""
    # >>> SOLUTION
    cur = merge_intervals(streams[0])
    for other in streams[1:]:
        other = merge_intervals(other)
        i = j = 0
        nxt = []
        while i < len(cur) and j < len(other):
            s, e = max(cur[i][0], other[j][0]), min(cur[i][1], other[j][1])
            if s < e:
                nxt.append((s, e))
            if cur[i][1] < other[j][1]:
                i += 1
            else:
                j += 1
        cur = nxt
    return cur
    # <<< SOLUTION
