"""E12: multi-sensor time alignment and interval logic.

Inferred (Uma / PI data roles, GDM teleop design): cameras and joints run on different clocks and rates; LeRobot's
delta_timestamps does exactly this lookup with a tolerance. Budget: 30 min. Use numpy, vectorised where asked.
"""
import numpy as np


def align_nearest(ref_ts, sensor_ts, tol: float):
    """ref_ts: (N,) sorted, sensor_ts: (M,) sorted. For each ref time, the index of the nearest sensor time,
    or -1 if the nearest is further than tol. Ties: the earlier sensor frame. Vectorised (np.searchsorted),
    no Python loop over N."""
    raise NotImplementedError("TODO")


def merge_intervals(intervals):
    """List of (start, end) -> sorted, merged list; touching intervals (end == next start) merge."""
    raise NotImplementedError("TODO")


def intersect_all(streams):
    """streams: list of interval lists (each: when one sensor was healthy). Returns the merged list of times
    where ALL sensors were healthy. Zero-length intersections are dropped."""
    raise NotImplementedError("TODO")
