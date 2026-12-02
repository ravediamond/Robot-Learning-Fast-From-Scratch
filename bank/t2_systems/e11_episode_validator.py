"""E11: validate and clean a stream of robot frame records before they reach training.

Reported style: Covariant ("data parsing/validation", "implement this interface"); the data / fleet roles at
Uma and Physical Intelligence. Budget: 35 min.

A record is a dict {"episode": int, "t": float seconds, "state": list[float], "action": list[float]}.
Records arrive in any order.

validate(records, n_joints, fps, low, high) -> Report:
- bad_schema: indices (in the input list) of records with a missing key, wrong types, wrong vector length,
  or a non-finite number. They are dropped before anything else.
- episodes: dict episode -> list of the episode's valid records sorted by t, duplicates removed (same t:
  keep the first one in input order; count each removed one in that episode's `duplicates`).
- stats: dict episode -> {"n": frames kept, "duplicates": int, "gaps": number of consecutive dt > 1.5 / fps,
  "out_of_limits": frames with any state outside [low, high] (inclusive bounds are fine)}
- quarantined: sorted list of episodes with gaps > 0.05 * (n - 1) OR out_of_limits > 0 OR n < 2.
  Quarantined episodes are removed from `episodes` (but keep their stats).
"""
import math
from dataclasses import dataclass, field


@dataclass
class Report:
    bad_schema: list = field(default_factory=list)
    episodes: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    quarantined: list = field(default_factory=list)


def _valid(r, n_joints) -> bool:
    raise NotImplementedError("TODO")


def validate(records, n_joints: int, fps: float, low: float, high: float) -> Report:
    raise NotImplementedError("TODO")
