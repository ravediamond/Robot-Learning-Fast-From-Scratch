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
    # >>> SOLUTION
    try:
        if not isinstance(r["episode"], int) or isinstance(r["episode"], bool):
            return False
        nums = [r["t"], *r["state"], *r["action"]]
        if len(r["state"]) != n_joints or len(r["action"]) != n_joints:
            return False
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in nums)
    except (KeyError, TypeError):
        return False
    # <<< SOLUTION


def validate(records, n_joints: int, fps: float, low: float, high: float) -> Report:
    # >>> SOLUTION
    rep = Report()
    by_ep: dict = {}
    for i, r in enumerate(records):
        if not _valid(r, n_joints):
            rep.bad_schema.append(i)
            continue
        by_ep.setdefault(r["episode"], []).append(r)
    for ep, rows in by_ep.items():
        rows = sorted(rows, key=lambda r: r["t"])  # stable sort: first in input order wins ties
        kept, dups = [], 0
        for r in rows:
            if kept and r["t"] == kept[-1]["t"]:
                dups += 1
                continue
            kept.append(r)
        gaps = sum(1 for a, b in zip(kept, kept[1:]) if b["t"] - a["t"] > 1.5 / fps)
        oob = sum(1 for r in kept if any(s < low or s > high for s in r["state"]))
        n = len(kept)
        rep.stats[ep] = {"n": n, "duplicates": dups, "gaps": gaps, "out_of_limits": oob}
        if n < 2 or oob > 0 or gaps > 0.05 * (n - 1):
            rep.quarantined.append(ep)
        else:
            rep.episodes[ep] = kept
    rep.quarantined.sort()
    return rep
    # <<< SOLUTION
