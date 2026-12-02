import random

from e11_episode_validator import validate


def rec(ep, t, s=0.0, a=0.0, n=2):
    return {"episode": ep, "t": t, "state": [s] * n, "action": [a] * n}


def test_schema_errors():
    recs = [
        rec(0, 0.0),
        {"episode": 0, "t": 0.1, "state": [0.0]},  # missing action
        {"episode": 0, "t": 0.1, "state": [0.0], "action": [0.0, 0.0]},  # wrong length
        {"episode": 0, "t": float("nan"), "state": [0.0, 0.0], "action": [0.0, 0.0]},
        {"episode": "0", "t": 0.2, "state": [0.0, 0.0], "action": [0.0, 0.0]},
        {"episode": 0, "t": 0.2, "state": [0.0, "x"], "action": [0.0, 0.0]},
        rec(0, 0.1),
    ]
    rep = validate(recs, 2, 10, -1, 1)
    assert rep.bad_schema == [1, 2, 3, 4, 5]
    assert rep.stats[0]["n"] == 2


def test_sorting_duplicates_gaps_quarantine():
    fps = 10
    good = [rec(1, i / fps, a=i) for i in range(40)]
    random.Random(0).shuffle(good)
    dup = dict(rec(1, 0.5), action=[99.0, 99.0])  # later duplicate of t=0.5: dropped
    gappy = [rec(2, t) for t in (0.0, 0.1, 0.5, 0.6, 1.0)]  # 2 gaps out of 4 intervals
    oob = [rec(3, 0.0), rec(3, 0.1, s=1.5)]
    single = [rec(4, 0.0)]
    rep = validate(good + [dup] + gappy + oob + single, 2, fps, -1, 1)
    ts = [r["t"] for r in rep.episodes[1]]
    assert ts == sorted(ts) and len(ts) == 40
    assert rep.episodes[1][5]["action"] == [5, 5]
    assert rep.stats[1] == {"n": 40, "duplicates": 1, "gaps": 0, "out_of_limits": 0}
    assert rep.stats[2]["gaps"] == 2 and rep.stats[3]["out_of_limits"] == 1
    assert rep.quarantined == [2, 3, 4]
    assert set(rep.episodes) == {1}


def test_gap_threshold_is_relative():
    fps = 10
    ep = [rec(0, i / fps) for i in range(30)] + [rec(0, 3.5)]  # 1 gap out of 30 intervals: 3.3% < 5%
    rep = validate(ep, 2, fps, -1, 1)
    assert rep.stats[0]["gaps"] == 1 and rep.quarantined == []
