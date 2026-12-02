import numpy as np
from e14_numerics import RunningStats


def test_running_stats_chunks_and_offset():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(1003, 3)) * [1.0, 0.001, 50.0] + 1e8  # huge offset: naive sum of squares fails
    rs = RunningStats(3)
    for chunk in np.array_split(data, [1, 2, 500, 501, 1000]):
        rs.update(chunk)
    assert rs.n == 1003
    assert np.allclose(rs.mean, data.mean(0), rtol=0, atol=1e-6)
    assert np.allclose(rs.var, data.var(0), rtol=1e-6)


def test_running_stats_empty_batch():
    rs = RunningStats(2)
    rs.update(np.zeros((0, 2)))
    rs.update(np.ones((4, 2)))
    assert rs.n == 4 and np.allclose(rs.var, 0)
