import numpy as np

from e22_action_tokenizer import UniformBinTokenizer, fast_decode, fast_encode


def test_bins_roundtrip_error():
    tok = UniformBinTokenizer([-1, 0], [1, 10], 256)
    rng = np.random.default_rng(0)
    a = np.stack([rng.uniform(-1, 1, 1000), rng.uniform(0, 10, 1000)], 1)
    t = tok.encode(a)
    assert t.dtype == np.int64 and t.min() >= 0 and t.max() <= 255
    err = np.abs(tok.decode(t) - a)
    assert (err <= np.array([2 / 256, 10 / 256]) / 2 + 1e-9).all()


def test_bins_edges_and_clip():
    tok = UniformBinTokenizer([0.0], [1.0], 4)
    assert tok.encode(np.array([[0.0], [0.25], [0.999], [1.0], [5.0], [-3.0]])).ravel().tolist() == [0, 1, 3, 3, 3, 0]
    assert np.allclose(tok.decode(np.array([[0], [3]])).ravel(), [0.125, 0.875])


def test_fast_roundtrip_and_sparsity():
    t = np.linspace(0, 1, 50)[:, None]
    smooth = np.concatenate([np.sin(2 * np.pi * t), t**2], 1)
    c = fast_encode(smooth, scale=50)
    assert c.dtype == np.int64
    assert np.abs(fast_decode(c, scale=50) - smooth).max() < 0.05
    assert (c[10:] == 0).mean() > 0.7  # energy in low frequencies
    noisy = np.random.default_rng(0).normal(size=(50, 2))
    assert (fast_encode(noisy, 50)[10:] == 0).mean() < 0.2
