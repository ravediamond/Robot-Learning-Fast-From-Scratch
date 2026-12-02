import torch

from e02_kv_cache_decode import TinyDecoder, generate_greedy


def _model():
    torch.manual_seed(0)
    return TinyDecoder(vocab=50, d=32, n_heads=4, n_layers=2, max_T=64).eval()


def test_full_forward_shapes_and_tying():
    m = _model()
    logits, cache = m(torch.randint(0, 50, (2, 7)))
    assert logits.shape == (2, 7, 50)
    assert len(cache) == 2 and cache[0][0].shape == (2, 4, 7, 8)
    assert m.lm_head.weight is m.wte.weight


def test_incremental_equals_full():
    m = _model()
    idx = torch.randint(0, 50, (2, 9))
    full, _ = m(idx)
    logits, cache = m(idx[:, :5])
    steps = [logits]
    for t in range(5, 9):
        logits, cache = m(idx[:, t : t + 1], cache)
        steps.append(logits)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_chunked_prefill_equals_full():
    m = _model()
    idx = torch.randint(0, 50, (1, 10))
    full, _ = m(idx)
    a, cache = m(idx[:, :4])
    b, _ = m(idx[:, 4:], cache)
    assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-5)


def test_generate_cache_equals_no_cache():
    m = _model()
    prompt = torch.randint(0, 50, (2, 3))
    a = generate_greedy(m, prompt, 10, use_cache=True)
    b = generate_greedy(m, prompt, 10, use_cache=False)
    assert a.shape == (2, 13) and torch.equal(a, b)
