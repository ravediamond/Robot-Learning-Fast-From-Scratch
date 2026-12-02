import torch
import torch.nn.functional as F

from e38_debug_next_token import causal_attention, make_batch


def test_bug_targets_shifted():
    tokens = torch.arange(10).view(2, 5)
    x, y = make_batch(tokens)
    assert torch.equal(x, tokens[:, :-1]) and torch.equal(y, tokens[:, 1:])


def test_bug_attention_matches_sdpa():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 6, 16) for _ in range(3))
    out = causal_attention(q, k, v)
    assert not torch.isnan(out).any()
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)
