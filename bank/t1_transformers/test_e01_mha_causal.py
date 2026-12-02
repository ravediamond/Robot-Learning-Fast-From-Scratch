import torch
import torch.nn.functional as F
from torch import nn

from e01_mha_causal import MultiHeadSelfAttention, causal_mask, scaled_dot_product


def test_causal_mask():
    m = causal_mask(4)
    assert m.dtype == torch.bool and m.shape == (4, 4)
    assert m[2, 2] and m[2, 0] and not m[0, 1]


def test_sdpa_matches_torch():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    mask = causal_mask(5)[None, None]
    out, attn = scaled_dot_product(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(attn.sum(-1), torch.ones(2, 3, 5), atol=1e-5)


def test_fully_masked_row_is_zero_not_nan():
    q, k, v = (torch.randn(1, 1, 3, 4) for _ in range(3))
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool)
    mask[..., 1, :] = False
    out, attn = scaled_dot_product(q, k, v, mask)
    assert not torch.isnan(out).any()
    assert torch.all(out[0, 0, 1] == 0) and torch.all(attn[0, 0, 1] == 0)


def _copy_to_torch(mha: MultiHeadSelfAttention) -> nn.MultiheadAttention:
    ref = nn.MultiheadAttention(mha.d_model, mha.n_heads, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(mha.qkv.weight)
        ref.in_proj_bias.copy_(mha.qkv.bias)
        ref.out_proj.weight.copy_(mha.proj.weight)
        ref.out_proj.bias.copy_(mha.proj.bias)
    return ref


def test_matches_nn_multiheadattention_causal():
    torch.manual_seed(1)
    mha = MultiHeadSelfAttention(32, 4)
    ref = _copy_to_torch(mha)
    x = torch.randn(3, 7, 32)
    blocked = ~causal_mask(7)  # torch convention: True = blocked
    expected, _ = ref(x, x, x, attn_mask=blocked, need_weights=False)
    assert torch.allclose(mha(x, causal=True), expected, atol=1e-5)


def test_matches_with_padding():
    torch.manual_seed(2)
    mha = MultiHeadSelfAttention(16, 2)
    ref = _copy_to_torch(mha)
    x = torch.randn(2, 6, 16)
    valid = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    expected, _ = ref(x, x, x, key_padding_mask=~valid, need_weights=False)
    got = mha(x, causal=False, key_padding_mask=valid)
    assert torch.allclose(got, expected, atol=1e-5)


def test_no_future_leak():
    torch.manual_seed(3)
    mha = MultiHeadSelfAttention(16, 4)
    x = torch.randn(1, 6, 16)
    y = x.clone()
    y[:, 4:] = torch.randn(1, 2, 16)  # change the future
    assert torch.allclose(mha(x)[:, :4], mha(y)[:, :4], atol=1e-6)
