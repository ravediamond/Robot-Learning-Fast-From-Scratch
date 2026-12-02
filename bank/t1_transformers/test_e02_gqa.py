import torch
import torch.nn.functional as F

from e02_gqa import GroupedQueryAttention, kv_cache_bytes


def _reference(m: GroupedQueryAttention, x):
    B, T, _ = x.shape
    q = m.q_proj(x).view(B, T, m.n_heads, m.head_dim).transpose(1, 2)
    k = m.k_proj(x).view(B, T, m.n_kv_heads, m.head_dim).transpose(1, 2)
    v = m.v_proj(x).view(B, T, m.n_kv_heads, m.head_dim).transpose(1, 2)
    outs = []
    g = m.n_heads // m.n_kv_heads
    for h in range(m.n_heads):
        outs.append(F.scaled_dot_product_attention(q[:, h], k[:, h // g], v[:, h // g], is_causal=True))
    out = torch.stack(outs, 1).transpose(1, 2).reshape(B, T, -1)
    return m.o_proj(out)


def test_gqa_matches_loop_reference():
    torch.manual_seed(0)
    m = GroupedQueryAttention(32, 8, 2)
    x = torch.randn(2, 5, 32)
    assert torch.allclose(m(x), _reference(m, x), atol=1e-5)


def test_mqa_and_mha_cases():
    torch.manual_seed(1)
    for kv in (1, 4):
        m = GroupedQueryAttention(16, 4, kv)
        x = torch.randn(1, 6, 16)
        assert torch.allclose(m(x), _reference(m, x), atol=1e-5)


def test_parameter_saving():
    full = sum(p.numel() for p in GroupedQueryAttention(64, 8, 8).parameters())
    mqa = sum(p.numel() for p in GroupedQueryAttention(64, 8, 1).parameters())
    assert full - mqa == 2 * 64 * (64 - 8)


def test_kv_cache_bytes():
    # Mistral-7B-like: 32 layers, 8 kv heads, head_dim 128, 4096 tokens, batch 1, bf16
    assert kv_cache_bytes(32, 8, 128, 4096, 1) == 536_870_912  # 512 MiB
