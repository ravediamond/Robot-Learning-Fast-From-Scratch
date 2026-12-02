import torch

from e03_rope import apply_rope, rope_cache


def test_cache_shape_and_position_zero():
    cos, sin = rope_cache(10, 8)
    assert cos.shape == (10, 4) and sin.shape == (10, 4)
    assert torch.allclose(cos[0], torch.ones(4)) and torch.allclose(sin[0], torch.zeros(4))


def test_matches_complex_reference():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 5, 8)
    cos, sin = rope_cache(5, 8)
    got = apply_rope(x, cos, sin)
    z = torch.complex(x[..., :4], x[..., 4:])
    theta = 10000.0 ** (-torch.arange(4) * 2 / 8)
    rot = torch.polar(torch.ones(5, 4), torch.arange(5)[:, None] * theta)
    zr = z * rot
    assert torch.allclose(got, torch.cat([zr.real, zr.imag], -1), atol=1e-5)


def test_norm_preserved():
    x = torch.randn(2, 3, 7, 16)
    cos, sin = rope_cache(7, 16)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_dot_product_depends_on_relative_position_only():
    torch.manual_seed(1)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    cos, sin = rope_cache(50, 8)
    a = (apply_rope(q, cos, sin, 10) * apply_rope(k, cos, sin, 7)).sum()
    b = (apply_rope(q, cos, sin, 30) * apply_rope(k, cos, sin, 27)).sum()
    assert torch.allclose(a, b, atol=1e-4)


def test_offset_equals_slice_of_full():
    x = torch.randn(1, 2, 6, 8)
    cos, sin = rope_cache(6, 8)
    full = apply_rope(x, cos, sin)
    assert torch.allclose(apply_rope(x[:, :, 4:], cos, sin, offset=4), full[:, :, 4:], atol=1e-6)
