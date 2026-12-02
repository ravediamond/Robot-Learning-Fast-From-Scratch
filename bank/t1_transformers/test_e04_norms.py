import torch
from torch import nn

from e04_norms import LayerNorm, RMSNorm


def test_layernorm_matches_torch_forward_and_backward():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 16, requires_grad=True)
    ours, ref = LayerNorm(16), nn.LayerNorm(16)
    with torch.no_grad():
        ours.weight.copy_(torch.randn(16))
        ours.bias.copy_(torch.randn(16))
        ref.weight.copy_(ours.weight)
        ref.bias.copy_(ours.bias)
    a, b = ours(x), ref(x)
    assert torch.allclose(a, b, atol=1e-5)
    ga = torch.autograd.grad(a.square().sum(), x)[0]
    gb = torch.autograd.grad(b.square().sum(), x)[0]
    assert torch.allclose(ga, gb, atol=1e-4)


def test_rmsnorm_matches_torch():
    torch.manual_seed(1)
    x = torch.randn(2, 5, 8)
    ours, ref = RMSNorm(8), nn.RMSNorm(8, eps=1e-6)
    with torch.no_grad():
        ours.weight.copy_(torch.randn(8))
        ref.weight.copy_(ours.weight)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_rmsnorm_is_not_layernorm():
    x = torch.randn(3, 8) + 5.0
    assert not torch.allclose(RMSNorm(8)(x), LayerNorm(8)(x), atol=1e-2)
