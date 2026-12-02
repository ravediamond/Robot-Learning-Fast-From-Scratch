import torch
from torch import nn

from e15_param_shapes import block_param_count, cnn_summary, conv2d_out, conv2d_params, gpt2_param_count


def test_conv_out_matches_torch():
    for (h, w, k, s, p, d) in [(224, 224, 7, 2, 3, 1), (32, 17, 3, 1, 0, 1), (64, 64, 3, 2, 1, 2), (5, 5, 5, 1, 0, 1)]:
        conv = nn.Conv2d(1, 1, k, stride=s, padding=p, dilation=d)
        out = conv(torch.zeros(1, 1, h, w)).shape[-2:]
        assert conv2d_out(h, w, k, s, p, d) == tuple(out)


def test_conv_params_matches_torch():
    for (ci, co, k, b, g) in [(3, 64, 7, False, 1), (64, 64, 3, True, 1), (32, 32, 3, True, 32), (16, 32, 1, True, 4)]:
        conv = nn.Conv2d(ci, co, k, bias=b, groups=g)
        assert conv2d_params(ci, co, k, b, g) == sum(p.numel() for p in conv.parameters())


def test_cnn_summary():
    layers = [{"conv": (16, 3, 2, 1)}, {"conv": (32, 3, 2, 1)}, {"flatten": True}, {"linear": 10}]
    net = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.Conv2d(16, 32, 3, 2, 1), nn.Flatten(), nn.LazyLinear(10))
    out = net(torch.zeros(1, 3, 32, 32))
    total, shape = cnn_summary(3, 32, 32, layers)
    assert shape == tuple(out.shape[1:])
    assert total == sum(p.numel() for p in net.parameters())


def _block(d):
    return nn.ModuleList([nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d),
                          nn.Linear(d, 4 * d), nn.Linear(4 * d, d)])


def test_block_count():
    for d in (8, 64, 768):
        assert block_param_count(d) == sum(p.numel() for p in _block(d).parameters())


def test_gpt2_small():
    assert gpt2_param_count(50257, 1024, 768, 12) == 124_439_808
    assert gpt2_param_count(50257, 1024, 768, 12, tied=False) == 124_439_808 + 50257 * 768
