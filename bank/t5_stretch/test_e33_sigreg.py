import torch

from e33_sigreg import effective_rank, sigreg


def _g():
    return torch.Generator().manual_seed(0)


def test_gaussian_low_others_high():
    torch.manual_seed(0)
    gauss = sigreg(torch.randn(1024, 16), generator=_g())
    collapsed = sigreg(torch.zeros(1024, 16), generator=_g())
    wide = sigreg(3 * torch.randn(1024, 16), generator=_g())
    shifted = sigreg(torch.randn(1024, 16) + 1.0, generator=_g())
    line = sigreg(torch.randn(1024, 1) * torch.ones(1, 16) / 4, generator=_g())
    assert gauss < 2.0
    for bad in (collapsed, wide, shifted, line):
        assert bad > 10 * gauss


def test_matches_single_direction_by_hand():
    z = torch.randn(200, 1, generator=_g())
    got = sigreg(z, n_dirs=1, t_max=2.0, n_t=5, generator=torch.Generator().manual_seed(1))
    p = z[:, 0]  # a unit direction in 1-D is +1 or -1; the statistic is the same for both
    t = torch.linspace(0, 2.0, 5)
    re = torch.cos(t[:, None] * p).mean(1)
    im = torch.sin(t[:, None] * p).mean(1)
    err = (re - torch.exp(-t**2 / 2)) ** 2 + im**2
    ref = 200 * 2 * torch.trapezoid(err * torch.exp(-t**2 / 2), t)
    assert torch.allclose(got, ref, atol=1e-5)


def test_gradient_pulls_collapse_apart():
    z = (0.01 * torch.randn(256, 8, generator=_g())).requires_grad_()
    opt = torch.optim.SGD([z], lr=0.05)
    first = None
    for _ in range(300):
        loss = sigreg(z, generator=_g())
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first and z.std() > 0.3


def test_effective_rank():
    torch.manual_seed(2)
    assert effective_rank(torch.randn(2000, 6)) > 5.8
    assert effective_rank(torch.randn(500, 1) * torch.randn(1, 6)) < 1.01
    z = torch.randn(1000, 4) * torch.tensor([1.0, 1.0, 1e-3, 1e-3])
    assert 1.9 < effective_rank(z) < 2.1
