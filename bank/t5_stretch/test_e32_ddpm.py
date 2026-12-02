import torch

from e32_ddpm import ddpm_loss, linear_betas, p_sample_loop, q_sample


def test_schedule_and_q_sample():
    betas = linear_betas(100)
    assert betas.shape == (100,) and torch.isclose(betas[0], torch.tensor(1e-4))
    abar = (1 - betas).cumprod(0)
    x0 = torch.full((50000, 1), 3.0)
    t = torch.full((50000,), 60, dtype=torch.long)
    xt = q_sample(x0, t, torch.randn(50000, 1), abar)
    assert abs(xt.mean().item() - 3.0 * abar[60].sqrt().item()) < 0.02
    assert abs(xt.var().item() - (1 - abar[60]).item()) < 0.02
    x0 = torch.randn(4, 8, 2)
    assert q_sample(x0, torch.tensor([0, 1, 2, 3]), torch.zeros_like(x0), abar).shape == (4, 8, 2)


def test_loss_zero_for_oracle():
    betas = linear_betas(50)
    abar = (1 - betas).cumprod(0)
    c = torch.tensor([0.7, -0.3])

    def oracle(x, t, cond):  # exact epsilon when the data is the single point c
        a = abar[t].view(-1, 1)
        return (x - a.sqrt() * c) / (1 - a).sqrt()

    x0 = c.expand(16, 2)
    assert ddpm_loss(oracle, x0, None, abar, torch.Generator().manual_seed(0)) < 1e-8


def test_sampler_recovers_point_with_oracle():
    betas = linear_betas(100)
    abar = (1 - betas).cumprod(0)
    c = torch.tensor([0.5, -1.0, 2.0])

    def oracle(x, t, cond):
        a = abar[t].view(-1, 1)
        return (x - a.sqrt() * c) / (1 - a).sqrt()

    out = p_sample_loop(oracle, None, (64, 3), betas, torch.Generator().manual_seed(0))
    assert torch.allclose(out, c.expand(64, 3), atol=1e-3)
