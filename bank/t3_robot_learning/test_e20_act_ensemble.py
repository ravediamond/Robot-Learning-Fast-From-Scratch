import math

import torch

from torch.distributions import Normal, kl_divergence

from e20_act_ensemble import TemporalEnsembler, act_loss, kl_standard_normal, reparameterize


def _reference(chunks, k, chunk):
    out = []
    for t in range(len(chunks)):
        preds = [chunks[s][t - s] for s in range(len(chunks)) if s <= t < s + chunk]
        w = torch.tensor([math.exp(-k * i) for i in range(len(preds))])
        out.append((w[:, None] * torch.stack(preds)).sum(0) / w.sum())
    return out


def test_matches_reference():
    torch.manual_seed(0)
    chunks = [torch.randn(4, 3) for _ in range(10)]
    ens = TemporalEnsembler(4, k=0.5)
    got = [ens.step(c) for c in chunks]
    for a, b in zip(got, _reference(chunks, 0.5, 4)):
        assert torch.allclose(a, b, atol=1e-6)


def test_first_step_and_constant():
    ens = TemporalEnsembler(3, k=0.1)
    c = torch.tensor([[1.0], [2.0], [3.0]])
    assert torch.allclose(ens.step(c), torch.tensor([1.0]))
    ens.reset()
    for _ in range(6):
        out = ens.step(torch.full((3, 2), 7.0))
    assert torch.allclose(out, torch.full((2,), 7.0))


def test_memory_bounded():
    ens = TemporalEnsembler(5)
    for _ in range(100):
        ens.step(torch.zeros(5, 1))
    assert len(ens.buf) <= 5



def test_reparameterize_stats_and_grad():
    g = torch.Generator().manual_seed(0)
    mu = torch.full((20000, 1), 2.0, requires_grad=True)
    logvar = torch.full((20000, 1), torch.log(torch.tensor(9.0)).item(), requires_grad=True)
    z = reparameterize(mu, logvar, g)
    assert abs(z.mean().item() - 2.0) < 0.1 and abs(z.std().item() - 3.0) < 0.1
    z.sum().backward()
    assert mu.grad is not None and logvar.grad is not None


def test_kl_matches_torch():
    torch.manual_seed(1)
    mu, logvar = torch.randn(5, 3), torch.randn(5, 3)
    ref = kl_divergence(Normal(mu, (0.5 * logvar).exp()), Normal(0.0, 1.0)).sum(-1).mean()
    assert torch.allclose(kl_standard_normal(mu, logvar), ref, atol=1e-5)
    assert torch.allclose(kl_standard_normal(torch.zeros(2, 4), torch.zeros(2, 4)), torch.tensor(0.0))


def test_act_loss():
    pred, target = torch.zeros(1, 2, 1), torch.tensor([[[2.0], [50.0]]])
    pad = torch.tensor([[False, True]])
    total, l1, kl = act_loss(pred, target, pad, torch.zeros(1, 4), torch.zeros(1, 4), beta=10.0)
    assert torch.isclose(l1, torch.tensor(2.0)) and torch.isclose(kl, torch.tensor(0.0)) and torch.isclose(total, l1)
