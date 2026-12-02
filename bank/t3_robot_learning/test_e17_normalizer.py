import numpy as np
import torch

from e17_normalizer import Normalizer, split_by_episode


def test_split_by_episode():
    ep = np.repeat(np.arange(10), 7)
    tr, va = split_by_episode(ep, 0.2, seed=3)
    assert (tr ^ va).all()
    assert set(np.unique(ep[tr])).isdisjoint(np.unique(ep[va]))
    assert len(np.unique(ep[va])) == 2
    tr2, va2 = split_by_episode(ep, 0.2, seed=3)
    assert (va == va2).all()
    _, va3 = split_by_episode(ep, 0.01)
    assert len(np.unique(ep[va3])) == 1


def test_mean_std_roundtrip_and_buffers():
    torch.manual_seed(0)
    x = torch.randn(100, 3) * torch.tensor([1.0, 10.0, 0.1]) + 5
    n = Normalizer(3).fit(x)
    z = n.normalize(x)
    assert torch.allclose(z.mean(0), torch.zeros(3), atol=1e-5)
    assert torch.allclose(z.std(0, unbiased=False), torch.ones(3), atol=1e-4)
    assert torch.allclose(n.unnormalize(z), x, atol=1e-4)
    assert len(list(n.parameters())) == 0 and len(n.state_dict()) == 2
    m = Normalizer(3)
    m.load_state_dict(n.state_dict())
    assert torch.allclose(m.normalize(x), z)


def test_min_max_and_constant_feature():
    x = torch.tensor([[0.0, 2.0, 7.0], [10.0, 4.0, 7.0], [5.0, 3.0, 7.0]])
    n = Normalizer(3, mode="min_max").fit(x)
    z = n.normalize(x)
    assert torch.allclose(z[:, 0], torch.tensor([-1.0, 1.0, 0.0]))
    assert torch.allclose(z[:, 2], torch.zeros(3)) and torch.isfinite(z).all()
    assert torch.allclose(n.unnormalize(z), x, atol=1e-5)
