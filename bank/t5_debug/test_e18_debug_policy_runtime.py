import numpy as np
import torch

from e18_debug_policy_runtime import PolicyRuntime


def test_bug_image_preprocessing():
    img = np.zeros((2, 3, 3), dtype=np.uint8)
    img[0, 1] = [255, 0, 51]
    x = PolicyRuntime.preprocess_image(img)
    assert x.shape == (3, 2, 3)
    assert torch.allclose(x[:, 0, 1], torch.tensor([1.0, 0.0, 0.2]))
    assert x.max() <= 1.0


class Probe(torch.nn.Module):
    """Returns the newest state's first entry, so tests can read what the model saw last."""

    def forward(self, imgs, states):
        self.seen = states
        return states[:, -1, :1]


def _rt(model, n_obs=2):
    return PolicyRuntime(model, torch.zeros(1), torch.ones(1), torch.tensor([10.0]), torch.tensor([2.0]),
                         torch.tensor([-100.0]), torch.tensor([20.0]), n_obs=n_obs)


def test_bug_history_order_oldest_first():
    m = Probe()
    rt = _rt(m, n_obs=3)
    img = np.zeros((4, 4, 3), np.uint8)
    for s in (1.0, 2.0, 3.0):
        rt.act(img, torch.tensor([s]))
    assert m.seen[0, :, 0].tolist() == [1.0, 2.0, 3.0]


def test_bug_unnormalise_then_clamp():
    rt = _rt(Probe())
    img = np.zeros((4, 4, 3), np.uint8)
    assert torch.allclose(rt.act(img, torch.tensor([1.0])), torch.tensor([12.0]))
    assert torch.allclose(rt.act(img, torch.tensor([50.0])), torch.tensor([20.0]))
