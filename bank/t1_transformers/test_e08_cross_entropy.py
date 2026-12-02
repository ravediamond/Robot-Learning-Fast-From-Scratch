import torch
import torch.nn.functional as F

from e08_cross_entropy import cross_entropy, log_softmax


def test_log_softmax_stable():
    x = torch.tensor([[1000.0, 1001.0, 999.0]])
    out = log_softmax(x)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, F.log_softmax(x, -1), atol=1e-5)


def test_matches_torch_plain_and_3d():
    torch.manual_seed(0)
    logits, t = torch.randn(7, 5), torch.randint(0, 5, (7,))
    assert torch.allclose(cross_entropy(logits, t), F.cross_entropy(logits, t), atol=1e-5)
    logits, t = torch.randn(2, 4, 6), torch.randint(0, 6, (2, 4))
    assert torch.allclose(cross_entropy(logits, t), F.cross_entropy(logits.reshape(-1, 6), t.reshape(-1)), atol=1e-5)


def test_ignore_index_and_smoothing():
    torch.manual_seed(1)
    logits, t = torch.randn(10, 4) * 5, torch.randint(0, 4, (10,))
    t[[1, 4, 7]] = -100
    for eps in (0.0, 0.1, 0.3):
        ref = F.cross_entropy(logits, t, ignore_index=-100, label_smoothing=eps)
        assert torch.allclose(cross_entropy(logits, t, label_smoothing=eps), ref, atol=1e-5)


def test_gradient_flows():
    logits = torch.randn(3, 4, requires_grad=True)
    cross_entropy(logits, torch.tensor([0, 1, 2])).backward()
    assert logits.grad is not None and torch.allclose(logits.grad.sum(-1), torch.zeros(3), atol=1e-6)
