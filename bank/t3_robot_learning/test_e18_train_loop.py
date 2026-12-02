import math

import torch
from torch import nn

from e18_train_loop import clip_grad_norm, lr_at, train


def test_lr_schedule():
    assert math.isclose(lr_at(0, 1.0, 4, 20), 0.25)
    assert math.isclose(lr_at(3, 1.0, 4, 20), 1.0)
    assert math.isclose(lr_at(4, 1.0, 4, 20), 1.0)
    assert math.isclose(lr_at(19, 1.0, 4, 20, min_lr=0.1), 0.1)
    mid = lr_at(4 + 15 // 2, 1.0, 4, 20)
    assert 0.4 < mid < 0.6
    assert math.isclose(lr_at(0, 2.0, 0, 11), 2.0)
    vals = [lr_at(s, 1.0, 4, 20) for s in range(4, 20)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_clip_matches_torch():
    torch.manual_seed(0)
    a, b = nn.Linear(4, 3), nn.Linear(4, 3)
    b.load_state_dict(a.state_dict())
    x = torch.randn(8, 4) * 10
    a(x).pow(2).sum().backward()
    b(x).pow(2).sum().backward()
    n1 = clip_grad_norm(list(a.parameters()), 0.5)
    n2 = torch.nn.utils.clip_grad_norm_(b.parameters(), 0.5)
    assert math.isclose(n1, float(n2), rel_tol=1e-5)
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)


def _setup(seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 16), nn.Dropout(0.1), nn.ReLU(), nn.Linear(16, 1))
    w = torch.tensor([[1.0], [-2.0], [0.5]])

    def batch_fn(i):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(16, 3, generator=g)
        return x, x @ w

    return model, batch_fn


def test_loss_decreases():
    model, batch_fn = _setup()
    losses = train(model, batch_fn, nn.functional.mse_loss, 60, base_lr=3e-2, accum=2)
    assert len(losses) == 60 and losses[-1] < 0.2 * losses[0]


def test_accumulation_equals_big_batch():
    torch.manual_seed(1)
    m1 = nn.Linear(3, 1)
    m2 = nn.Linear(3, 1)
    m2.load_state_dict(m1.state_dict())
    xs = torch.randn(8, 3)
    ys = torch.randn(8, 1)
    train(m1, lambda i: (xs[i * 4 % 8 : i * 4 % 8 + 4], ys[i * 4 % 8 : i * 4 % 8 + 4]),
          nn.functional.mse_loss, 1, warmup=0, accum=2, max_norm=1e9)
    train(m2, lambda i: (xs, ys), nn.functional.mse_loss, 1, warmup=0, accum=1, max_norm=1e9)
    for p, q in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p, q, atol=1e-6)


def test_exact_resume(tmp_path):
    ck = tmp_path / "ck.pt"
    model, batch_fn = _setup(0)
    straight = train(model, batch_fn, nn.functional.mse_loss, 20, accum=2)
    ref = [p.detach().clone() for p in model.parameters()]

    model, batch_fn = _setup(0)
    first = train(model, batch_fn, nn.functional.mse_loss, 20, accum=2, ckpt_path=ck, save_at=8, stop_at=8)
    model, _ = _setup(123)  # fresh weights: everything must come from the checkpoint
    second = train(model, batch_fn, nn.functional.mse_loss, 20, accum=2, ckpt_path=ck, resume=True)
    assert len(first) == 8 and len(second) == 12
    assert first + second == straight
    for p, r in zip(model.parameters(), ref):
        assert torch.equal(p, r)
