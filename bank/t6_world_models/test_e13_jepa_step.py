import torch

from e13_jepa_step import WorldModel, ema_update, jepa_loss, make_target, train_step


def test_make_target_is_frozen_copy():
    m = WorldModel(4, 2)
    t = make_target(m.encoder)
    assert all(not p.requires_grad for p in t.parameters())
    assert all(p.data_ptr() != q.data_ptr() for p, q in zip(t.parameters(), m.encoder.parameters()))
    x = torch.randn(3, 4)
    assert torch.allclose(t(x), m.encoder(x))


def test_ema_math():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        a.weight.fill_(1.0)
        b.weight.fill_(3.0)
    ema_update(a, b, 0.9)
    assert torch.allclose(a.weight, torch.full((2, 2), 1.2))


def test_no_gradient_into_target():
    m = WorldModel(4, 2)
    t = make_target(m.encoder)
    loss = jepa_loss(m, t, torch.randn(5, 4), torch.randn(5, 2), torch.randn(5, 4))
    loss.backward()
    assert all(p.grad is None for p in t.parameters())
    assert m.predictor[0].weight.grad is not None


def test_training_on_linear_dynamics():
    torch.manual_seed(0)
    A = torch.randn(4, 4) * 0.3 + torch.eye(4)
    B = torch.randn(2, 4)
    m = WorldModel(4, 2)
    t = make_target(m.encoder)
    opt = torch.optim.Adam(list(m.parameters()), lr=1e-3)
    losses = []
    for _ in range(400):
        obs, act = torch.randn(64, 4), torch.randn(64, 2)
        losses.append(train_step(m, t, opt, (obs, act, obs @ A + act @ B), tau=0.98))
    assert sum(losses[-20:]) < 0.5 * sum(losses[:20])
    diff = sum((p - q).abs().sum() for p, q in zip(t.parameters(), m.encoder.parameters()))
    assert diff > 0
