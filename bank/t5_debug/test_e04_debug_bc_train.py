import copy

import numpy as np
import torch

from e04_debug_bc_train import (ema_update, evaluate, load, make_model, prepare, save, split_episodes,
                                train_accumulated, train_step)


def _data():
    rng = np.random.default_rng(0)
    ep = np.repeat(np.arange(20), 15)
    obs = rng.normal(size=(300, 3)) + ep[:, None] * 0.5  # episodes differ: leaks would matter
    act = obs @ np.array([[1.0], [0.0], [-1.0]])
    return ep, obs, act


def test_bug_split_is_by_episode():
    ep, _, _ = _data()
    tr, va = split_episodes(ep)
    assert set(ep[tr]).isdisjoint(set(ep[va])) and va.any()


def test_bug_stats_from_train_only():
    ep, obs, act = _data()
    d = prepare(obs, act, ep)
    assert np.allclose(d["mean"], obs[d["train_mask"]].mean(0))


def test_bug_gradients_not_accumulated_across_steps():
    torch.manual_seed(0)
    model = make_model(3, 1)
    model[2].p = 0.0  # no dropout noise for this check
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    x, y = torch.randn(16, 3), torch.randn(16, 1)
    assert abs(train_step(model, opt, x, y) - train_step(model, opt, x, y)) < 1e-6


def test_bug_accumulation_equals_big_batch():
    torch.manual_seed(1)
    a = torch.nn.Linear(3, 1)
    b = copy.deepcopy(a)
    x, y = torch.randn(8, 3), torch.randn(8, 1)
    train_accumulated(a, torch.optim.SGD(a.parameters(), lr=0.1), [(x[:4], y[:4]), (x[4:], y[4:])], accum=2)
    train_accumulated(b, torch.optim.SGD(b.parameters(), lr=0.1), [(x, y)], accum=1)
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p, q, atol=1e-6)


def test_bug_ema_direction():
    a, b = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        a.weight.fill_(0.0)
        b.weight.fill_(1.0)
    ema_update(a, b, 0.99)
    assert torch.isclose(a.weight, torch.tensor([[0.01]])).all()


def test_bug_eval_is_deterministic():
    torch.manual_seed(2)
    model = make_model(3, 1)
    x, y = torch.randn(64, 3), torch.randn(64, 1)
    assert evaluate(model, x, y) == evaluate(model, x, y)
    assert model.training


def test_bug_checkpoint_restores_optimizer(tmp_path):
    torch.manual_seed(3)
    m = torch.nn.Linear(2, 1)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    m(torch.randn(4, 2)).sum().backward()
    opt.step()
    save(tmp_path / "c.pt", m, opt, 7)
    m2 = torch.nn.Linear(2, 1)
    opt2 = torch.optim.Adam(m2.parameters(), lr=0.1)
    assert load(tmp_path / "c.pt", m2, opt2) == 7
    assert len(opt2.state) == len(opt.state) > 0  # Adam moments restored, not reset
