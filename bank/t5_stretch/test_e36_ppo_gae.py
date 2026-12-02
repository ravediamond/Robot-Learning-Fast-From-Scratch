import torch

from e36_ppo_gae import compute_gae, ppo_clip_loss


def test_gae_lambda_one_is_discounted_return_minus_value():
    r = torch.tensor([1.0, 0.0, 2.0, 1.0])
    v = torch.tensor([0.5, 0.2, 0.1, 0.3])
    d = torch.tensor([0, 0, 1, 0])
    adv, ret = compute_gae(r, v, d, last_value=4.0, gamma=0.9, lam=1.0)
    g = [1 + 0.9 * 0 + 0.81 * 2, 0 + 0.9 * 2, 2.0, 1 + 0.9 * 4.0]  # episode ends after step 2
    assert torch.allclose(ret, torch.tensor(g))
    assert torch.allclose(adv, torch.tensor(g) - v)


def test_gae_lambda_zero_is_td_error():
    r, v = torch.tensor([1.0, 1.0]), torch.tensor([0.5, 0.5])
    adv, _ = compute_gae(r, v, torch.tensor([0, 0]), last_value=2.0, gamma=0.5, lam=0.0)
    assert torch.allclose(adv, torch.tensor([1 + 0.5 * 0.5 - 0.5, 1 + 0.5 * 2 - 0.5]))


def test_ppo_clip():
    lo = torch.zeros(4)
    ln = torch.log(torch.tensor([1.0, 1.5, 0.5, 1.1]))
    adv = torch.tensor([1.0, 1.0, -1.0, -2.0])
    loss, frac = ppo_clip_loss(ln, lo, adv, 0.2)
    expected = -torch.tensor([1.0, 1.2, -0.8, -2.2]).mean()
    assert torch.allclose(loss, expected) and torch.isclose(frac, torch.tensor(0.5))
