import torch

from e35_cem import cem_plan


def test_quadratic_optimum():
    target = torch.tensor([[0.3, -0.5], [0.1, 0.7], [-0.4, 0.0]])
    cost = lambda a: (a - target).pow(2).sum(dim=(1, 2))
    mean, hist = cem_plan(cost, 3, 2, iters=15, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(mean, target, atol=0.05)
    assert hist[-1] < hist[0]


def test_respects_bounds():
    cost = lambda a: (a - 5.0).pow(2).sum(dim=(1, 2))  # optimum outside the box
    mean, _ = cem_plan(cost, 2, 1, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(mean, torch.ones(2, 1), atol=1e-3)


def test_latent_goal_reaching():
    z0, goal = torch.zeros(2), torch.tensor([1.5, -1.0])

    def rollout_cost(a):  # latent dynamics z' = z + 0.5 a; cost on the final latent only
        z = z0 + 0.5 * a.sum(1)
        return (z - goal).pow(2).sum(-1)

    mean, _ = cem_plan(rollout_cost, 5, 2, iters=12, generator=torch.Generator().manual_seed(2))
    assert (z0 + 0.5 * mean.sum(0) - goal).norm() < 0.05
