import torch
from torch import nn

from e21_flow_matching import euler_sample, fm_loss


def test_oracle_velocity_reaches_point():
    c = torch.tensor([[0.3, -0.2], [1.0, 0.5]])  # a (chunk=2, A=2) target

    def oracle(x, t, cond):  # exact velocity field when all data equals c
        return (c - x) / (1 - t).view(-1, 1, 1)

    out = euler_sample(oracle, None, (8, 2, 2), steps=10, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out, c.expand(8, 2, 2), atol=1e-5)


def test_loss_matches_manual():
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    x1 = torch.randn(4, 3, 2)
    model = lambda x, t, cond: x * 0.5 + t.view(-1, 1, 1)
    got = fm_loss(model, x1, None, g1)
    x0 = torch.randn(x1.shape, generator=g2)
    t = torch.rand(4, generator=g2).view(-1, 1, 1)
    xt = (1 - t) * x0 + t * x1
    ref = (model(xt, t.view(-1), None) - (x1 - x0)).pow(2).mean()
    assert torch.allclose(got, ref)


class Vel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x, t, cond):
        return self.net(torch.cat([x.view(-1, 1), t.view(-1, 1)], -1)).view(x.shape)


def test_learns_bimodal_where_mse_averages():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    model = Vel()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(1500):
        x1 = (torch.randint(0, 2, (256, 1, 1), generator=g) * 2 - 1).float()  # modes at -1 and +1
        loss = fm_loss(model, x1, None, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    s = euler_sample(model, None, (2000, 1, 1), steps=20, generator=g).flatten()
    near_mode = ((s.abs() - 1).abs() < 0.3).float().mean()
    assert near_mode > 0.8  # samples sit on the modes; MSE regression would predict 0, between them
    assert 0.3 < (s > 0).float().mean() < 0.7
