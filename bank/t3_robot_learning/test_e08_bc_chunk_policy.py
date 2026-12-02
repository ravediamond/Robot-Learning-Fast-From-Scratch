import numpy as np
import torch

from e07_traj_window import EpisodeWindowDataset
from e08_bc_chunk_policy import ChunkMLP, fit, make_demos, masked_l1, rollout_success


def test_masked_l1_ignores_pads():
    pred = torch.zeros(1, 3, 2)
    target = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [100.0, 100.0]]])
    pad = torch.tensor([[False, False, True]])
    assert torch.isclose(masked_l1(pred, target, pad), torch.tensor(1.0))


def test_shapes():
    assert ChunkMLP(4, 2, 8)(torch.zeros(5, 4)).shape == (5, 8, 2)


class Hold(torch.nn.Module):
    def forward(self, obs):
        return torch.zeros(obs.shape[0], 8, 2)


def test_bc_beats_hold_in_closed_loop():
    torch.manual_seed(0)
    ep, obs, act = make_demos(200)
    ds = EpisodeWindowDataset(ep, obs, act, n_obs=1, chunk=8)
    policy = ChunkMLP(4, 2, 8)
    losses = fit(policy, ds, steps=800)
    assert np.mean(losses[-50:]) < 0.3 * np.mean(losses[:10])
    starts = make_demos(100, horizon=1, seed=99)[1]
    assert rollout_success(Hold(), starts) < 0.05
    assert rollout_success(policy, starts) > 0.7
    assert not policy.training
