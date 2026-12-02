import numpy as np
import torch
from torch.utils.data import DataLoader

from e07_traj_window import EpisodeWindowDataset


def _data():
    ep = np.array([0] * 5 + [1] * 3 + [2] * 1)
    frame = np.arange(len(ep))
    obs = np.stack([frame, ep], 1).astype(float)  # obs[:, 0] = global row
    act = (frame * 10.0)[:, None]
    return ep, obs, act


def test_middle_sample():
    ds = EpisodeWindowDataset(*_data(), n_obs=2, chunk=3)
    s = ds[2]
    assert s["obs"][:, 0].tolist() == [1, 2] and not s["obs_pad"].any()
    assert s["action"][:, 0].tolist() == [20, 30, 40] and not s["action_pad"].any()


def test_episode_start_and_end_padding():
    ds = EpisodeWindowDataset(*_data(), n_obs=3, chunk=4)
    s = ds[5]  # first frame of episode 1
    assert s["obs"][:, 0].tolist() == [5, 5, 5] and s["obs_pad"].tolist() == [True, True, False]
    assert s["action"][:, 0].tolist() == [50, 60, 70, 70] and s["action_pad"].tolist() == [False, False, False, True]
    s = ds[4]  # last frame of episode 0: must not leak into episode 1
    assert s["action"][:, 0].tolist() == [40, 40, 40, 40]
    assert s["action_pad"].tolist() == [False, True, True, True]


def test_single_frame_episode():
    ds = EpisodeWindowDataset(*_data(), n_obs=2, chunk=2)
    s = ds[8]
    assert s["obs"][:, 0].tolist() == [8, 8] and s["action"][:, 0].tolist() == [80, 80]


def test_never_crosses_episode():
    ep, obs, act = _data()
    ds = EpisodeWindowDataset(ep, obs, act, n_obs=4, chunk=6)
    for i in range(len(ds)):
        s = ds[i]
        assert (s["obs"][:, 1] == ep[i]).all()
        rows = (s["action"][:, 0] / 10).long().numpy()
        assert (ep[rows] == ep[i]).all()


def test_batches_through_loader():
    ds = EpisodeWindowDataset(*_data(), n_obs=2, chunk=3)
    b = next(iter(DataLoader(ds, batch_size=4)))
    assert b["obs"].shape == (4, 2, 2) and b["action"].shape == (4, 3, 1) and b["action_pad"].dtype == torch.bool
