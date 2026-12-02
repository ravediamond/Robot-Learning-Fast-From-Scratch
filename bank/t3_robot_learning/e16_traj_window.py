"""E16: trajectory window dataset: observation history + future action chunk, never crossing episodes.

Inferred, top data-role item (research report rank 10): this is LeRobot's delta_timestamps logic in miniature.
Budget: 30 min.

Data is flat and sorted by (episode, frame): episode_index (N,), obs (N, D), action (N, A).
Every frame i is one sample:
- obs: frames i - n_obs + 1 .. i of the SAME episode; before the episode start, repeat the episode's first
  frame. obs_pad (n_obs,) True where padded.
- action: actions i .. i + chunk - 1 of the same episode; past the episode end, repeat its last action.
  action_pad (chunk,) True where padded (the loss must ignore those).
No Python loop over N in __init__ beyond what numpy gives you; __getitem__ is O(n_obs + chunk).
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class EpisodeWindowDataset(Dataset):
    def __init__(self, episode_index, obs, action, n_obs: int = 2, chunk: int = 8):
        self.ep = np.asarray(episode_index)
        self.obs = torch.as_tensor(obs, dtype=torch.float32)
        self.action = torch.as_tensor(action, dtype=torch.float32)
        self.n_obs, self.chunk = n_obs, chunk
        raise NotImplementedError("TODO")

    def __len__(self) -> int:
        return len(self.ep)

    def __getitem__(self, i: int) -> dict:
        raise NotImplementedError("TODO")
