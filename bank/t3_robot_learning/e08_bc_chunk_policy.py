"""E08: behaviour cloning with action chunks, end to end: masked loss, fit, closed-loop rollout.

Inferred: "write a training script for a small policy from a blank file" + "a 90-min pipeline build"
(PI mini-project, HF take-home). Budget: 45 min.

Toy task (given): a point at pos must reach goal; obs = [pos (2), goal (2)]; the expert moves by
clip(goal - pos, -0.1, 0.1) per step. Success = within 0.05 of the goal at the end of the rollout.
"""
import numpy as np
import torch
from torch import nn


def expert_action(obs):
    """Given. obs: (..., 4) -> (..., 2)."""
    return np.clip(obs[..., 2:] - obs[..., :2], -0.1, 0.1)


def make_demos(n_episodes: int, horizon: int = 30, seed: int = 0):
    """Given. Returns (episode_index (N,), obs (N, 4), action (N, 2))."""
    rng = np.random.default_rng(seed)
    eps, obs, act = [], [], []
    for e in range(n_episodes):
        pos, goal = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
        for _ in range(horizon):
            o = np.concatenate([pos, goal])
            a = expert_action(o)
            eps.append(e), obs.append(o), act.append(a)
            pos = pos + a
    return np.array(eps), np.array(obs, np.float32), np.array(act, np.float32)


class ChunkMLP(nn.Module):
    """obs (B, obs_dim) -> actions (B, chunk, act_dim). Two hidden layers of `hidden`, ReLU."""

    def __init__(self, obs_dim: int, act_dim: int, chunk: int, hidden: int = 128):
        super().__init__()
        self.chunk, self.act_dim = chunk, act_dim
        # >>> SOLUTION
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, chunk * act_dim))
        # <<< SOLUTION

    def forward(self, obs):
        # >>> SOLUTION
        return self.net(obs).view(-1, self.chunk, self.act_dim)
        # <<< SOLUTION


def masked_l1(pred, target, pad):
    """pred, target: (B, chunk, A); pad: (B, chunk) bool, True = padded (ignore). Mean over kept elements."""
    # >>> SOLUTION
    keep = (~pad).unsqueeze(-1).float()  # (B, chunk, 1)
    return ((pred - target).abs() * keep).sum() / (keep.sum() * pred.shape[-1]).clamp(min=1)
    # <<< SOLUTION


def fit(policy, dataset, steps: int = 600, batch_size: int = 64, lr: float = 1e-3, seed: int = 0):
    """dataset: an EpisodeWindowDataset-like object with n_obs=1 (items: obs (1, D), action, action_pad).
    Adam, random minibatches (seeded). Returns the list of losses."""
    # >>> SOLUTION
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(dataset), (batch_size,), generator=g).tolist()
        items = [dataset[i] for i in idx]
        obs = torch.stack([it["obs"][-1] for it in items])
        act = torch.stack([it["action"] for it in items])
        pad = torch.stack([it["action_pad"] for it in items])
        loss = masked_l1(policy(obs), act, pad)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
    # <<< SOLUTION


@torch.no_grad()
def rollout_success(policy, starts, horizon: int = 30, exec_horizon: int = 4) -> float:
    """starts: (E, 4) initial obs. Closed loop, receding horizon: predict a chunk, execute its first
    exec_horizon actions, re-observe, repeat until `horizon` steps. Returns the success rate in [0, 1].
    Put the policy in eval mode."""
    # >>> SOLUTION
    policy.eval()
    obs = torch.as_tensor(starts, dtype=torch.float32).clone()
    t = 0
    while t < horizon:
        chunk = policy(obs)  # (E, chunk, 2)
        for k in range(min(exec_horizon, horizon - t)):
            obs[:, :2] += chunk[:, k]
            t += 1
    dist = (obs[:, :2] - obs[:, 2:]).norm(dim=-1)
    return float((dist < 0.05).float().mean())
    # <<< SOLUTION
