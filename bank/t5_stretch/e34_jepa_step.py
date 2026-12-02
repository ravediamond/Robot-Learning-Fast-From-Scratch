"""E34: an action-conditioned JEPA training step: online encoder + predictor, EMA target encoder, stop-gradient.

Stretch, for world-model roles (V-JEPA 2-AC / DINO-WM style; Uma's RE JD: "reproduce state-of-the-art world-model
baselines"). Budget: 30 min.
"""
import copy

import torch
import torch.nn.functional as F
from torch import nn


class WorldModel(nn.Module):
    """Given. encoder: obs -> z. predictor: (z, action) -> next z."""

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, z_dim))
        self.predictor = nn.Sequential(nn.Linear(z_dim + act_dim, 64), nn.ReLU(), nn.Linear(64, z_dim))

    def predict(self, obs, action):
        return self.predictor(torch.cat([self.encoder(obs), action], -1))


def make_target(encoder: nn.Module) -> nn.Module:
    """A frozen deep copy (no grads) to be updated only by EMA."""
    # >>> SOLUTION
    target = copy.deepcopy(encoder)
    for p in target.parameters():
        p.requires_grad_(False)
    return target
    # <<< SOLUTION


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """target <- tau * target + (1 - tau) * online, parameter by parameter."""
    # >>> SOLUTION
    for t, o in zip(target.parameters(), online.parameters()):
        t.mul_(tau).add_(o, alpha=1 - tau)
    # <<< SOLUTION


def jepa_loss(model: WorldModel, target: nn.Module, obs, action, next_obs):
    """MSE between the predicted next embedding and the TARGET encoder's embedding of next_obs (no gradient
    through the target)."""
    # >>> SOLUTION
    with torch.no_grad():
        z_next = target(next_obs)
    return F.mse_loss(model.predict(obs, action), z_next)
    # <<< SOLUTION


def train_step(model, target, opt, batch, tau: float = 0.99) -> float:
    """loss -> backward -> opt.step() -> EMA update of target from model.encoder. Returns the loss value."""
    # >>> SOLUTION
    loss = jepa_loss(model, target, *batch)
    opt.zero_grad()
    loss.backward()
    opt.step()
    ema_update(target, model.encoder, tau)
    return loss.item()
    # <<< SOLUTION
