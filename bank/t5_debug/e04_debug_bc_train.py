"""E04 (debug): fix the broken training script. A behaviour-cloning script with 7 planted bugs, each ONE line.
None of them crash: each one silently gives wrong numbers. That is the realistic kind.

Reported round type: NVIDIA research ("ML debugging"); "fix this training script" is the classic research-engineer
round. Budget: 40 min (the real format: 45 min, one script, several bugs).
Read the whole file first and say each suspicious line out loud with its symptom. Then use the tests.
For each fix, add `# BUG: <what it broke> / <how a real run would have shown it>`.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def split_episodes(episode_index, val_frac: float = 0.2, seed: int = 0):
    ep = np.asarray(episode_index)
    ids = np.unique(ep)
    rng = np.random.default_rng(seed)
    val_ids = rng.permutation(ids)[: max(1, int(len(ids) * val_frac))]
    val = np.isin(ep, val_ids)  #@bug val = rng.random(len(ep)) < val_frac
    return ~val, val


def prepare(obs, act, episode_index):
    """Returns a dict with normalised train/val tensors and the stats used."""
    tr, va = split_episodes(episode_index)
    mean, std = obs[tr].mean(0), obs[tr].std(0) + 1e-6  #@bug mean, std = obs.mean(0), obs.std(0) + 1e-6
    norm = lambda x: torch.as_tensor((x - mean) / std, dtype=torch.float32)
    return {"x_train": norm(obs[tr]), "y_train": torch.as_tensor(act[tr], dtype=torch.float32),
            "x_val": norm(obs[va]), "y_val": torch.as_tensor(act[va], dtype=torch.float32),
            "mean": mean, "std": std, "train_mask": tr, "val_mask": va}


def make_model(obs_dim, act_dim):
    return nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, act_dim))


def train_step(model, opt, x, y) -> float:
    """One step; returns the global grad norm (for logging)."""
    model.train()
    opt.zero_grad()  #@bug <deleted>
    loss = F.mse_loss(model(x), y)
    loss.backward()
    norm = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()))
    opt.step()
    return float(norm)


def train_accumulated(model, opt, batches, accum: int) -> None:
    """Gradient accumulation over `accum` micro-batches = one big batch of the same total size."""
    model.train()
    opt.zero_grad()
    for i, (x, y) in enumerate(batches):
        loss = F.mse_loss(model(x), y) / accum  #@bug loss = F.mse_loss(model(x), y)
        loss.backward()
        if (i + 1) % accum == 0:
            opt.step()
            opt.zero_grad()


@torch.no_grad()
def ema_update(ema_model, model, decay: float) -> None:
    """ema <- decay * ema + (1 - decay) * current (decay close to 1: slow average)."""
    for e, p in zip(ema_model.parameters(), model.parameters()):
        e.mul_(decay).add_(p, alpha=1 - decay)  #@bug e.mul_(1 - decay).add_(p, alpha=decay)


@torch.no_grad()
def evaluate(model, x, y) -> float:
    model.eval()  #@bug model.train()
    out = F.mse_loss(model(x), y).item()
    model.train()
    return out


def save(path, model, opt, step: int) -> None:
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, path)  #@bug torch.save({"model": model.state_dict(), "step": step}, path)


def load(path, model, opt) -> int:
    ck = torch.load(path, weights_only=False)
    model.load_state_dict(ck["model"])
    if "opt" in ck:
        opt.load_state_dict(ck["opt"])
    return ck["step"]
