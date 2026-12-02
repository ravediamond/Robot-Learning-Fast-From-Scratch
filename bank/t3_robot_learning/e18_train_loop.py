"""E18: the training loop: warmup + cosine, gradient accumulation, clipping by hand, exact checkpoint/resume.

Inferred standard (research report rank 7; NVIDIA rounds mention distributed training and debugging).
Budget: 40 min.

batch_fn(step) -> (x, y) is deterministic per step (so resume can be checked bit for bit).
"""
import math

import torch


def lr_at(step: int, base_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    """Linear warmup from base_lr / warmup at step 0 to base_lr at step warmup - 1, then cosine from base_lr
    (at step warmup) down to min_lr (at step total - 1). warmup may be 0."""
    # >>> SOLUTION
    if step < warmup:
        return base_lr * (step + 1) / warmup
    span = max(total - 1 - warmup, 1)
    progress = min((step - warmup) / span, 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
    # <<< SOLUTION


def clip_grad_norm(params, max_norm: float) -> float:
    """Global L2 norm over all grads; if above max_norm, scale every grad by max_norm / (norm + 1e-6).
    Returns the norm BEFORE clipping. No torch.nn.utils."""
    # >>> SOLUTION
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum(g.pow(2).sum() for g in grads))
    if total > max_norm:
        for g in grads:
            g.mul_(max_norm / (total + 1e-6))
    return float(total)
    # <<< SOLUTION


def train(model, batch_fn, loss_fn, total_steps: int, base_lr: float = 1e-2, warmup: int = 5, accum: int = 1,
          max_norm: float = 1.0, ckpt_path=None, save_at=None, resume: bool = False, stop_at=None):
    """One optimizer step = `accum` micro-batches: batch_fn(step * accum + j), j in 0..accum-1, each loss divided
    by accum. Optimizer: torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0); set the lr of
    the step from lr_at before optimizer.step(). Clip with clip_grad_norm after accumulation.
    If save_at is given, after finishing step save_at save {"model", "optim", "step", "rng"} to ckpt_path
    (step = number of finished steps). resume=True: load it and continue from there.
    stop_at: return early after this many finished steps (simulates a crash). Returns the list of losses
    (one per optimizer step, the sum of the micro-batch losses) of the steps run in this call."""
    # >>> SOLUTION
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0)
    start = 0
    if resume:
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        torch.set_rng_state(ck["rng"])
        start = ck["step"]
    losses = []
    for step in range(start, total_steps):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for j in range(accum):
            x, y = batch_fn(step * accum + j)
            loss = loss_fn(model(x), y) / accum
            loss.backward()
            total += loss.item()
        clip_grad_norm(list(model.parameters()), max_norm)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, base_lr, warmup, total_steps)
        opt.step()
        losses.append(total)
        done = step + 1
        if save_at is not None and done == save_at:
            torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": done,
                        "rng": torch.get_rng_state()}, ckpt_path)
        if stop_at is not None and done == stop_at:
            break
    return losses
    # <<< SOLUTION
