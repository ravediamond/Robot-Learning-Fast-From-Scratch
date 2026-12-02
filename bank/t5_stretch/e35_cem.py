"""E35: cross-entropy method (CEM) planning over action sequences, e.g. in a learned latent space.

Stretch, for world-model roles (DINO-WM / V-JEPA 2-AC plan with CEM / MPC). Budget: 25 min.
"""
import torch


def cem_plan(cost_fn, horizon: int, act_dim: int, iters: int = 10, pop: int = 256, n_elite: int = 32,
             init_std: float = 1.0, low: float = -1.0, high: float = 1.0, generator=None):
    """cost_fn(actions (pop, horizon, act_dim)) -> (pop,) lower is better.
    Start from mean 0, std init_std. Each iteration: sample pop sequences, clamp to [low, high], score, refit mean
    and std on the n_elite best ONLY. Returns (mean (horizon, act_dim), best_cost_per_iter list)."""
    # >>> SOLUTION
    mean = torch.zeros(horizon, act_dim)
    std = torch.full((horizon, act_dim), init_std)
    history = []
    for _ in range(iters):
        samples = mean + std * torch.randn(pop, horizon, act_dim, generator=generator)
        samples = samples.clamp(low, high)
        cost = cost_fn(samples)
        elite = samples[cost.topk(n_elite, largest=False).indices]
        mean, std = elite.mean(0), elite.std(0) + 1e-6
        history.append(float(cost.min()))
    return mean, history
    # <<< SOLUTION
