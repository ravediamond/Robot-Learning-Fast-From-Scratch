"""E32: DDPM for action chunks: schedule, forward noising, epsilon loss, ancestral sampler.

Inferred, high value (research report rank 9; Diffusion Policy is a LeRobot baseline). Budget: 35 min.
Timesteps t in 0..T-1. alpha_t = 1 - beta_t, abar_t = prod_{s<=t} alpha_s.
model(x_t, t, cond) predicts epsilon. t is passed as a long tensor (B,).
"""
import torch


def linear_betas(T: int, beta_1: float = 1e-4, beta_T: float = 0.02):
    # >>> SOLUTION
    return torch.linspace(beta_1, beta_T, T)
    # <<< SOLUTION


def q_sample(x0, t, noise, abar):
    """x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) noise. x0: (B, ...), t: (B,) long."""
    # >>> SOLUTION
    a = abar[t].view(-1, *([1] * (x0.dim() - 1)))
    return a.sqrt() * x0 + (1 - a).sqrt() * noise
    # <<< SOLUTION


def ddpm_loss(model, x0, cond, abar, generator=None):
    """t ~ Uniform{0..T-1}, noise ~ N(0, I); MSE between model(x_t, t, cond) and the noise."""
    # >>> SOLUTION
    B, T = x0.shape[0], abar.shape[0]
    t = torch.randint(0, T, (B,), generator=generator)
    noise = torch.randn(x0.shape, generator=generator)
    return (model(q_sample(x0, t, noise, abar), t, cond) - noise).pow(2).mean()
    # <<< SOLUTION


@torch.no_grad()
def p_sample_loop(model, cond, shape, betas, generator=None):
    """Ancestral sampling from x_{T-1} ~ N(0, I) down to x_0:
    mean = (x_t - beta_t / sqrt(1 - abar_t) * eps) / sqrt(alpha_t);
    x_{t-1} = mean + sqrt(beta_tilde_t) z with beta_tilde_t = beta_t (1 - abar_{t-1}) / (1 - abar_t), no noise at t = 0."""
    # >>> SOLUTION
    alphas = 1 - betas
    abar = alphas.cumprod(0)
    x = torch.randn(shape, generator=generator)
    for t in reversed(range(len(betas))):
        tt = torch.full((shape[0],), t, dtype=torch.long)
        eps = model(x, tt, cond)
        mean = (x - betas[t] / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            var = betas[t] * (1 - abar[t - 1]) / (1 - abar[t])
            x = mean + var.sqrt() * torch.randn(shape, generator=generator)
        else:
            x = mean
    return x
    # <<< SOLUTION
