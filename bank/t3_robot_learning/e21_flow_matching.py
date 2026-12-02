"""E21: flow-matching action head: rectified-flow loss and Euler sampler over an action chunk.

Inferred, highest-value robot item (research report rank 9; pi0 / SmolVLA action experts). Budget: 25 min.
Convention here: t = 0 is noise, t = 1 is data. x_t = (1 - t) x0 + t x1, x0 ~ N(0, I), x1 = data.
Target velocity: x1 - x0. model(x_t, t, cond) -> velocity, t: (B,) float in [0, 1).
(pi0 uses the opposite time direction; know both.)
"""
import torch


def fm_loss(model, x1, cond, generator=None):
    """x1: (B, chunk, A). t ~ Uniform[0, 1). MSE between predicted and target velocity."""
    # >>> SOLUTION
    B = x1.shape[0]
    x0 = torch.randn(x1.shape, generator=generator)
    t = torch.rand(B, generator=generator)
    tb = t.view(-1, *([1] * (x1.dim() - 1)))
    xt = (1 - tb) * x0 + tb * x1
    return (model(xt, t, cond) - (x1 - x0)).pow(2).mean()
    # <<< SOLUTION


@torch.no_grad()
def euler_sample(model, cond, shape, steps: int = 10, generator=None):
    """Integrate dx/dt = v from t = 0 (x ~ N(0, I)) to t = 1 with `steps` uniform Euler steps."""
    # >>> SOLUTION
    x = torch.randn(shape, generator=generator)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((shape[0],), i * dt)
        x = x + dt * model(x, t, cond)
    return x
    # <<< SOLUTION
