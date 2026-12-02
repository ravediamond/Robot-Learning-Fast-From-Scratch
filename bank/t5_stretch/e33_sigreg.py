"""E33: anti-collapse for JEPA world models: SIGReg (LeJEPA / LeWorldModel) and effective rank to measure collapse.

SIGReg pushes embeddings toward an isotropic Gaussian with random 1-D projections and the Epps-Pulley
characteristic-function test. (VICReg, the other classic regulariser, is a quiz question, not an exercise.)

Stretch, for Uma / AMI Labs world-model roles; it is the regulariser of the LeWM you run on your own arm.
Budget: 35 min.

Recipe (this repo's spec):
- M random directions: columns of a (D, M) Gaussian matrix from `generator`, each normalised to unit length.
- p = z @ dirs: (N, M) projections.
- t grid: torch.linspace(0, t_max, n_t). Empirical characteristic function per direction:
  re = mean_n cos(t p), im = mean_n sin(t p), shapes (n_t, M).
- err = (re - exp(-t^2 / 2))^2 + im^2; weight w(t) = exp(-t^2 / 2).
- statistic per direction = N * 2 * trapezoid(err * w, t) (factor 2: the integrand is even in t).
- loss = mean over directions.
"""
import torch


def sigreg(z, n_dirs: int = 64, t_max: float = 4.0, n_t: int = 33, generator=None):
    # >>> SOLUTION
    N, D = z.shape
    dirs = torch.randn(D, n_dirs, generator=generator, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    p = z @ dirs  # (N, M)
    t = torch.linspace(0, t_max, n_t, dtype=z.dtype)  # (n_t,)
    tp = t[:, None, None] * p[None]  # (n_t, N, M)
    re = torch.cos(tp).mean(1)  # (n_t, M)
    im = torch.sin(tp).mean(1)
    gauss = torch.exp(-t**2 / 2)[:, None]
    err = (re - gauss) ** 2 + im**2
    stat = N * 2 * torch.trapezoid(err * gauss, t, dim=0)  # (M,)
    return stat.mean()
    # <<< SOLUTION


def effective_rank(z) -> float:
    """exp(entropy of the normalised singular values of the CENTERED embeddings). 1 = collapsed to a line,
    D = isotropic."""
    # >>> SOLUTION
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))
    # <<< SOLUTION
