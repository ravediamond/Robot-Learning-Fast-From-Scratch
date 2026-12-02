"""E04: LayerNorm and RMSNorm from scratch.

Reported in the twist list "LayerNorm, RmsNorm" (Mistral). Budget: 10 min.
No F.layer_norm, no nn.RMSNorm.
"""
import torch
from torch import nn


class LayerNorm(nn.Module):
    """Normalise over the last dim. Parameters: weight (ones), bias (zeros). Biased variance (divide by D)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        # >>> SOLUTION
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias
        # <<< SOLUTION


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight. No mean subtraction, no bias."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        # >>> SOLUTION
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        # <<< SOLUTION
