"""E25: LoRA for fine-tuning a pretrained VLA: adapter layer, merge, apply to named modules.

Inferred (fine-tuning SmolVLA / pi0 with LoRA is the default recipe on small GPUs). Budget: 20 min.
"""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * x A^T B^T. base frozen. A: (r, in) kaiming-uniform (a=sqrt(5)), B: (out, r) zeros,
    so the layer starts exactly equal to base."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base, self.scale = base, alpha / r
        raise NotImplementedError("TODO")

    def forward(self, x):
        raise NotImplementedError("TODO")

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """A plain nn.Linear with W + scale * B A (and the base bias): zero inference overhead."""
        raise NotImplementedError("TODO")


def apply_lora(model: nn.Module, target_suffixes, r: int = 8, alpha: float = 16.0) -> nn.Module:
    """Replace every nn.Linear whose qualified name ends with one of target_suffixes by a LoRALinear, in place.
    Then freeze every parameter of the model except the LoRA A and B. Returns the model."""
    raise NotImplementedError("TODO")
