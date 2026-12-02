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
        # >>> SOLUTION
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # <<< SOLUTION

    def forward(self, x):
        # >>> SOLUTION
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T
        # <<< SOLUTION

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """A plain nn.Linear with W + scale * B A (and the base bias): zero inference overhead."""
        # >>> SOLUTION
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        out.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
        if self.base.bias is not None:
            out.bias.copy_(self.base.bias)
        return out
        # <<< SOLUTION


def apply_lora(model: nn.Module, target_suffixes, r: int = 8, alpha: float = 16.0) -> nn.Module:
    """Replace every nn.Linear whose qualified name ends with one of target_suffixes by a LoRALinear, in place.
    Then freeze every parameter of the model except the LoRA A and B. Returns the model."""
    # >>> SOLUTION
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(s) for s in target_suffixes):
                setattr(module, child_name, LoRALinear(child, r, alpha))
    for n, p in model.named_parameters():
        p.requires_grad_(n.endswith(".A") or n.endswith(".B"))
    return model
    # <<< SOLUTION
