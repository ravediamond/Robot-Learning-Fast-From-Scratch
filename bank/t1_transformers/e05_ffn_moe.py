"""E05: SwiGLU feed-forward and a top-k mixture-of-experts layer with a load-balancing loss.

Reported in the twist list "FFNs ... Mixture of Experts (MoE)" (Mistral; Mixtral is a top-2 MoE). Budget: 25 min.
"""
import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    """y = w2(silu(w1 x) * w3 x). All Linear without bias: w1, w3: d -> hidden, w2: hidden -> d."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        raise NotImplementedError("TODO")


class MoE(nn.Module):
    """Top-k routing.

    router: Linear(d, n_experts, bias=False). probs = softmax(router(x)) over experts.
    Each token keeps its top_k experts; their probs are renormalised to sum to 1; output = weighted sum of
    those experts' outputs.
    Aux loss (Switch / Mixtral style): f_i = (number of token->expert assignments to expert i) / (N * top_k),
    P_i = mean over tokens of probs[:, i], aux = n_experts * sum_i f_i * P_i. Equals 1 when perfectly uniform.
    """

    def __init__(self, d: int, hidden: int, n_experts: int, top_k: int):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(d, hidden) for _ in range(n_experts))

    def forward(self, x):
        """x: (B, T, D) -> (y (B, T, D), aux scalar)."""
        raise NotImplementedError("TODO")
