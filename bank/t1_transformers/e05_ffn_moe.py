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
        # >>> SOLUTION
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
        # <<< SOLUTION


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
        # >>> SOLUTION
        B, T, D = x.shape
        flat = x.reshape(-1, D)  # (N, D)
        probs = self.router(flat).softmax(-1)  # (N, E)
        w, idx = probs.topk(self.top_k, dim=-1)  # (N, k)
        w = w / w.sum(-1, keepdim=True)
        y = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)  # tokens routed to e, and in which slot
            if tok.numel():
                y.index_add_(0, tok, w[tok, slot, None] * expert(flat[tok]))
        counts = F.one_hot(idx, self.n_experts).sum(dim=(0, 1)).float()  # (E,)
        f = counts / (flat.shape[0] * self.top_k)
        aux = self.n_experts * (f * probs.mean(0)).sum()
        return y.view(B, T, D), aux
        # <<< SOLUTION
