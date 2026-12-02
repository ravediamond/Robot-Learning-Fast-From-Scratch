"""E02: a tiny decoder-only transformer with a KV cache, and a greedy generation loop.

Reported: Mistral ("basic inference loop"; "What is KV Cache?"). Budget: 40 min. This is the full round.

Model: token embedding + learned positions -> n_layers x [x + attn(ln1 x); x + mlp(ln2 x)] -> ln_f -> lm_head
(weight tied to the token embedding, no bias). Attention: causal, n_heads, qkv Linear(d, 3d), proj Linear(d, d).
MLP: Linear(d, 4d) -> GELU -> Linear(4d, d).

KV cache: a list with one (k, v) per layer, each (B, H, T_past, hd). forward() with a cache appends the new
keys/values and returns the new cache. A query at absolute position p may attend to keys 0..p.
You may use F.scaled_dot_product_attention (with an explicit bool attn_mask, True = attend).
"""
import torch
import torch.nn.functional as F
from torch import nn


class CachedSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, past=None):
        """x: (B, T_new, D), past: None or (k, v) each (B, H, T_past, hd). Returns (out (B, T_new, D), (k, v))."""
        # >>> SOLUTION
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in self.qkv(x).split(D, -1))
        if past is not None:
            k = torch.cat([past[0], k], dim=2)  # (B, H, T_past + T, hd)
            v = torch.cat([past[1], v], dim=2)
        T_all = k.shape[2]
        P = T_all - T
        # query i sits at absolute position P + i and may see keys j <= P + i
        mask = torch.arange(T_all, device=x.device)[None, :] <= (P + torch.arange(T, device=x.device))[:, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # (B, H, T, hd)
        return self.proj(out.transpose(1, 2).reshape(B, T, D)), (k, v)
        # <<< SOLUTION


class TinyDecoder(nn.Module):
    def __init__(self, vocab: int, d: int, n_heads: int, n_layers: int, max_T: int):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(max_T, d)
        self.ln1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.attn = nn.ModuleList(CachedSelfAttention(d, n_heads) for _ in range(n_layers))
        self.ln2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.wte.weight  # tied

    def forward(self, idx, cache=None):
        """idx: (B, T_new) token ids. cache: None or list of per-layer (k, v).
        Returns (logits (B, T_new, vocab), new_cache)."""
        # >>> SOLUTION
        B, T = idx.shape
        start = 0 if cache is None else cache[0][0].shape[2]
        pos = torch.arange(start, start + T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)[None]  # (B, T, D)
        new_cache = []
        for i in range(len(self.attn)):
            a, kv = self.attn[i](self.ln1[i](x), None if cache is None else cache[i])
            x = x + a
            x = x + self.mlp[i](self.ln2[i](x))
            new_cache.append(kv)
        return self.lm_head(self.ln_f(x)), new_cache
        # <<< SOLUTION


@torch.no_grad()
def generate_greedy(model: TinyDecoder, idx, max_new_tokens: int, use_cache: bool = True):
    """idx: (B, T0). Returns (B, T0 + max_new_tokens). With use_cache, the prompt is run once and each
    new step feeds ONE token. Without, each step re-runs the whole sequence."""
    # >>> SOLUTION
    if not use_cache:
        for _ in range(max_new_tokens):
            logits, _ = model(idx)
            idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        return idx
    logits, cache = model(idx)
    for _ in range(max_new_tokens):
        nxt = logits[:, -1].argmax(-1, keepdim=True)  # (B, 1)
        idx = torch.cat([idx, nxt], dim=1)
        logits, cache = model(nxt, cache)
    return idx
    # <<< SOLUTION
