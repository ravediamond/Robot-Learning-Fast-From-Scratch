# Tier 1: transformers and LLM internals (30% of your time)

Why first: the only robot-learning coding round reported **verbatim** is Mistral's "implement multi-headed
self-attention from scratch (batched) + causal mask", plus "transformer from scratch (attention, blocks, basic
inference loop)". Every VLA is built from these parts. Target: E01 and E06 each under 25 min from a blank file.

Run one exercise: `uv run pytest bank/t1_transformers -k e01`

---

### E01 · Multi-head self-attention, causal + padding · 25 min · reported (Mistral, verbatim)
**Do:** `causal_mask`, `scaled_dot_product` (fully masked rows give 0, not NaN), `MultiHeadSelfAttention.forward`.

**Stuck? read this.** scores = q kᵀ / √d_h, shape (B, H, Tq, Tk). Mask BEFORE softmax with −inf, softmax over
the last dim (keys). Heads split the channel dim: (B, T, D) → view (B, T, H, Dh) → transpose to (B, H, T, Dh).
Merge back with transpose then reshape (reshape, not view: the tensor is no longer contiguous). Combining masks:
causal (1, 1, T, T) & padding (B, 1, 1, T) broadcasts to (B, 1, T, T).

**Variant to do once green (5 min, same file, scratch copy):** cross-attention: queries from action tokens
(B, Tq, d), keys/values from VLM tokens (B, Tk, d), padding mask on the context only, no causal mask. That is how a
VLA action expert (pi0, SmolVLA, GR00T) reads the VLM. Watch the mask convention: `F.scaled_dot_product_attention`
bool mask True = attend; `nn.MultiheadAttention` `key_padding_mask` True = ignore.

**Follow-ups (say them out loud, then check):**
1. Why divide by √d_h?
2. What is the memory and compute cost in T? What changes with FlashAttention?
3. Why does `view` fail after `transpose`?
4. A padded query row: what should its output be, and does it matter?
5. pi0 / SmolVLA: how does the action expert see the VLM, and why can the VLM prefix be cached across the
   flow-matching denoising steps?

<details><summary>Answers</summary>

1. q·k is a sum of d_h products with variance ~d_h; without scaling, logits grow with d_h, softmax saturates,
   gradients vanish. Dividing keeps logit variance ~1.
2. O(T²) memory for the score matrix and O(T² d) compute. FlashAttention keeps O(T²) compute but tiles the
   computation in SRAM with an online softmax, so memory is O(T) and it is faster (IO-bound → fewer HBM reads).
3. `transpose` changes strides without moving data; `view` needs a contiguous layout. Use `reshape` or
   `.contiguous().view`.
4. Anything finite; the loss must mask it out. NaNs are the real danger: one NaN row poisons the gradients of
   the whole batch.
5. A smaller action-expert transformer attends to the VLM's keys/values (pi0: shared attention with a block-causal
   mask; SmolVLA: interleaved cross- and self-attention layers). The prefix (images + text + state) does not change
   across denoising steps, only the noisy action tokens do: compute its keys/values once, reuse them for all ~10 steps.
</details>

---

### E02 · Grouped-query attention (GQA / MQA) + KV-cache memory · 20 min · reported twist (Mistral)
**Do:** GQA forward with `repeat_interleave`; `kv_cache_bytes`.

**Stuck?** n_heads query heads share n_kv_heads key/value heads; group size g = n_heads / n_kv_heads; query head
h uses kv head h // g. `repeat_interleave(g, dim=1)` on (B, Hkv, T, hd) gives exactly that mapping
(`repeat` would give h % Hkv: wrong). Cache bytes = 2 (K and V) × layers × kv_heads × head_dim × tokens × batch × bytes.

**Follow-ups:**
1. Why does GQA exist if it barely changes the parameter count?
2. MQA vs GQA vs MHA: quality vs speed?
3. KV cache of a 7B model with 32 kv heads vs 8 kv heads at 32k context?

<details><summary>Answers</summary>

1. Decoding is memory-bandwidth bound: every new token reads the whole KV cache. Fewer kv heads → smaller cache →
   faster decode and bigger batches. Parameters are a side effect.
2. MQA (1 kv head) is fastest but loses quality and training stability; GQA (e.g. 8) recovers almost all MHA quality.
3. 2 × 32 layers × kv × 128 × 32768 × 2 bytes: 16 GiB with 32 kv heads, 4 GiB with 8. Per sequence.
</details>

---

### E03 · Rotary position embeddings · 20 min · reported twist (Mistral)
**Do:** `rope_cache`, `apply_rope` with the rotate-half pairing and a position offset.

**Stuck?** Treat pair (x_i, x_{i+m}) as a complex number and multiply by e^{i·pos·θ_i}:
(x1 cos − x2 sin, x1 sin + x2 cos). θ_i = base^(−2i/d). With a KV cache, a new token at absolute position P must
use angle P, hence the offset.

**Follow-ups:**
1. Why does RoPE encode relative position?
2. Apply it to q and k only, or also v? Why?
3. Interleaved vs rotate-half convention: what breaks if you load weights trained with the other one?

<details><summary>Answers</summary>

1. ⟨R_m q, R_n k⟩ = ⟨q, R_{n−m} k⟩: rotations compose, so the score depends only on n − m.
2. q and k only: position should change WHO you attend to, not the content you copy.
3. The pairs differ (2i, 2i+1) vs (i, i+m): the model silently degrades (no crash). HF LLaMA checkpoints permute the
   q/k weights to match rotate-half.
</details>

---

### E04 · LayerNorm and RMSNorm · 10 min · reported twist (Mistral)
**Stuck?** LayerNorm: mean and BIASED variance over the last dim, then affine. RMSNorm: no centring, no bias.

**Follow-ups:** 1. Why LayerNorm and not BatchNorm in transformers and policies? 2. Pre-norm vs post-norm?
<details><summary>Answers</summary>

1. BatchNorm depends on batch statistics: breaks with batch size 1 at inference, variable-length sequences, and
   train/eval mismatch on a robot. LayerNorm is per token.
2. Pre-norm keeps a clean residual path → stable deep training without warmup tricks; post-norm can reach slightly
   better quality but is harder to train. GPT-2 onward and almost all VLAs are pre-norm.
</details>

---

### E05 · SwiGLU FFN and top-k MoE with load balancing · 25 min · reported twist (Mistral, Mixtral)
**Stuck?** Route: softmax over experts, take top-k, renormalise the k weights. Dispatch with
`(idx == e).nonzero()` per expert and `index_add_` back. Aux loss = E × Σ f_i P_i: f is not differentiable, P is,
so the gradient pushes router probability away from overloaded experts.

**Follow-ups:** 1. Why the aux loss? 2. Total vs active parameters of Mixtral 8x7B? 3. What is expert capacity?
<details><summary>Answers</summary>

1. Without it the router collapses onto a few experts (rich get richer); the others never train.
2. ~47B total, ~13B active per token (2 of 8 experts; attention is shared).
3. A per-expert token budget per batch (capacity factor × tokens / experts); overflow tokens are dropped or sent
   through the residual. Needed for static shapes on accelerators.
</details>

---

### E06 · Tiny decoder with KV cache + greedy generation · 40 min · reported (Mistral "basic inference loop")
**Do:** cached attention with a correct mask for T_new > 1, positions offset by the cache length, generation that
feeds ONE token per step.

**Stuck?** Query i of the new chunk sits at absolute position P + i (P = cached length) and may see keys j ≤ P + i:
`mask = arange(T_all)[None] <= (P + arange(T))[:, None]`. Positions for the embedding: arange(P, P + T).

**Follow-ups:** 1. Decode cost per token with and without cache? 2. Why is prefill compute-bound and decode
memory-bound? 3. Pre-allocated cache vs `torch.cat`? 4. Speculative decoding in two sentences.
<details><summary>Answers</summary>

1. Without: re-run O(T) tokens each step → O(T²) per token for attention, O(T) for MLPs. With: O(T) attention
   reads, O(1) MLP.
2. Prefill does big matmuls over many tokens (high arithmetic intensity); decode does matrix-vector products and
   reads all weights + cache per token.
3. `cat` re-allocates and copies every step (O(T²) total copy); pre-allocate (B, H, T_max, hd) and write in place.
4. A small draft model proposes k tokens; the big model scores them in one pass and accepts the longest prefix
   that matches its distribution (rejection sampling keeps outputs exact).
</details>

---

### E07 · Temperature, top-k, top-p · 15 min · reported (part of the inference loop)
**Stuck?** Top-p: sort descending, cumulative softmax, remove a token if the mass BEFORE it already ≥ p, keep the
first always, scatter back. Temperature divides logits, never probabilities.

**Follow-ups:** 1. Temperature → 0 and → ∞? 2. For VLA action tokens, would you sample or argmax?
<details><summary>Answers</summary>

1. → 0: argmax; → ∞: uniform.
2. Usually argmax (or low temperature): sampling discrete action bins adds jitter on the robot. Diversity for
   exploration or best-of-N is the exception.
</details>

---

### E08 · Cross-entropy from scratch · 15 min · LLM-fundamentals quiz (Mistral)
**Stuck?** log_softmax = x − m − log Σ exp(x − m), m = row max. Label smoothing = (1−ε)·NLL + ε·mean over
classes of −log p. Mean over non-ignored positions only.

**Follow-ups:** 1. Loss at init for vocab 50257? 2. Why ignore_index for padding and not weight 0?
<details><summary>Answers</summary>

1. ln(50257) ≈ 10.8. If your step-0 loss is far from it, initialisation or the data is wrong.
2. Same effect, but ignore_index also removes them from the mean's denominator; zero weights with a plain mean
   would shrink the loss as padding grows.
</details>
