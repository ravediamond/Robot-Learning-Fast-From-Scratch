# Tier 1: transformers (Mistral's live round)

Why first: the only robot-learning coding round reported **verbatim** is Mistral's "implement multi-headed
self-attention from scratch (batched) + causal mask", plus "transformer from scratch (attention, blocks, basic
inference loop)". Every VLA is built from these parts. Target: E01 and E02 each under 25 min from a blank file.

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

### E02 · Tiny decoder with KV cache + greedy generation · 40 min · reported (Mistral "basic inference loop")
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

### E03 · Cross-entropy from scratch · 15 min · LLM-fundamentals quiz (Mistral)
**Stuck?** log_softmax = x − m − log Σ exp(x − m), m = row max. Label smoothing = (1−ε)·NLL + ε·mean over
classes of −log p. Mean over non-ignored positions only.

**Follow-ups:** 1. Loss at init for vocab 50257? 2. Why ignore_index for padding and not weight 0?
<details><summary>Answers</summary>

1. ln(50257) ≈ 10.8. If your step-0 loss is far from it, initialisation or the data is wrong.
2. Same effect, but ignore_index also removes them from the mean's denominator; zero weights with a plain mean
   would shrink the loss as padding grows.
</details>
