# Quiz: LLM fundamentals and scaling (Mistral's quiz)

Reported: Mistral RE / AI engineer loops include a "Quiz on LLMs fundamentals and Scaling", and one candidate who
prepared for engineering got "pure LLM questions and maybe at most 3 engineering questions". Mistral robotics comes
from an LLM lab: expect this even for a robotics role. 60 seconds each.

## A. Architecture
1. Walk through a decoder-only transformer forward pass.
<details><summary>Answer</summary>Tokens → embeddings (+ positions) → L × [x + attn(norm x); x + MLP(norm x)] → final norm → LM
head → logits; causal mask; next-token CE.</details>


2. Multi-head: why several heads instead of one big one?
<details><summary>Answer</summary>Different subspaces / relations attended in parallel at the same cost; one head averages.</details>


3. Positional encodings: absolute, learned, sinusoidal, RoPE, ALiBi.
<details><summary>Answer</summary>Absolute/learned: per-position vectors, poor extrapolation. Sinusoidal: fixed. RoPE: rotate q/k,
relative positions, the default. ALiBi: linear distance bias on scores.</details>

4. Extending context length of a RoPE model.
<details><summary>Answer</summary>Position interpolation / NTK-aware scaling / YaRN (rescale frequencies), then fine-tune on long
sequences.</details>



5. Sliding-window attention (Mistral 7B).
<details><summary>Answer</summary>Each token attends to the last W tokens; stacking L layers gives an effective receptive field
~L·W; rolling KV cache of size W.</details>


6. Weight tying.
<details><summary>Answer</summary>Share the input embedding and the output projection; saves vocab × d params, often helps small
models.</details>


7. Linear attention / SSMs (Mamba): why, and the trade-off.
<details><summary>Answer</summary>Linear time in sequence length and constant-size state; weaker at exact recall / copying than
full attention; hybrids are common.</details>

## B. Tokenisation and data
8. BPE in two sentences; failure modes.
<details><summary>Answer</summary>Merge the most frequent symbol pairs until the vocab size is reached. Failure: digits and other
languages split badly, whitespace quirks, glitch tokens.</details>

9. Vocabulary size trade-off.
<details><summary>Answer</summary>Bigger: shorter sequences, bigger embedding/softmax, rarer tokens undertrained. Smaller: longer
sequences.</details>

10. Pretraining data pipeline steps.
<details><summary>Answer</summary>Crawl → extraction → language ID → quality filtering (heuristics, classifiers) → dedup (exact,
MinHash) → PII/toxicity filtering → mixture weighting → tokenisation and packing.</details>

11. Why deduplicate?
<details><summary>Answer</summary>Duplicates waste compute, cause memorisation and benchmark contamination, and skew the mixture.</details>

12. Sequence packing and the attention mask.
<details><summary>Answer</summary>Concatenate documents to fill the context; block-diagonal masks (or document-aware attention) to
stop cross-document attention; reset positions.</details>

## C. Training
13. Next-token loss: what is perplexity?
<details><summary>Answer</summary>exp(mean NLL per token): the effective branching factor.</details>

14. Learning-rate schedule for pretraining.
<details><summary>Answer</summary>Warmup then cosine to ~10% of peak, or warmup-stable-decay (WSD) which allows continued training
and cheap annealing.</details>

15. Training instabilities and fixes.
<details><summary>Answer</summary>Loss spikes: lower LR, warmup, gradient clipping, QK-norm, z-loss on logits, skip bad batches,
bf16 with fp32 master weights, restart from a checkpoint before the spike.</details>


16. Activation checkpointing.
<details><summary>Answer</summary>Store fewer activations and recompute them in the backward pass: trade ~30% compute for a lot of
memory.</details>

17. Data, tensor, pipeline, sequence, expert parallelism.
<details><summary>Answer</summary>DP splits the batch; FSDP/ZeRO shards states; TP splits matrices (intra-node, NVLink); PP
splits layers (bubbles); SP splits the sequence; EP spreads MoE experts.</details>

18. All-reduce: what is it and its cost?
<details><summary>Answer</summary>Sum gradients across ranks and give everyone the result; ring all-reduce moves ~2× the data size
per rank, independent of the number of ranks.</details>

19. MFU.
<details><summary>Answer</summary>Model FLOPs utilisation: achieved model FLOPs / peak hardware FLOPs; 40–60% is good for large
dense training.</details>


## D. Scaling
20. Kaplan vs Chinchilla scaling laws.
<details><summary>Answer</summary>Kaplan suggested growing params faster than data; Chinchilla showed compute-optimal ≈ equal
scaling, ~20 tokens per param.</details>

21. Why do labs train far beyond Chinchilla-optimal tokens?
<details><summary>Answer</summary>Inference cost: a smaller model trained longer is cheaper to serve for the same quality.</details>

22. Emergent abilities: real or metric artefact?
<details><summary>Answer</summary>Partly an artefact of discontinuous metrics (exact match); smooth metrics often show gradual
improvement.</details>

23. How do you predict the loss of a large run?
<details><summary>Answer</summary>Fit L(N, D) = E + A/N^α + B/D^β on small runs with the same recipe, extrapolate; validate on a
mid-size run.</details>

24. μP (maximal update parametrisation).
<details><summary>Answer</summary>A parametrisation where optimal hyperparameters (LR, init) transfer from small to large widths;
tune small, train big.</details>

## E. Inference


25. Batching for serving: continuous batching, paged attention.
<details><summary>Answer</summary>Add/remove requests every step instead of waiting for the batch (continuous batching); store KV in
pages to avoid fragmentation (vLLM).</details>

26. Quantisation: int8 / int4 weight-only, activation quant, trade-offs.
<details><summary>Answer</summary>Weight-only (GPTQ/AWQ) cuts memory and speeds decode; activation quant needs outlier handling;
quality drops at very low bits.</details>



## F. Post-training and alignment
27. SFT vs RLHF vs DPO.
<details><summary>Answer</summary>SFT imitates demonstrations. RLHF: reward model from preferences + PPO with a KL penalty. DPO:
direct preference loss, no reward model.</details>

28. Why the KL penalty in RLHF?
<details><summary>Answer</summary>Keeps the policy near the reference model: limits reward hacking and loss of fluency.</details>

29. Reward hacking in LLMs, and the robotics analogue.
<details><summary>Answer</summary>Exploiting reward model flaws (length, flattery). Robots: exploiting a success detector (hiding
the object from the camera).</details>

30. RL with verifiable rewards (reasoning models).
<details><summary>Answer</summary>Rewards from checkers (unit tests, math answers) instead of learned models; GRPO-style
group-relative advantages without a critic.</details>


## G. Evaluation
31. Benchmark contamination: how to check?
<details><summary>Answer</summary>N-gram overlap with the training set, canary strings, performance on fresh rewritten variants.</details>

32. Why is "LLM as a judge" risky, and how to control it?
<details><summary>Answer</summary>Position / length / self-preference biases; randomise order, calibrate against human labels, report
agreement. Same issues for VLM success judges on robots.</details>

33. Pass@k.
<details><summary>Answer</summary>Probability that at least one of k samples is correct; unbiased estimator from n ≥ k samples:
1 − C(n−c, k)/C(n, k).</details>

## H. Multimodal
34. How do VLMs connect vision to the LLM?
<details><summary>Answer</summary>Vision encoder (ViT/SigLIP) → projector (MLP) or resampler → visual tokens in the LLM sequence;
pixel shuffle to reduce token count (SmolVLM).</details>

35. SigLIP vs CLIP loss.
<details><summary>Answer</summary>CLIP: softmax contrastive over the batch. SigLIP: independent sigmoid per pair: no global
normalisation, works with smaller batches.</details>

36. Image token budget: why does it matter for VLAs?
<details><summary>Answer</summary>Tokens per image × cameras × history drive latency and memory; VLAs cut them (pixel shuffle,
fewer layers, lower resolution) to run at robot rates.</details>

37. Video tokens: tubelets / temporal compression.
<details><summary>Answer</summary>Patchify across 2 frames (tubelets) as in V-JEPA; or sample frames sparsely; compression is
essential for long videos.</details>
