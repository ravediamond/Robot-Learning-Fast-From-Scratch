# Tier 3: robot-learning implementations (25% of your time)

Honest status: no candidate report found asks these LIVE. They are recommended on relevance (job descriptions at
PI, Uma, HF LeRobot; the research and project-discussion rounds), not on reported frequency. They are also the code
you must be able to read when you check Claude Code's work on your Orin. E16–E19 together are a mini take-home.
E23–E24 are your differentiator: nobody else in the loop will have them cold.

Run: `uv run pytest bank/t3_robot_learning -k e16`

---

### E16 · Trajectory window dataset (obs history + action chunk) · 30 min
**Stuck?** Precompute each frame's episode start/end once: change points `np.flatnonzero(np.diff(ep)) + 1`, then
`np.repeat` starts/ends by episode length. In `__getitem__`, build index ranges, record which fall outside
[start, end), clip them into it.

**Follow-ups:** 1. Why pad at the end instead of dropping the last frames? 2. What is LeRobot's
`delta_timestamps`? 3. Video-backed dataset: where is the bottleneck?
<details><summary>Answers</summary>

1. Dropping removes every episode ending, exactly where tasks finish (release, place). Padding + a mask keeps them.
2. Per key, a list of time offsets (e.g. action: [0, 1/30, …]); the dataset looks up the frames at those times
   with a tolerance and returns `<key>_is_pad`.
3. Video decoding (CPU), random access in compressed video; fix with more workers, GPU decode, chunked/sharded
   storage, decoding once per window not per frame.
</details>

---

### E17 · Episode-level split + normaliser as buffers · 20 min
**Stuck?** `np.isin(ep, val_ids)`. `register_buffer` for stats. min-max: 2(x − min)/(max − min) − 1, guard
constant features.

**Follow-ups:** 1. Frame-level random split: what happens to your metrics? 2. Why buffers? 3. mean/std vs min-max
for actions with a diffusion/flow head?
<details><summary>Answers</summary>

1. Neighbouring frames are near-duplicates → val ≈ train → optimistic val loss; you pick the wrong checkpoint.
2. They are saved in the checkpoint and move with `.to(device)`; stats in a separate JSON get lost or mismatched
   on the robot. Not parameters: the optimizer must not touch them.
3. Min-max to [−1, 1] keeps targets bounded, matching the noise scale and allowing clipping; mean/std can leave
   outliers at ±5σ.
</details>

---

### E18 · Training loop: warmup + cosine, accumulation, clipping, exact resume · 40 min
**Stuck?** Accumulation: divide each micro-batch loss by accum, zero grads once per optimizer step. Clip AFTER
the accumulation, BEFORE `opt.step()`. Exact resume needs model + optimizer state + step + RNG state.

**Follow-ups:** 1. Why warmup with Adam? 2. What else must a checkpoint hold for multi-GPU / data-loader resume?
3. bf16 vs fp16?
<details><summary>Answers</summary>

1. Adam's second-moment estimate is noisy in the first steps → huge effective steps; warmup keeps updates small
   until it settles (and avoids early divergence at large batch).
2. LR scheduler state, the sampler position / epoch and data-loader seed, per-rank RNG, AMP grad-scaler state,
   EMA weights, config + code version.
3. bf16 has fp32's exponent range (no loss scaling needed) and fewer mantissa bits; fp16 has more precision but
   overflows/underflows, so it needs a grad scaler.
</details>

---

### E19 · BC with action chunks, end to end (loss, fit, closed-loop eval) · 45 min
**Stuck?** Masked L1: multiply by (1 − pad), divide by the number of kept elements. Rollout: predict a chunk,
execute `exec_horizon` actions, re-observe. Call `policy.eval()`.

**Follow-ups:** 1. Why chunks at all? 2. Val loss goes down, success rate does not: why? 3. L1 vs MSE?
<details><summary>Answers</summary>

1. Fewer decisions per episode → less compounding error; temporally consistent actions; handles pauses and
   non-Markovian demos (ACT paper).
2. Open-loop loss on expert states ≠ closed-loop success: covariate shift (the policy visits states the expert
   never did), multimodality averaged away, small errors at critical moments (grasp). Always evaluate in closed loop.
3. L1 is the median (less pulled by outliers, sharper); MSE is the mean (averages modes). ACT uses L1.
</details>

---

### E20 · ACT pieces: CVAE loss + temporal ensembling · 30 min
**Stuck?** z = μ + exp(½ logvar)·ε. KL = −½ Σ (1 + logvar − μ² − exp logvar), sum over latent, mean over batch.
Ensembling: keep (step predicted, chunk) pairs; at step t use row t − s of each chunk still covering t; weight
exp(−k·i), i = 0 the oldest; drop chunks older than chunk_len.

**Follow-ups:** 1. Why a CVAE in ACT? 2. What is z at inference? 3. β too high / too low? 4. Cost of temporal
ensembling? 5. vs real-time chunking (RTC)?
<details><summary>Answers</summary>

1. Human demos are multimodal and noisy; z captures the "style" so the decoder does not average.
2. Zero (the prior mean): deterministic policy at test time.
3. High: z ignored (posterior = prior) → plain BC. Low: z encodes too much, prior samples at test time are off.
4. Inference EVERY control step (no latency hiding), and smoothing that can blur a decisive action.
5. RTC runs inference asynchronously and inpaints the new chunk to agree with the actions already committed (guided
   flow sampling): smooth, no averaging of modes, latency hidden (E31).
</details>

---

### E21 · Flow matching: loss + Euler sampler · 25 min · the pi0 / SmolVLA head
**Stuck?** x_t = (1 − t) x0 + t x1, target x1 − x0. Euler: x += dt · v(x, t), t from 0 to 1. The test shows
the point: on two modes, samples land ON the modes; MSE regression would predict their average.

**Follow-ups:** 1. Flow vs diffusion in one sentence. 2. Why does 1 Euler step collapse to the mean?
3. pi0's time convention and time sampling?
<details><summary>Answers</summary>

1. Same family (learn a transport from noise to data), but flow matching regresses a velocity along straight
   paths: simpler loss, fewer steps (~10).
2. The learned velocity at t = 0 is E[x1 − x0 | x0] → one step lands on E[x1]: the mean, between modes.
3. pi0 uses τ = 1 for noise, 0 for data (reversed), and samples τ from a Beta distribution weighted toward
   noisier times.
</details>

---

### E22 · Action tokenizers: uniform bins and DCT (FAST) · 25 min
**Stuck?** Bins: clip, floor((a − low)/width), clamp to n − 1, decode at centres. FAST: DCT-II along time per
dimension, scale, round; BPE on the result in the real method.

**Follow-ups:** 1. Why do naive per-step bins fail at high frequency? 2. Tokens vs continuous head?
<details><summary>Answers</summary>

1. At 50 Hz consecutive actions are almost identical: the next token is nearly a copy, the learning signal per
   token is tiny, and sequences get long. DCT concentrates the information in a few coefficients.
2. Tokens: reuse the LM head and cross-entropy, autoregressive (slow decode, quantisation error). Continuous
   (flow/diffusion): precise, fast chunk generation, needs a separate head.
</details>

---

### E23 · Wilson, Fisher exact, trials needed · 30 min
**Stuck?** Wilson centre (p + z²/2n)/(1 + z²/n), half-width z√(p(1−p)/n + z²/4n²)/(1 + z²/n). Fisher: condition
on total successes, hypergeometric pmf with `math.comb`, sum tables with pmf ≤ observed.

**Follow-ups:** 1. Why not the normal (Wald) interval at n = 10? 2. "Policy B got 9/10, A got 6/10, B is better":
your reply. 3. What is the unit of resampling, and why?
<details><summary>Answers</summary>

1. At p near 0 or 1 Wald gives zero width or goes outside [0, 1]; its coverage is far below 95% at small n.
2. Fisher p ≈ 0.30; Wilson intervals overlap widely. Not significant: either run ~40+ trials each, or switch to
   a paired design (E24), which needs fewer.
3. The episode (or the start condition): frames inside an episode are correlated; resampling frames fakes a huge
   n and shrinks the interval.
</details>

---

### E24 · Paired tests: McNemar, paired bootstrap, Holm · 25 min
**Stuck?** Bootstrap: `rng.integers(0, n, (n_boot, n))` indexes STARTS, used for a and b together, then mean along
axis 1. Only discordant pairs carry information. Exact McNemar = two-sided binomial test of n10 out of
n10 + n01 at p = 0.5. Holm: sort p-values, compare the i-th smallest with α/(m − i), stop at the first failure.

**Follow-ups:** 1. Why paired beats unpaired on a robot. 2. Four checkpoints compared pairwise: what goes wrong
without Holm? 3. How do you keep the starts truly identical?
<details><summary>Answers</summary>

1. Start difficulty is shared noise; pairing cancels it, so the same n gives a narrower interval (the test shows it).
2. Six comparisons at α = 0.05 → ~26% chance of at least one false "win".
3. Marked start poses / a fixture, a reset protocol, a counterbalanced order (ABBA) against drift (battery,
   lighting), a blind operator.
</details>

---

### E25 · LoRA: adapter, merge, apply · 20 min
**Stuck?** B starts at zero so the output starts equal to the base. Merge: W + (α/r)·B·A. Replace modules with
`setattr(parent, child_name, …)` while walking `named_modules()`.

**Follow-ups:** 1. Full fine-tune vs LoRA for a VLA on 50 demos? 2. Which modules to target? 3. What does
fine-tuning SmolVLA on your SO-101 data actually change?
<details><summary>Answers</summary>

1. LoRA: less memory (no optimizer state for the base), less overfitting/forgetting on tiny data; full FT can win
   with more data and a new embodiment (new action space).
2. Attention q/v (classic), often all linear layers in the action expert; the new action/state projections are
   usually trained fully.
3. SmolVLA's default recipe freezes the vision encoder and trains the action expert (and projections): the
   embodiment mapping, not the VLM's knowledge.
</details>
