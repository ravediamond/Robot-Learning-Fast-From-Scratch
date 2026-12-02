# Tier 3: robot learning: data, policies, evaluation

Honest status: no candidate report found asks these LIVE. They are recommended on relevance (job descriptions at
PI, Uma, HF LeRobot; the research and project-discussion rounds), not on reported frequency. They are also the code
you must be able to read when you check Claude Code's work on your Orin. E07–E08 together are a mini take-home.
E10–E11 are your differentiator: nobody else in the loop will have them cold.

Run: `uv run pytest bank/t3_robot_learning -k e07`

---

### E07 · Trajectory window dataset (obs history + action chunk) · 30 min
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

### E08 · BC with action chunks, end to end (loss, fit, closed-loop eval) · 45 min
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

### E09 · Flow matching: loss + Euler sampler · 25 min · the pi0 / SmolVLA head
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

### E10 · Wilson, Fisher exact, trials needed · 30 min
**Stuck?** Wilson centre (p + z²/2n)/(1 + z²/n), half-width z√(p(1−p)/n + z²/4n²)/(1 + z²/n). Fisher: condition
on total successes, hypergeometric pmf with `math.comb`, sum tables with pmf ≤ observed.

**Follow-ups:** 1. Why not the normal (Wald) interval at n = 10? 2. "Policy B got 9/10, A got 6/10, B is better":
your reply. 3. What is the unit of resampling, and why?
<details><summary>Answers</summary>

1. At p near 0 or 1 Wald gives zero width or goes outside [0, 1]; its coverage is far below 95% at small n.
2. Fisher p ≈ 0.30; Wilson intervals overlap widely. Not significant: either run ~40+ trials each, or switch to
   a paired design (E11), which needs fewer.
3. The episode (or the start condition): frames inside an episode are correlated; resampling frames fakes a huge
   n and shrinks the interval.
</details>

---

### E11 · Paired tests: McNemar, paired bootstrap, Holm · 25 min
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
