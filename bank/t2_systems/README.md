# Tier 2: practical systems and numerics (25% of your time)

Why: what the frontier robotics loops actually reported is mostly **practical engineering**, not exotic ML:
Physical Intelligence: "implementing a cache from scratch" (1 h, VS Code); Google DeepMind robotics: "pretty
straightforward question in Python, e.g. implementing syncing to a mock database"; Covariant: "not typical
leetcode… implement this interface", "data parsing/validation"; Skild: "inverting a matrix in place". Interviewers
grade structure, edge cases and how you talk about complexity. Also do LeetCode mediums (see top README).

Run: `uv run pytest bank/t2_systems -k e09`

---

### E09 · LRU cache with TTL, O(1) · 30 min · reported (Physical Intelligence)
**Stuck?** dict key → node; doubly linked list with two sentinel nodes (head = most recent, tail = least). get:
unlink + push front. put: update or insert at front, evict `tail.prev` when over capacity. TTL: store an expiry
time; check it on get (lazy expiry).

**Follow-ups:** 1. Make it thread-safe. 2. Lazy vs active expiry? 3. Cache robot episodes (GBs each) instead of
small values: what changes?
<details><summary>Answers</summary>

1. One lock around get/put (simple, correct); a read-write lock does not help because get mutates the order.
   Sharding by key hash for throughput.
2. Lazy is O(1) but expired entries hold memory until touched; active (a heap of expiries, or a periodic sweep)
   frees memory at a cost.
3. Capacity in bytes not items, eviction by size-aware policy, values on disk (memory-mapped), and a cache miss
   is now an expensive download: prefetch.
</details>

---

### E10 · Sync to a flaky mock database · 35 min · reported (GDM robotics)
**Stuck?** Decide per record from (local version, remote version): missing/older → upload, equal → skip, newer →
conflict. Retry only `TransientError`, with backoff between attempts. Sorted ids make the run deterministic.

**Follow-ups:** 1. Why are versions the contract, not payload equality? 2. Network dies mid-run: what state are
we in? 3. 10M records: what changes? 4. Who wins a conflict?
<details><summary>Answers</summary>

1. Comparing payloads needs a download and breaks when the server adds fields; a monotonic version (or content
   hash) makes the decision O(1) and idempotent.
2. Each upsert is atomic per record, and re-running is safe (idempotent) → just run again. That is the point.
3. Batch get/upsert, a "last synced" watermark to avoid scanning everything, parallel workers with bounded
   concurrency, exponential backoff with jitter, a dead-letter list.
4. Never silently: last-writer-wins loses data. Report, keep both, or use a merge rule the data owner signs off on.
</details>

---

### E11 · Validate and clean frame records · 35 min · reported style (Covariant; data roles)
**Stuck?** Validate first (try/except KeyError/TypeError, lengths, `math.isfinite`, beware `bool` is an `int`),
group by episode, stable sort by t, drop duplicate t, count gaps (dt > 1.5/fps) and limit violations, then
quarantine.

**Follow-ups:** 1. Why quarantine instead of delete? 2. What other checks would you add for robot data?
3. Where does this run: on the robot or in the cloud?
<details><summary>Answers</summary>

1. You need to audit the failures (a broken camera, an operator habit) and maybe recover data; deletion hides
   the signal.
2. Frozen camera (identical frames), dead joints (zero variance), action→state lag, idle starts, gripper limits,
   episode length outliers, timestamp drift between sensors, task-label mismatch.
3. Cheap checks at the edge (reject before upload, alert the operator now); heavy ones (video decode, dedup across
   the fleet) in the cloud.
</details>

---

### E12 · Align sensors by timestamp; interval logic · 30 min · inferred (LeRobot delta_timestamps)
**Stuck?** `np.searchsorted(sensor, ref)` gives the right neighbour j; compare with j−1, clip indices at the edges,
`np.where`. Intervals: sort by start, merge when start ≤ current end. Intersection of two sorted lists: two
pointers, advance the one that ends first.

**Follow-ups:** 1. Tolerance: how do you pick it? 2. Clocks of two machines drift: what do you do?
<details><summary>Answers</summary>

1. Half the frame period of the slower sensor (e.g. 1/(2·30 fps) ≈ 16 ms); LeRobot uses a small tolerance in
   seconds and raises when a frame is missing.
2. Synchronise clocks (PTP/NTP), timestamp at capture time on the device, estimate the offset from a shared event
   (e.g. cross-correlate a motion in camera and joints), and log it.
</details>

---

### E13 · In-place matrix inverse; least squares via QR · 35 min · reported (Skild)
**Stuck?** In-place Gauss-Jordan: for each column k pick the pivot row (max |A[i,k]|), swap rows, set A[k,k] = 1
then divide the row by the old pivot; for every other row, f = A[i,k], set A[i,k] = 0, subtract f × row k. At the
end, undo the row swaps as COLUMN swaps in reverse order. Least squares: A = QR, solve R x = Qᵀ b by
back-substitution.

**Follow-ups:** 1. Why partial pivoting? 2. Why almost never compute an inverse in practice? 3. Normal equations vs QR?
<details><summary>Answers</summary>

1. Dividing by a tiny pivot amplifies rounding errors; picking the largest bounds the multipliers by 1.
2. Solving A x = b by LU is cheaper and more accurate than forming A⁻¹ then multiplying.
3. AᵀA squares the condition number (κ²): you lose twice the digits. QR works on A directly.
</details>

---

### E14 · Streaming mean and variance (Welford / Chan merge) · 15 min · reported family (numerical coding)
**Stuck?** Chan merge of (n_a, mean_a, M2_a) with a batch (n_b, mean_b, M2_b): δ = mean_b − mean_a;
mean = mean_a + δ n_b / n; M2 = M2_a + M2_b + δ² n_a n_b / n. (The max-subtraction trick for log-sum-exp is in E08.)

**Follow-ups:** 1. Why does Σx² − n·mean² fail? 2. Where do you need streaming stats in robot learning?
<details><summary>Answers</summary>

1. Catastrophic cancellation: two huge, nearly equal numbers subtracted (offset 1e8 → variance garbage, even
   negative).
2. Normalisation stats over a dataset that does not fit in memory, per-joint stats on the fleet, online drift
   monitors.
</details>

---

### E15 · Shapes and parameter counts by hand, up to GPT-2 · 20 min · reported (Tesla CV; GDM ML quiz; Mistral internals)
**Stuck?** out = ⌊(n + 2p − d(k−1) − 1)/s⌋ + 1. Conv params = c_out · (c_in/groups) · k² (+ c_out bias).
GPT-2 block: 2 LayerNorms (4d) + attention (3d² + 3d + d² + d) + MLP (4d² + 4d + 4d² + d) = 12d² + 13d.
Model: vocab·d + n_ctx·d + L·(12d² + 13d) + 2d, lm_head tied. GPT-2 small = 124,439,808.

**Follow-ups:** 1. Receptive field of three 3×3 convs? 2. Depthwise-separable saving? 3. Where are most GPT-2
parameters at d = 768? 4. FLOPs per token for training? 5. Memory to train a 1B model with AdamW in mixed precision?
<details><summary>Answers</summary>

1. 7×7 (each adds k−1 = 2), with fewer parameters than one 7×7 (27c² vs 49c²) and more non-linearities.
2. k²·c_in + c_in·c_out instead of k²·c_in·c_out: ≈ 1/c_out + 1/k² of the cost.
3. The embedding is 38.6M of 124M (31%); at large d, 12d² per layer dominates.
4. ≈ 6N per token (2N forward, 4N backward), plus attention ≈ 12·L·d·T.
5. ≈ 16 bytes/param (bf16 weights 2 + fp32 master 4 + Adam m and v 8 + grads 2) = 16 GB before activations.
</details>
