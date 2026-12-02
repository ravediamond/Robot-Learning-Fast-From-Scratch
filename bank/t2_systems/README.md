# Tier 2: practical systems coding

Why: what the frontier robotics loops actually reported is mostly **practical engineering**, not exotic ML:
Physical Intelligence: "implementing a cache from scratch" (1 h, VS Code); Google DeepMind robotics: "pretty
straightforward question in Python, e.g. implementing syncing to a mock database"; Covariant: "not typical
leetcode… implement this interface", "data parsing/validation"; Skild: "inverting a matrix in place". Interviewers
grade structure, edge cases and how you talk about complexity.

Run: `uv run pytest bank/t2_systems -k e05`

---

### E05 · LRU cache with TTL, O(1) · 30 min · reported (Physical Intelligence)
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

### E06 · Sync to a flaky mock database · 35 min · reported (GDM robotics)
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

### E17 · Validate and clean frame records · 35 min · reported style (Covariant; data roles)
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
