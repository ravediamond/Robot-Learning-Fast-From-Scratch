# Design rounds (35 min each, out loud, recorded)

Reported failure mode: the GDM robotics candidate was rejected on the open-ended teleoperation design; a Gemini
Robotics candidate prepared generic "YouTube recommendation" designs and got a team-specific robotics question.
Practise ROBOT designs, not generic ML system design.

**Frame for every prompt (write it on the whiteboard first):**
1. Goal and success metric (what number tells us it works?).
2. Constraints: robots, people, latency, budget, safety.
3. Data: volume per day, formats, sync, quality gates.
4. The loop: collect → curate → train → evaluate → deploy → monitor → collect.
5. Evaluation: how you decide, with what statistics.
6. Failure modes and what you would build first (week 1).

After each: write the 3 weakest moments; they become next week's practice.

---

## D1 · Teleoperation system (reported, verbatim: GDM robotics)
"How would you design a teleoperation system for a quadruped with 4-axis arm, with 3 cameras (body, wrist, and
pole-mounted)?" Follow-up: "if you can only choose one camera, which would it be?"

<details><summary>What a strong answer covers</summary>

- Purpose first: data collection for learning vs remote operation (changes everything: latency vs data quality).
- Operator interface: leader arm / VR / spacemouse; mapping to 4 DoF (likely end-effector + IK); base control
  separate or shared; haptic or visual feedback of contact.
- Latency budget end to end (camera → encode → network → display → operator → command → robot): ~100–150 ms for
  comfortable teleop; local safety loop on the robot that does not depend on the network.
- Video: per-camera resolution/fps vs bandwidth, encoding, time-stamping at capture; record raw-ish data locally,
  stream compressed.
- Data logging for learning: synchronised timestamps, commanded AND measured states, episode boundaries, task labels,
  operator id, success flags, metadata; quality gates (E11).
- Safety: workspace limits, deadman switch, e-stop, behaviour on link loss (stop, hold).
- One camera: wrist camera for manipulation success (fine alignment, occlusion-robust to the arm) — unless the task
  needs navigation/global context, then the pole camera. Say the trade-off; the answer is the reasoning.
</details>

## D2 · "How to complete a humanoid carry-box demo" (reported: Figure)
<details><summary>Covers</summary>Decompose (approach, grasp both sides, lift, walk, place); which parts are learned vs
classical (whole-body control/balance classical, grasp policy learned); data (teleop with a whole-body interface),
evaluation stages and success definition, failure funnel, safety (dropping the box, falls), what to demo first
(fixed box pose) and how to widen the distribution.</details>

## D3 · A robot regressed on a task it used to pass (inferred, high value)
<details><summary>Covers</summary>Reproduce and quantify first (paired re-run of old vs new checkpoint on the same
starts). Bisect across: data (new episodes, stats, filters), model/code (commit diff, config, normaliser stats in the
checkpoint), runtime (camera exposure/position, latency, firmware), hardware (calibration offsets, worn gripper). Diff
fingerprints of everything; check one input image at inference vs training. Prevent: a nightly regression suite with
fixed starts and statistical alerts.</details>

## D4 · Bridge a 200 ms VLA to a 20–50 Hz control loop (inferred)
<details><summary>Covers</summary>Chunking, async inference with delay-aware switching (E31), RTC or blending at
boundaries, p99 latency budget, starvation fallback (hold / slow down), edge vs cloud inference trade-off, quantisation
(int8/fp16 on Orin), measuring jerk and success, safety layer below the policy.</details>

## D5 · Fleet data platform for 100 robots (inferred: Uma data / fleet roles, PI JD)
<details><summary>Covers</summary>Volume estimate (cameras × fps × resolution × hours: TB/day); edge QC and compression;
upload policy (bandwidth, prioritise failures/interventions); storage (episode format, LeRobot-style parquet + video
shards); catalogue (metadata, search by task/robot/outcome); dataset versioning and fingerprints; privacy; curation and
labelling queue; training data loaders (sharding, decode throughput); access controls.</details>

## D6 · Evaluation program for a generalist policy (inferred: PI "evaluation frameworks")
<details><summary>Covers</summary>Task suite tiers (smoke, regression, generalisation); scheduling robot time;
resets; paired/counterbalanced protocol; statistical stopping rules and minimum detectable difference; regression
alerts between checkpoints; sim/offline proxies validated by rank correlation with real results; failure taxonomy with
inter-rater agreement; a results database with manifests (E23, E24).</details>

## D7 · Data curation for pretraining (inferred)
<details><summary>Covers</summary>Mixing Open X-Embodiment, human video and in-house teleop; per-source quality
scores; dedup; mixture weights (temperature sampling); how to prove a curation change helped (fixed recipe, ablation,
paired real eval); cost of mistakes (filtering away the rare recoveries).</details>

## D8 · Reproduce V-JEPA 2-AC / DINO-WM on our arm, decide in two weeks (inferred: Uma / AMI stretch)
<details><summary>Covers</summary>Decision first: what result would make us invest more? Cheapest baseline (BC policy,
copy-last for prediction); pre-registered bar; staged plan (load weights / reproduce offline numbers → probes → action
sensitivity → planning in sim or on a toy task → real arm); one factor per ablation; budget in GPU-hours and robot-hours;
what you report if it fails (a mechanism, not just "didn't work").</details>

## D9 · Safe rollout of a new policy to a fleet (inferred)
<details><summary>Covers</summary>Fingerprint checks, shadow mode (run, don't act, compare), canary on a few robots with
rate-based guards, staged rollout, monitors and automatic rollback, e-stop, audit logs, human escalation path.</details>

---

## Interviewer pushes (they WILL interrupt with these; practise answering mid-design)

1. "You have 1/10 of that bandwidth." → what you drop first (resolution, fps, cameras, upload only failures/interventions).
2. "Latency doubled overnight." → measure where (capture, network, inference, queueing), p50 vs p99, recent changes.
3. "Operators produce inconsistent demos." → written protocol, operator training, per-operator QA metrics, reject rules.
4. "How do you know your data platform improves the policy?" → a curation ablation with paired real eval.
5. "The success detector says 95%, people say 70%." → measure its precision/recall on labelled episodes, fix the threshold or retrain, never report it unvalidated.
6. "We only have 4 robot-hours per night for evaluation." → tiered suite, paired design, sequential stopping, sim/offline proxies only where correlated.
7. "A customer site has different lighting." → measure the drop (paired), augmentation, targeted collection, camera exposure control.
8. "Make it work on 1,000 robots." → what breaks first: storage, labelling, eval throughput, rollout safety, on-call.
9. "Where are the humans in your loop?" → teleop, review/labelling, interventions, approval of rollouts; measure their throughput.
10. "What would you build in week one?" → the smallest end-to-end loop with a number at the end, not the platform.
11. "What is your single metric?" → one north-star (e.g. intervention-free task completions per robot-hour) plus guardrails (safety stops, latency).
12. "The policy fails only at night." → logged conditions, camera exposure, thermal throttling of the edge GPU, operator differences.
