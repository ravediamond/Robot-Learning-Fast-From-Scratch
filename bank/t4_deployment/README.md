# Tier 4: deployment on the robot

Why: every robot-learning team runs a slow model on a fast control loop, and "a 300 ms VLA on a 30 Hz arm" is the
classic design-to-code question. It is also where your Orin measurements make you credible. The robotics-quiz
basics (kinematics, control, filtering, rotations) are in `quiz/top-50.md`, section E.

Run: `uv run pytest bank/t4_deployment -k e12`

---

### E12 · Slow VLA on a fast control loop: delay, async chunks, starvation · 30 min
**Stuck?** d = ⌈latency × hz⌉. A chunk planned at step s arrives at s + d → start at row d. Budget: trigger after
k actions with k + d ≤ chunk_len − r0, r0 = d for every chunk after the first.

**Follow-ups:** 1. 300 ms VLA, 30 Hz control, chunk 50: plan it. 2. Synchronous vs asynchronous inference?
3. What causes jerks at chunk boundaries and how does RTC fix them?
<details><summary>Answers</summary>

1. d = 9 steps; trigger after at most 50 − 9 − 9 = 32 actions in steady state; trigger earlier (e.g. 25) for
   margin against latency jitter (use p99 latency, not the mean).
2. Sync: the robot stops while the model thinks (pauses every chunk). Async: inference overlaps execution;
   needs the delay-aware switch above.
3. The new chunk disagrees with the old one at the switch (another mode, or drift). RTC freezes the actions that
   will execute during inference and inpaints the rest consistently (guided denoising); blending is the cheap version.
</details>
