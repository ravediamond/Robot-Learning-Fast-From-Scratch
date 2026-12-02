# Tier 7: reinforcement learning on top of imitation

Why: RL on top of imitation is the second open frontier next to world models (RL fine-tuning of VLAs, learned
rewards such as Robometer or LeWM-as-reward). 1X's RL research engineer loop had a "design question on reinforcement
learning" and the Google DeepMind robotics quiz lists RL. GAE + the PPO clipped loss is the piece you must be able to
write and defend. Lower priority than tiers 1–6 for a data / evaluation angle.

Run: `uv run pytest bank/t7_rl -k e16`

---

### E16 · GAE and PPO clipped objective · 20 min
**Stuck?** Backward loop: δ = r + γ V' (1 − done) − V; gae = δ + γλ(1 − done)·gae. PPO: −mean(min(rA, clip(r)A)).

**Follow-ups:** 1. Role of λ. 2. Why clip? 3. IL vs RL for a real manipulator: when RL? 4. Where does the reward
come from on a real arm, and what breaks?
<details><summary>Answers</summary>

1. Bias-variance knob: λ = 0 is one-step TD (low variance, biased by V), λ = 1 is Monte-Carlo (unbiased, high
   variance).
2. Prevents updates that move the policy too far from the data-collecting policy (a trust region, cheaply).
3. IL first (demos are the cheapest signal); RL when you have a reliable reward and resets (sim, or a learned
   success detector), to fix the last-mile failures and exceed demo quality (e.g. RL fine-tuning of VLAs).
4. A learned success detector or reward model (Robometer, a world model's latent distance to a goal) or a
   human label. Breaks: reward hacking (the policy finds what fools the detector), false positives that look like
   progress, no automatic resets. Measure the reward model's false-positive rate on held-out rollouts before trusting
   it, the same way you judged the Gemini judge (0/8 failures caught).
</details>
