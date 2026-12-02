# Tier 5: stretch: world models and RL (only after tiers 1–4 are under budget)

Why: Uma's RE World Models JD ("implement and reproduce state-of-the-art world-model baselines, run ablations and
run them on real robots"; JEPA experience "highly valued") and AMI Labs (self-supervised learning from video).
E33–E35 are your own LeWM work: in a deep-dive you will be asked to write them on a whiteboard. DDPM (E32) sits here
because flow matching (E21) already trains the same skill for the heads you use; do it before a team that runs
Diffusion Policy. RL (E36) covers 1X's "design question on reinforcement learning" and the GDM quiz's RL line.

Run: `uv run pytest bank/t5_stretch -k e33`

---

### E32 · DDPM: schedule, noising, ε-loss, sampler · 35 min
**Stuck?** x_t = √ā x0 + √(1−ā) ε. Reverse mean = (x_t − β/√(1−ā) ε̂)/√α. Posterior variance
β̃ = β(1 − ā_{t−1})/(1 − ā_t). No noise at the last step.

**Follow-ups:** 1. Why predict ε and not x0? 2. Why is Diffusion Policy slow on a robot, and fixes? 3. DDIM?
<details><summary>Answers</summary>

1. ε has unit scale at every t → a well-conditioned regression target; equivalent up to reweighting.
2. 50–100 network calls per action chunk. Fixes: DDIM (10 steps), flow matching, consistency distillation,
   action chunking to amortise.
3. A deterministic, non-Markovian sampler of the same trained model that skips steps.
</details>

---

### E33 · SIGReg + effective rank (anti-collapse) · 35 min
**Stuck?** Broadcast t (n_t, 1, 1) × p (1, N, M) → (n_t, N, M); mean over N. `torch.trapezoid(..., t, dim=0)`.

Effective rank = exp(entropy of singular values / their sum), on centred embeddings.

**Follow-ups:** 1. Why random 1-D projections? 2. Why an isotropic Gaussian as the target? 3. What did LeWM need
besides SIGReg? 4. Three ways JEPA methods avoid collapse; VICReg's three terms. 5. Why is a low prediction loss
alone meaningless?
<details><summary>Answers</summary>

1. Testing a D-dim distribution directly is intractable; by Cramér-Wold, matching all 1-D projections matches the
   distribution, and a few random ones per step suffice stochastically.
2. LeJEPA argues the isotropic Gaussian minimises downstream prediction risk across tasks; practically it forbids
   collapse and anisotropy with one hyperparameter.
3. LeWorldModel trains end to end from pixels with just two terms, the prediction loss and SIGReg, without EMA,
   stop-gradient or a frozen pretrained encoder; that simplicity is its claim.
4. Asymmetry (EMA target + stop-gradient + predictor: BYOL, I-JEPA, V-JEPA); explicit regularisers (VICReg: invariance
   MSE + per-dimension variance hinge + off-diagonal covariance penalty; SIGReg); contrastive negatives.
5. A constant encoder predicts itself perfectly: loss 0, no information. Report rank / probes / a downstream task
   next to the loss.
</details>

---

### E34 · Action-conditioned JEPA step with EMA target · 30 min
**Stuck?** Target = deepcopy + requires_grad False. Loss against `target(next_obs)` under no_grad. EMA after
`opt.step()`: t ← τ t + (1 − τ) o.

**Follow-ups:** 1. τ close to 1 vs small? 2. Why predict in latent space and not pixels? 3. How do you know the
world model is useful for control?
<details><summary>Answers</summary>

1. Close to 1: slow, stable target (risk: slow learning). Small: target ≈ online → collapse risk.
2. Pixels waste capacity on unpredictable details (texture, lighting); latents keep what is predictable and
   relevant, and planning is cheap.
3. Not from its loss: probes for state (joint positions, object pose), action sensitivity (do different actions
   give different predictions?), and closed-loop planning success against a BC baseline.
</details>

---

### E35 · CEM planning · 25 min
**Stuck?** Sample, clamp, score, take `topk(largest=False)`, refit mean and std on the elites only.

**Follow-ups:** 1. CEM vs gradient-based planning through the model? 2. Why replan every step (MPC)?
<details><summary>Answers</summary>

1. CEM: no gradients needed, handles non-smooth costs, parallel; scales badly with horizon × action dim.
   Gradient-based: cheap per iteration but falls into local minima and exploits model errors.
2. Model errors compound with horizon; executing only the first actions and replanning corrects them with
   fresh observations.
</details>

---

### E36 · GAE and PPO clipped objective · 20 min
**Stuck?** Backward loop: δ = r + γ V' (1 − done) − V; gae = δ + γλ(1 − done)·gae. PPO: −mean(min(rA, clip(r)A)).

**Follow-ups:** 1. Role of λ. 2. Why clip? 3. IL vs RL for a real manipulator: when RL?
<details><summary>Answers</summary>

1. Bias-variance knob: λ = 0 is one-step TD (low variance, biased by V), λ = 1 is Monte-Carlo (unbiased, high
   variance).
2. Prevents updates that move the policy too far from the data-collecting policy (a trust region, cheaply).
3. IL first (demos are the cheapest signal); RL when you have a reliable reward and resets (sim, or a learned
   success detector), to fix the last-mile failures and exceed demo quality (e.g. RL fine-tuning of VLAs).
</details>
