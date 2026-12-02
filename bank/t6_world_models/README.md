# Tier 6: JEPA world models

Why: Uma's RE World Models job description ("implement and reproduce state-of-the-art world-model baselines, run
ablations and run them on real robots"; JEPA experience "highly valued") and AMI Labs (LeCun's lab, built on JEPA).
These three are also your own LeWM / VLA-JEPA / LeWAM work: in a project deep-dive you will be asked to write them on a
whiteboard. No public report asks them as a cold coding round; they are here because your target teams and your
stories need them.

Together they are the whole loop: train a latent world model (E13), stop it from collapsing (E14), plan with it (E15).

Run: `uv run pytest bank/t6_world_models -k e13`

---

### E13 · Action-conditioned JEPA step with EMA target · 30 min
**Stuck?** Target = deepcopy + requires_grad False. Loss against `target(next_obs)` under no_grad. EMA after
`opt.step()`: t ← τ t + (1 − τ) o.

**Follow-ups:** 1. τ close to 1 vs small? 2. Why predict in latent space and not pixels? 3. How do you know the
world model is useful for control? 4. LeWM has no EMA and no stop-gradient: what replaces them?
<details><summary>Answers</summary>

1. Close to 1: slow, stable target (risk: slow learning). Small: target ≈ online → collapse risk.
2. Pixels waste capacity on unpredictable details (texture, lighting); latents keep what is predictable and
   relevant, and planning is cheap.
3. Not from its loss: probes for state (joint positions, object pose), action sensitivity (do different actions
   give different predictions?), and closed-loop planning success against a BC baseline. Your G1b result is the
   example: good prediction error, weak chunk ranking.
4. An explicit regulariser on the embedding distribution (SIGReg, E14). Asymmetry is one anti-collapse family,
   regularisers are another.
</details>

---

### E14 · SIGReg + effective rank (anti-collapse) · 35 min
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

### E15 · CEM planning in latent space · 25 min
**Stuck?** Sample, clamp, score, take `topk(largest=False)`, refit mean and std on the elites only.

**Follow-ups:** 1. CEM vs gradient-based planning through the model? 2. Why replan every step (MPC)? 3. Why can a
world model with low prediction error still plan badly?
<details><summary>Answers</summary>

1. CEM: no gradients needed, handles non-smooth costs, parallel; scales badly with horizon × action dim.
   Gradient-based: cheap per iteration but falls into local minima and exploits model errors.
2. Model errors compound with horizon; executing only the first actions and replanning corrects them with
   fresh observations.
3. The planner exploits the model where it is wrong (off-distribution actions), the latent distance to the goal
   may not match task progress, and errors compound over the horizon. Prediction error is measured on the data's
   actions; planning queries actions the data never had.
</details>
