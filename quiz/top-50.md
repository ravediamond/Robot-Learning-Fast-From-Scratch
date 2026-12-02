# The top 50 questions

The questions most likely to come up in a robot-learning research-engineer loop, from reported rounds (GDM robotics and
ML quizzes, Figure, Mistral's LLM quiz, the deep-dive rounds). Answer each out loud in 30 to 60 seconds, then open the
answer. Done = right twice, a few days apart. Your stories for section F are in `prep/research-engineer-chat-prep.md`.

## A. Robot learning (the core of every chat)

1. Behaviour cloning failure modes.
<details><summary>Answer</summary>Compounding error / covariate shift, averaged multimodal demos, causal confusion (copying a
spurious cue), no recovery behaviour in demos, sensitivity to small scene changes.</details>

2. Multimodality: why MSE fails and three fixes.
<details><summary>Answer</summary>MSE predicts the average of modes (between two paths around an obstacle). Fixes: generative heads
(diffusion, flow), discretisation (tokens), latent variables (CVAE / ACT), mixture models.</details>

3. RT-2 vs OpenVLA vs pi0 vs SmolVLA vs GR00T: the key design choice of each.
<details><summary>Answer</summary>RT-2: co-fine-tuned VLM, actions as text tokens (256 bins). OpenVLA: open 7B (Llama 2 +
DINOv2/SigLIP), discrete tokens, Open X-Embodiment. pi0: PaliGemma + flow-matching action expert. SmolVLA: ~450M VLM +
flow action expert, community data, async inference. GR00T N1: VLM "System 2" + diffusion-transformer "System 1" for humanoids.</details>

4. Fine-tuning SmolVLA on 50 demos of your task: recipe and pitfalls.
<details><summary>Answer</summary>Freeze vision, train the action expert (and projections), check normalisation stats match your
robot, correct camera keys and action dims, episode split, evaluate closed loop. Pitfalls: wrong stats, image key mismatch,
overfitting.</details>

5. JEPA vs pixel-generative world model.
<details><summary>Answer</summary>JEPA predicts in latent space: cheaper, ignores unpredictable detail, needs anti-collapse.
Generative video: interpretable, a possible simulator, expensive, spends capacity on pixels.</details>

6. What makes robot data "good"?
<details><summary>Answer</summary>Consistent strategy, coverage incl. recoveries, correct sync, no idle segments, correct
instructions, diversity; quality over hours.</details>

7. Real-robot evaluation protocol for comparing two checkpoints.
<details><summary>Answer</summary>Marked starts, paired, counterbalanced, blind operator, success defined before, power analysis,
Wilson/McNemar/paired bootstrap, failure taxonomy (E10, E11).</details>

8. Train/deploy skew: list the usual suspects.
<details><summary>Answer</summary>Normalisation stats, image preprocessing (RGB/BGR, resize, scale), camera mapping, action
un-normalisation, control frequency, history order, model.eval.</details>

9. DAgger on a real robot: practical version.
<details><summary>Answer</summary>Human-gated interventions (HG-DAgger): the operator takes over when the policy drifts; the
corrections are added to the data.</details>

10. RL fine-tuning of a VLA: how?
<details><summary>Answer</summary>Learned success/progress reward, then on-policy (PPO-style) or advantage-weighted / conditioned
updates (RECAP-style: condition on an advantage indicator); keep a KL or BC term to avoid forgetting.</details>

## B. ML fundamentals (where rusty candidates fail)

11. Bayes' theorem, with a robot example.
<details><summary>Answer</summary>P(A|B) = P(B|A)P(A)/P(B). A success detector fires on 90% of successes and 5% of failures; base
success rate 20% → P(success | fires) = 0.18/(0.18 + 0.04) ≈ 0.82. Base rates matter.</details>

12. Why cross-entropy and not MSE for classification?
<details><summary>Answer</summary>It is the categorical negative log-likelihood; with softmax the gradient wrt logits is p − y
(no saturation). MSE on sigmoid/softmax saturates and is non-convex in the logits.</details>

13. Precision, recall, F1. Which do you want for a failure detector that stops the robot?
<details><summary>Answer</summary>P = TP/(TP+FP), R = TP/(TP+FN), F1 harmonic mean. Safety stop: high recall (miss no failure),
accept false stops. Auto-labelling successes for training: high precision.</details>

14. Bias-variance trade-off and how to diagnose which you have.
<details><summary>Answer</summary>Error = bias² + variance + noise. High train error → bias (bigger model, better features). Low
train, high val → variance (more data, regularisation, augmentation).</details>

15. What is data leakage? Give three robot-specific forms.
<details><summary>Answer</summary>Information from the evaluation set (or the future) reaching training. Frame-level splits,
normalisation stats computed on all data, future frames in the observation window, the same start poses in train and test.</details>

16. Loss goes NaN at step 2000: your checklist.
<details><summary>Answer</summary>LR / no warmup, fp16 overflow (bf16 or loss scaling), log(0) or /0 (eps), a bad sample (NaN in
input), exploding grads (clip; log the grad norm). Find the first non-finite module with hooks.</details>

17. Overfit one batch: why first?
<details><summary>Answer</summary>If loss cannot reach ~0 on one batch, the bug is in the pipeline (labels, shapes, loss, LR),
not generalisation. Cheapest test there is.</details>

18. What does `model.eval` change and NOT change?
<details><summary>Answer</summary>Changes dropout and BatchNorm (running stats). Does NOT disable autograd (use torch.no_grad /
inference_mode) and does not freeze parameters.</details>

## C. Statistics (your edge)

19. Robot succeeds with p = 0.9 per sub-task, 10 independent sub-tasks: chance of a full success?
<details><summary>Answer</summary>0.9¹⁰ ≈ 0.35. Long-horizon success decays geometrically: why per-stage reliability matters so
much.</details>

20. Probability that at least one of 6 independent tests at α = 0.05 is a false positive.
<details><summary>Answer</summary>1 − 0.95⁶ ≈ 0.26. Hence Holm / Bonferroni.</details>

21. What a 95% confidence interval means (and does not).
<details><summary>Answer</summary>The procedure covers the true value in 95% of repeated experiments. Not "95% probability the
true value is in this interval" (that is a Bayesian credible interval).</details>

22. p-value definition.
<details><summary>Answer</summary>P(data at least as extreme | H0). Not P(H0 | data), not effect size.</details>

23. Type I vs Type II error; power.
<details><summary>Answer</summary>I: false positive (α). II: false negative (β). Power = 1 − β: depends on effect size, n, α,
variance.</details>

24. Minimum detectable effect: how to state it before an experiment.
<details><summary>Answer</summary>Given n, α and power, the smallest difference you could reliably detect; if it is larger than
the effect you care about, do not run the experiment as planned.</details>

## D. LLM fundamentals (Mistral asks these)

25. Walk through a decoder-only transformer forward pass.
<details><summary>Answer</summary>Tokens → embeddings (+ positions) → L × [x + attn(norm x); x + MLP(norm x)] → final norm → LM
head → logits; causal mask; next-token CE.</details>

26. Positional encodings: absolute, learned, sinusoidal, RoPE, ALiBi.
<details><summary>Answer</summary>Absolute/learned: per-position vectors, poor extrapolation. Sinusoidal: fixed. RoPE: rotate q/k,
relative positions, the default. ALiBi: linear distance bias on scores.</details>

27. Training instabilities and fixes.
<details><summary>Answer</summary>Loss spikes: lower LR, warmup, gradient clipping, QK-norm, z-loss on logits, skip bad batches,
bf16 with fp32 master weights, restart from a checkpoint before the spike.</details>

28. Kaplan vs Chinchilla scaling laws.
<details><summary>Answer</summary>Kaplan suggested growing params faster than data; Chinchilla showed compute-optimal ≈ equal
scaling, ~20 tokens per param.</details>

29. SFT vs RLHF vs DPO.
<details><summary>Answer</summary>SFT imitates demonstrations. RLHF: reward model from preferences + PPO with a KL penalty. DPO:
direct preference loss, no reward model.</details>

30. How do VLMs connect vision to the LLM?
<details><summary>Answer</summary>Vision encoder (ViT/SigLIP) → projector (MLP) or resampler → visual tokens in the LLM sequence;
pixel shuffle to reduce token count (SmolVLM).</details>

## E. Robotics fundamentals (the robotics quiz)

31. FK vs IK; why is IK harder?
<details><summary>Answer</summary>FK: joint angles → pose, a unique closed form. IK: pose → angles: zero, several or infinitely many solutions, joint limits, singularities; solved iteratively (Jacobian, damped least squares) or analytically for special arms.</details>

32. Manipulator Jacobian and singularity.
<details><summary>Answer</summary>ẋ = J(q) q̇. At a singularity J loses rank: some end-effector direction needs infinite joint speed (stretched arm, aligned wrist axes). Damped least squares keeps steps bounded near it.</details>

33. PID: role of each term, and what delay does.
<details><summary>Answer</summary>P reacts to the current error, I removes steady-state error (watch windup), D damps. Delay adds phase lag → overshoot and oscillation: lower the gains or predict.</details>

34. Kalman filter: assumptions, and Q vs R.
<details><summary>Answer</summary>Linear dynamics and measurements, Gaussian noise. Q = process noise (how much you trust the motion model), R = measurement noise. Bigger Q → trusts measurements more. Non-linear: EKF / UKF; multimodal: particle filter.</details>

35. Rotation representations and their pitfalls.
<details><summary>Answer</summary>Euler angles (gimbal lock, order conventions), axis-angle (singular at 0 and π), quaternions (q and −q are the same rotation), matrices (orthonormality drift), 6D (continuous: best for networks to predict).</details>

36. Camera intrinsics, extrinsics, hand-eye calibration.
<details><summary>Answer</summary>Intrinsics K: focal lengths, principal point, distortion. Extrinsics: the camera's pose. Hand-eye: the fixed gripper↔camera (or base↔camera) transform, solved as AX = XB from several robot poses seeing a target.</details>

37. Position vs velocity vs torque control.
<details><summary>Answer</summary>Position: stiff, simple (hobby servos, many learned policies). Velocity: smooth tracking.
Torque: compliance and force control, needs dynamics models or torque sensing.</details>

38. Impedance vs admittance control.
<details><summary>Answer</summary>Impedance: measure motion, command force (F = K(x* − x) + D(ẋ* − ẋ)): needs torque control.
Admittance: measure force, command motion: suits stiff position-controlled robots with an F/T sensor.</details>

39. Time synchronisation across sensors: why and how.
<details><summary>Answer</summary>A 30 ms offset between camera and joints = wrong labels for fast motions. Timestamp at capture
on the device, sync clocks (PTP), estimate offsets from a shared motion.</details>

40. What transfers badly from sim to real?
<details><summary>Answer</summary>Contact and friction, deformables, actuator dynamics (delay, backlash, saturation), rendering,
sensor noise and latency.</details>

41. Safety layers around a learned policy.
<details><summary>Answer</summary>Joint/velocity/acceleration limits, workspace bounds, collision checks, watchdogs on stale data,
NaN guards, torque limits, e-stop latch requiring a human reset, anomaly monitors.</details>

42. A policy works 9/10 in your lab and fails elsewhere: list causes.
<details><summary>Answer</summary>Lighting, background, camera pose, object instances, table height, calibration offsets, latency
differences; and 9/10 has a Wilson interval down to ~0.6.</details>

## F. Your story and pushback (the deep-dive round)

43. "Walk me through the system you built."
<details><summary>A strong answer contains</summary>The question it answers, the setup (SO-101, Orin, data), the one result
you are surest of with its number, n, interval and baseline, the one that failed and why (a mechanism), what you would do
next. Under 3 minutes, then stop and let them dig.</details>

44. "What is the one number you are most sure of, and why?"
<details><summary>A strong answer contains</summary>The number, n, the interval, the paired/blinded protocol, the cheapest
baseline it beats, and the check you ran to trust the measurement itself.</details>

45. "Tell me about a result that did not work."
<details><summary>A strong answer contains</summary>The pre-registered bar, the outcome, the mechanism you found (not "it
didn't work"), what it ruled out, and the decision it changed (e.g. reranking with a world model abandoned → evaluator role).</details>

46. "How do you know the code Claude Code wrote for your experiments is right?"
<details><summary>A strong answer contains</summary>Tests on invariants, a trivial baseline the result must beat, one case
where it was wrong and how you caught it (e.g. a port that did not match upstream), re-deriving key numbers yourself.</details>

47. "50 rollouts is nothing. Your conclusions are noise."
<details><summary>A strong answer contains</summary>Agree on what n can and cannot show; give the interval and the minimum
detectable difference; explain pairing; state which conclusions survive and which do not.</details>

48. "Why should we hire you over a PhD?"
<details><summary>A strong answer contains</summary>Ten years of shipping data/ML/eval systems, evidence of fast
reproduction (merged LeRobot PRs, ports), rigorous evaluation on real hardware, and that you raise the team's throughput.
No apology for the missing PhD.</details>

49. "Why this company / this team?"
<details><summary>A strong answer contains</summary>Something specific to their work (a paper, a product decision, a JD line)
connected to something you already did; not generic enthusiasm for robotics.</details>

50. "You are a staff engineer now. Why take a step into a new field?"
<details><summary>A strong answer contains</summary>The long-term goal, what transfers (data, eval, systems, leadership), what
you are learning, and that you chose it deliberately with evidence (contributions, a portfolio).</details>
