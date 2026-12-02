# Quiz: robot learning, VLAs, world models, data, evaluation, deployment

Sources: Figure ("conceptual questions about Behavior Cloning and Reinforcement Learning"); PI, Uma, HF and AMI job
descriptions (VLAs, data pipelines, evaluation frameworks, world models). These are the likely openers and follow-ups
at the labs you target, but candidate reports do not confirm specific questions. 60 seconds each.

## A. Imitation learning
1. Behaviour cloning failure modes.
<details><summary>Answer</summary>Compounding error / covariate shift, averaged multimodal demos, causal confusion (copying a
spurious cue), no recovery behaviour in demos, sensitivity to small scene changes.</details>

2. Causal confusion: an example and a fix.
<details><summary>Answer</summary>Using the previous action / proprio history, the policy learns "keep doing what I did" and
ignores vision. Fixes: drop or noise history, shorter history, more diverse data.</details>

3. Multimodality: why MSE fails and three fixes.
<details><summary>Answer</summary>MSE predicts the average of modes (between two paths around an obstacle). Fixes: generative heads
(diffusion, flow), discretisation (tokens), latent variables (CVAE / ACT), mixture models.</details>


4. Chunk length too short vs too long.
<details><summary>Answer</summary>Short: jittery, reactive, more inference. Long: smooth but open-loop for longer, misses
disturbances. Execute only part of the chunk (receding horizon).</details>

5. ACT architecture in one breath.
<details><summary>Answer</summary>CVAE: encoder compresses action chunk + state into z (training only); transformer decoder
conditioned on image features, state and z outputs a chunk; L1 + KL; temporal ensembling (E20).</details>

6. Diffusion Policy in three sentences.
<details><summary>Answer</summary>Denoise an action chunk conditioned on observations. Captures multimodality, trains stably.
Slow unless distilled / DDIM / flow (E32).</details>


7. Observation history: when helps, when hurts?
<details><summary>Answer</summary>Helps for velocities, occlusions, partially observable progress. Hurts via causal confusion and
overfitting; often 1–2 frames are best.</details>

8. Absolute vs delta (relative) actions.
<details><summary>Answer</summary>Absolute joint targets: simple, robust to drift. Deltas: translation-invariant, transfer across
start poses, but errors integrate. pi0 uses deltas for some embodiments; normalise either.</details>

9. Joint space vs end-effector space actions.
<details><summary>Answer</summary>Joint: matches leader-follower data, no IK. EE: embodiment-agnostic, matches human video, needs
IK and handles singularities.</details>

10. How many demos does a task need?
<details><summary>Answer</summary>Rule of thumb from ACT/LeRobot practice: ~50 for a simple fixed task on one arm, hundreds for
variation; measure with a learning curve (success vs demos) rather than guess.</details>

11. Demo quality: what matters most?
<details><summary>Answer</summary>Consistent strategy, smooth motion without hesitations, coverage of initial conditions and
recoveries, correct sync. 50 consistent demos beat 200 messy ones.</details>

12. DAgger on a real robot: practical version.
<details><summary>Answer</summary>Human-gated interventions (HG-DAgger): the operator takes over when the policy drifts; the
corrections are added to the data.</details>

13. Inverse RL vs BC.
<details><summary>Answer</summary>IRL infers a reward explaining the demos, then optimises it (generalises, expensive, ambiguous);
BC copies actions directly.</details>

## B. RL for robots
14. Why is RL on real robots hard?
<details><summary>Answer</summary>Sample cost, resets, safety, reward specification, non-stationarity (wear, lighting).</details>

15. Offline RL vs BC on mixed-quality data.
<details><summary>Answer</summary>BC copies bad demos too; offline RL (IQL, AWR) weights better actions using values. Needs rewards
and enough coverage.</details>

16. RL fine-tuning of a VLA: how?
<details><summary>Answer</summary>Learned success/progress reward, then on-policy (PPO-style) or advantage-weighted / conditioned
updates (RECAP-style: condition on an advantage indicator); keep a KL or BC term to avoid forgetting.</details>

17. Reward models for manipulation.
<details><summary>Answer</summary>Success classifiers on final frames, progress estimators trained on demos (time-to-goal),
VLM judges, preference models over trajectory pairs (Robometer-style). Validate precision before training on them.</details>

18. Sparse vs dense rewards.
<details><summary>Answer</summary>Sparse: unbiased, hard exploration. Dense: faster learning, reward hacking risk.</details>

19. SAC in two lines.
<details><summary>Answer</summary>Off-policy actor-critic maximising reward + entropy; twin Q-networks, target networks, tanh-squashed
Gaussian policy, learned temperature.</details>

20. Sim-to-real RL for locomotion: what made it work?
<details><summary>Answer</summary>Massive parallel sim, domain randomisation (mass, friction, latency, terrain), teacher-student
distillation with privileged info, actuator models.</details>

## C. VLAs
21. RT-2 vs OpenVLA vs pi0 vs SmolVLA vs GR00T: the key design choice of each.
<details><summary>Answer</summary>RT-2: co-fine-tuned VLM, actions as text tokens (256 bins). OpenVLA: open 7B (Llama 2 +
DINOv2/SigLIP), discrete tokens, Open X-Embodiment. pi0: PaliGemma + flow-matching action expert. SmolVLA: ~450M VLM +
flow action expert, community data, async inference. GR00T N1: VLM "System 2" + diffusion-transformer "System 1" for humanoids.</details>

22. Why use a pretrained VLM at all?
<details><summary>Answer</summary>Language grounding, object/semantic generalisation, world knowledge from web data; robot data
alone is tiny.</details>

23. Catastrophic forgetting of the VLM: how to limit it?
<details><summary>Answer</summary>Co-train on web/VQA data, freeze or LoRA parts, lower LR on the backbone, separate action expert
(pi0 "knowledge insulation").</details>



24. Fine-tuning SmolVLA on 50 demos of your task: recipe and pitfalls.
<details><summary>Answer</summary>Freeze vision, train the action expert (and projections), check normalisation stats match your
robot, correct camera keys and action dims, episode split, evaluate closed loop. Pitfalls: wrong stats, image key mismatch,
overfitting.</details>

25. How do you check a VLA follows language, not the scene prior?
<details><summary>Answer</summary>Same scene, different (and swapped) instructions; report per-instruction success.</details>

26. Cross-embodiment training: the main difficulty.
<details><summary>Answer</summary>Different action spaces, frequencies, cameras, control modes; per-embodiment normalisation and
heads, padding of action dims, mixture weighting.</details>

27. Hierarchical VLAs (high-level planner + low-level policy): why?
<details><summary>Answer</summary>Long-horizon tasks: a VLM/LLM decomposes into sub-tasks in language, a fast policy executes;
easier data reuse; failure detection at the sub-task level.</details>

28. Why are VLAs evaluated mostly by people on real robots, and what does that imply?
<details><summary>Answer</summary>No reliable offline metric; evaluation is slow and noisy → small n, wide intervals, need paired
protocols and careful statistics (your angle).</details>

## D. World models and SSL
29. JEPA vs pixel-generative world model.
<details><summary>Answer</summary>JEPA predicts in latent space: cheaper, ignores unpredictable detail, needs anti-collapse.
Generative video: interpretable, a possible simulator, expensive, spends capacity on pixels.</details>


30. What does LeWM change compared to earlier JEPA world models?
<details><summary>Answer</summary>End-to-end from pixels with two loss terms (prediction + SIGReg), no EMA, no stop-gradient, no
pretrained encoder; one effective hyperparameter λ; plans with CEM much faster than foundation-model world models.</details>

31. How do V-JEPA 2-AC and DINO-WM plan?
<details><summary>Answer</summary>Encode current and goal images, roll out candidate action sequences with an action-conditioned
predictor, score by latent distance to the goal, CEM/MPC, execute the first actions, replan (E35).</details>

32. Dreamer in two sentences.
<details><summary>Answer</summary>Learn a recurrent latent dynamics model from pixels (with reconstruction), train an actor-critic
on imagined rollouts. RL in imagination, not planning at test time.</details>


33. Linear probe: what does it tell you and not?
<details><summary>Answer</summary>That information is linearly decodable. Not that the model uses it, nor that it is causal for
control; MLP probes can decode what is entangled.</details>

34. Surprise / prediction error as a failure detector: issues.
<details><summary>Answer</summary>Fires on benign novelty (lighting) as well as failures; must be calibrated against a trivial
baseline (episode length, time-in-episode) with AUROC and intervals.</details>

35. Why can latent planning fail even with low prediction error?
<details><summary>Answer</summary>Latent distance ≠ task progress, model exploited by the optimiser on out-of-distribution
actions, horizon errors compound, goal images ambiguous.</details>

## E. Data
36. What makes robot data "good"?
<details><summary>Answer</summary>Consistent strategy, coverage incl. recoveries, correct sync, no idle segments, correct
instructions, diversity; quality over hours.</details>

37. Data QA checks you would run on every new dataset.
<details><summary>Answer</summary>Episode lengths, gaps/fps, frozen frames, dead joints, limits, action→state lag, idle starts,
duplicates, label/instruction consistency, per-camera presence (E11).</details>

38. Proving a curation change helped.
<details><summary>Answer</summary>Fixed recipe, datasets differing only by the filter, several seeds, paired closed-loop eval,
pre-registered metric.</details>

39. Mixing datasets (Open X-Embodiment + in-house): how to weight?
<details><summary>Answer</summary>Per-dataset weights or temperature sampling (p ∝ n^α), quality filters, normalisation per source;
ablate the mixture on your target task.</details>

40. Human video for robot learning: what can it give, what not?
<details><summary>Answer</summary>Semantics, task structure, hand trajectories, world-model pretraining; not the robot's
action space or dynamics (needs retargeting / latent actions).</details>

41. Data flywheel in one paragraph.
<details><summary>Answer</summary>Deploy, detect failures/interventions, route them to review, collect targeted demos, retrain,
evaluate on a regression suite, redeploy. Measure each stage (intervention rate, time to fix).</details>

42. Storage format for robot episodes and why.
<details><summary>Answer</summary>Tabular state/actions in Parquet (columnar, fast), video in MP4/AV1 chunks (compressed), metadata
in JSON; LeRobot v3 style sharding for streaming.</details>

43. Scaling laws for robot data: what do we know?
<details><summary>Answer</summary>Evidence of power-law gains with diversity (environments, objects) more than with repeats of the
same scene; data diversity beats volume (Data Scaling Laws in Imitation Learning, 2024).</details>

## F. Evaluation
44. Real-robot evaluation protocol for comparing two checkpoints.
<details><summary>Answer</summary>Marked starts, paired, counterbalanced, blind operator, success defined before, power analysis,
Wilson/McNemar/paired bootstrap, failure taxonomy (E23, E24).</details>


45. Partial credit: why and how?
<details><summary>Answer</summary>Binary success at small n hides progress; score stages (reach, grasp, lift, place) as a funnel,
report both.</details>

46. Eval drift: what changes between runs, and how to control it?
<details><summary>Answer</summary>Lighting, battery, wear, operator, object positions. Interleave policies (ABBA), log conditions,
re-run a reference policy as a canary.</details>

47. Sim / offline proxies: when trustworthy?
<details><summary>Answer</summary>After measuring rank correlation with real success across many checkpoints.</details>


## G. Deployment
48. Inference on an Orin / edge GPU: speed-ups.
<details><summary>Answer</summary>fp16/int8 (TensorRT), smaller models, fewer denoising steps, cache the prefix, async chunks,
lower image resolution, batch cameras.</details>


49. Train/deploy skew: list the usual suspects.
<details><summary>Answer</summary>Normalisation stats, image preprocessing (RGB/BGR, resize, scale), camera mapping, action
un-normalisation, control frequency, history order, model.eval (E39).</details>

50. Monitoring a deployed policy.
<details><summary>Answer</summary>Success / intervention rates, latency p99, action saturation counts, OOD scores on inputs,
camera health, drift alerts against a baseline window.</details>

