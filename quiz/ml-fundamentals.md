# Quiz: ML fundamentals (GDM "ML quiz", 1X screen, NVIDIA "basic ML questions")

Reported topic list (Google DeepMind robotics RE): "loss functions, classification vs regression, dimensionality
reduction, regularisation, CNNs, RL, model training". 1X: "Explain Bayes' theorem". This round is where industry
candidates fail through rustiness. Protocol: 5–10 per day, 30 seconds each out loud, then open. Mark misses in
`PROGRESS.md` and redo them 3 days later.

## A. Losses and likelihood
1. Bayes' theorem, with a robot example.
<details><summary>Answer</summary>P(A|B) = P(B|A)P(A)/P(B). A success detector fires on 90% of successes and 5% of failures; base
success rate 20% → P(success | fires) = 0.18/(0.18 + 0.04) ≈ 0.82. Base rates matter.</details>

2. MSE vs MAE vs Huber: when each?
<details><summary>Answer</summary>MSE: Gaussian noise, predicts the conditional mean, outlier-sensitive. MAE: Laplace noise, the
median, robust, kink at 0. Huber: quadratic near 0, linear far: robust with smooth gradients.</details>

3. Why cross-entropy and not MSE for classification?
<details><summary>Answer</summary>It is the categorical negative log-likelihood; with softmax the gradient wrt logits is p − y
(no saturation). MSE on sigmoid/softmax saturates and is non-convex in the logits.</details>

4. Derive the gradient of softmax + cross-entropy wrt the logits.
<details><summary>Answer</summary>L = −log p_y, p = softmax(z). ∂L/∂z_i = p_i − 1[i = y]. That is why frameworks fuse them.</details>

5. Binary cross-entropy: why use the "with logits" version?
<details><summary>Answer</summary>Computing sigmoid then log loses precision (log of 0 for large |z|); the fused form uses the
log-sum-exp trick: max(z, 0) − z·y + log(1 + e^−|z|).</details>

6. Maximum likelihood vs MAP.
<details><summary>Answer</summary>MLE maximises p(data|θ); MAP maximises p(data|θ)p(θ). A Gaussian prior = L2 penalty, Laplace
prior = L1.</details>

7. Focal loss: what problem does it solve?
<details><summary>Answer</summary>Class imbalance with many easy negatives: multiplies CE by (1 − p_t)^γ so easy examples count
less (dense detection, rare failure classes).</details>

8. Contrastive loss (InfoNCE) in one line; role of the temperature.
<details><summary>Answer</summary>−log exp(s(q,k⁺)/τ) / Σ exp(s(q,k)/τ): pull the positive, push the negatives. Low τ sharpens
on hard negatives; too low is unstable.</details>

9. Hinge loss and what model it gives.
<details><summary>Answer</summary>max(0, 1 − y·f(x)): the SVM. Only margin violators contribute (sparse support vectors).</details>


## B. Classification, regression, metrics
10. Classification vs regression: a robot quantity that could be either, and the trade-off.
<details><summary>Answer</summary>Actions: binned tokens (multimodal-friendly, quantisation error) vs continuous (precise,
averages modes unless the head is generative).</details>

11. Precision, recall, F1. Which do you want for a failure detector that stops the robot?
<details><summary>Answer</summary>P = TP/(TP+FP), R = TP/(TP+FN), F1 harmonic mean. Safety stop: high recall (miss no failure),
accept false stops. Auto-labelling successes for training: high precision.</details>

12. ROC AUC vs PR AUC.
<details><summary>Answer</summary>ROC AUC = P(random positive scored above random negative), insensitive to class balance. With
rare positives PR AUC exposes false positives better.</details>

13. Accuracy is 98%: why can it be useless?
<details><summary>Answer</summary>Imbalance: 98% negatives → predicting "negative" always scores 98%. Look at per-class recall,
PR AUC, confusion matrix.</details>

14. Calibration: definition, check, fix.
<details><summary>Answer</summary>Predicted probability = observed frequency. Reliability diagram / ECE; fix with temperature
scaling (or isotonic) on held-out data.</details>

15. Picking a decision threshold for a detector.
<details><summary>Answer</summary>From the cost of FP vs FN on a held-out set: fix the FPR you can afford (TPR@FPR), or
maximise expected utility; report the threshold with its interval.</details>

16. Multi-class vs multi-label: what changes in the output layer and loss?
<details><summary>Answer</summary>Multi-class: softmax + CE (one label). Multi-label: independent sigmoids + BCE per label.</details>

17. R² for regression: what does a negative value mean?
<details><summary>Answer</summary>The model is worse than predicting the mean. R² = 1 − SS_res/SS_tot.</details>

## C. Generalisation and regularisation
18. Bias-variance trade-off and how to diagnose which you have.
<details><summary>Answer</summary>Error = bias² + variance + noise. High train error → bias (bigger model, better features). Low
train, high val → variance (more data, regularisation, augmentation).</details>

19. L1 vs L2 regularisation.
<details><summary>Answer</summary>L1: sparse weights (corners of the diamond). L2: smooth shrinkage. With Adam use AdamW
(decoupled decay); L2-in-the-loss is rescaled by the adaptive step.</details>

20. Dropout: train vs eval, and why it regularises.
<details><summary>Answer</summary>Train: zero units with prob p, scale others by 1/(1−p). Eval: identity. Prevents co-adaptation;
an approximate ensemble.</details>

21. Early stopping: when is it a bad idea for robot policies?
<details><summary>Answer</summary>Val loss is a weak proxy for closed-loop success; policies often improve in rollout success
after val loss plateaus or rises slightly. Select on rollouts when affordable.</details>

22. Data augmentation for robot images: what helps, what breaks?
<details><summary>Answer</summary>Helps: random crop/shift, colour jitter. Breaks: flips (mirror the action meaning), crops that
remove the gripper, augmentation at evaluation.</details>

23. Double descent in one sentence.
<details><summary>Answer</summary>Test error can fall again after the interpolation threshold as models grow beyond it; bigger
models plus regularisation often generalise better than "just right" ones.</details>

24. Label noise: effects and remedies.
<details><summary>Answer</summary>Memorised noise hurts generalisation. Remedies: clean the data (best), robust losses (MAE,
label smoothing), early stopping, co-teaching, confident learning to find bad labels.</details>


25. What is data leakage? Give three robot-specific forms.
<details><summary>Answer</summary>Information from the evaluation set (or the future) reaching training. Frame-level splits,
normalisation stats computed on all data, future frames in the observation window, the same start poses in train and test.</details>

## D. Optimisation and training
26. SGD vs momentum vs Adam in one line each.
<details><summary>Answer</summary>SGD: step along the gradient. Momentum: EMA of gradients, damps oscillation. Adam: momentum +
per-parameter scaling by the RMS of gradients, bias-corrected.</details>


27. Learning rate too high vs too low: the curves.
<details><summary>Answer</summary>Too high: loss spikes, NaN, or a plateau at a high value. Too low: slow monotone decrease. LR
range test to find the edge.</details>

28. Batch size vs learning rate.
<details><summary>Answer</summary>Bigger batch → less gradient noise → can raise LR (≈ linear scaling for SGD, ≈ √ for Adam, up
to a critical batch size), with warmup.</details>

29. Loss goes NaN at step 2000: your checklist.
<details><summary>Answer</summary>LR / no warmup, fp16 overflow (bf16 or loss scaling), log(0) or /0 (eps), a bad sample (NaN in
input), exploding grads (clip; log the grad norm). Find the first non-finite module with hooks.</details>

30. Vanishing / exploding gradients: causes and fixes.
<details><summary>Answer</summary>Saturating activations, deep plain stacks, bad init, recurrent products. Fixes: ReLU/GELU,
residuals, normalisation, He/Xavier init, gradient clipping, LSTM/gating.</details>

31. He vs Xavier initialisation.
<details><summary>Answer</summary>Keep activation variance constant across layers: Xavier Var = 2/(fan_in + fan_out) for
tanh-like; He Var = 2/fan_in for ReLU (half the units are zero).</details>

32. Overfit one batch: why first?
<details><summary>Answer</summary>If loss cannot reach ~0 on one batch, the bug is in the pipeline (labels, shapes, loss, LR),
not generalisation. Cheapest test there is.</details>

33. Gradient clipping: by norm vs by value.
<details><summary>Answer</summary>Norm: rescale the whole gradient vector, keeps direction. Value: clip each component, changes
direction. Norm is the default; log the pre-clip norm.</details>


34. EMA of weights: why do diffusion policies use it?
<details><summary>Answer</summary>Averaging weights over the last steps gives a smoother, better-generalising model for sampling;
evaluate the EMA weights.</details>

35. What does `model.eval()` change and NOT change?
<details><summary>Answer</summary>Changes dropout and BatchNorm (running stats). Does NOT disable autograd (use torch.no_grad /
inference_mode) and does not freeze parameters.</details>


36. Second-order methods: why not used for deep nets?
<details><summary>Answer</summary>The Hessian is n×n; inverting is infeasible, curvature estimates are noisy. Approximations (K-FAC,
Shampoo) exist and are used in some large runs.</details>

37. Convex vs non-convex: why does SGD still work on deep nets?
<details><summary>Answer</summary>Most critical points in high dimensions are saddles, not bad minima; noise helps escape; wide
nets have many good, connected minima.</details>

## E. Architectures
38. CNN inductive biases; why ViTs need more data.
<details><summary>Answer</summary>Locality and translation equivariance via shared kernels. ViTs must learn them; with little data
CNNs (or pretrained ViTs) win.</details>

39. Receptive field: definition and how to grow it.
<details><summary>Answer</summary>The input region affecting an output. Grow with depth, stride/pooling, dilation, attention or
spatial softmax.</details>

40. Pooling vs strided conv vs spatial softmax for a policy encoder.
<details><summary>Answer</summary>Pooling discards where; strided conv learns downsampling; spatial softmax outputs expected (x, y)
keypoints per channel: keeps location, great for manipulation.</details>

41. BatchNorm vs LayerNorm vs GroupNorm for policies.
<details><summary>Answer</summary>BN depends on batch stats (bad with small/correlated batches and batch-1 inference); LN per
token; GN per group of channels per sample: the Diffusion Policy choice for CNNs.</details>

42. Residual connections: why do they help?
<details><summary>Answer</summary>Identity path for gradients and signal; each block learns a correction; makes very deep nets
trainable.</details>

43. RNN vs LSTM vs transformer for sequences.
<details><summary>Answer</summary>RNN: vanishing gradients. LSTM: gates keep long memory, sequential. Transformer: parallel,
O(T²) attention, best with data; SSMs (Mamba) for long sequences in linear time.</details>

44. Embeddings: what is an embedding table and how is it trained?
<details><summary>Answer</summary>A learned lookup matrix (vocab × d); a one-hot times a weight matrix; trained by backprop like
any layer.</details>

45. Autoencoder vs VAE.
<details><summary>Answer</summary>AE: deterministic compression, latent space not structured. VAE: probabilistic encoder, KL to a
prior, sampleable latent space; ELBO = reconstruction − KL.</details>

46. GAN in two lines; why less used now.
<details><summary>Answer</summary>Generator vs discriminator minimax. Unstable training, mode collapse; diffusion/flow models are
more stable and cover modes.</details>

## F. Classical ML and dimensionality reduction
47. PCA in three steps; when it fails.
<details><summary>Answer</summary>Centre, SVD / covariance eigendecomposition, project on top components. Fails on non-linear
structure and when variance ≠ relevance.</details>

48. PCA vs t-SNE vs UMAP.
<details><summary>Answer</summary>PCA: linear, global, preserves variance. t-SNE: non-linear, local neighbourhoods, distances
between clusters meaningless. UMAP: similar, faster, a bit more global structure.</details>

49. k-means: algorithm, and its assumptions.
<details><summary>Answer</summary>Assign to nearest centroid, recompute means, repeat. Assumes spherical, similar-size clusters;
needs k; sensitive to init (k-means++).</details>

50. Decision trees vs random forest vs gradient boosting.
<details><summary>Answer</summary>Tree: interpretable, high variance. Forest: bagging + feature subsampling → lower variance.
Boosting: sequential trees on residuals → lower bias, strong on tabular data.</details>

51. Logistic regression: output, loss, decision boundary.
<details><summary>Answer</summary>σ(wᵀx + b), BCE loss, linear boundary wᵀx + b = 0; convex.</details>

52. k-NN: pros, cons, and a robotics use.
<details><summary>Answer</summary>No training, non-parametric; slow at query time, curse of dimensionality. VINN-style policies:
nearest demo in embedding space, a strong small-data baseline.</details>

53. Curse of dimensionality in one sentence.
<details><summary>Answer</summary>In high dimensions data become sparse and distances concentrate, so neighbourhood methods and
uniform coverage need exponentially more data.</details>

54. SVM kernel trick.
<details><summary>Answer</summary>Replace dot products with k(x, x') = φ(x)·φ(x') to get non-linear boundaries without computing φ.</details>

## G. RL basics (the ML quiz includes RL)
55. MDP components.
<details><summary>Answer</summary>States, actions, transition P(s'|s,a), reward R, discount γ (+ initial distribution).</details>

56. Value vs Q-function; Bellman equation.
<details><summary>Answer</summary>V(s) = E[return | s]; Q(s,a) = E[return | s, a]. Q(s,a) = r + γ E[V(s')]; optimal:
Q*(s,a) = r + γ E max_a' Q*(s',a').</details>

57. On-policy vs off-policy; examples.
<details><summary>Answer</summary>On: learns from the current policy's data (PPO). Off: reuses old/other data (DQN, SAC). Off-policy
is more sample-efficient, less stable.</details>

58. Exploration vs exploitation; two strategies.
<details><summary>Answer</summary>ε-greedy, entropy bonus / max-entropy RL (SAC), optimism, curiosity.</details>

59. Model-free vs model-based RL.
<details><summary>Answer</summary>Model-free learns a policy/value directly; model-based learns dynamics and plans or imagines
(Dreamer, MPC): more sample-efficient, model errors compound.</details>

60. Offline RL: the core difficulty.
<details><summary>Answer</summary>Distribution shift: Q overestimates actions absent from the data. Fixes: conservatism (CQL),
in-sample learning (IQL), behaviour regularisation.</details>

61. Reward shaping: risk?
<details><summary>Answer</summary>The agent optimises the shaped reward, not the task (reward hacking). Potential-based shaping
preserves optimal policies.</details>
