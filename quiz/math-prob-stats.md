# Quiz: math, probability and statistics (GDM "the Quiz", "algorithms in settings of ML and probs")

Older Google DeepMind RE reports describe "the Quiz" (math / stats / ML / CS) and coding "in settings of ML and
probs". Rusty linear algebra and probability are the most common way to lose easy points. Answer with pen and paper,
60 seconds each.

## A. Probability
1. Expectation and variance of a Bernoulli(p); of a Binomial(n, p).
<details><summary>Answer</summary>Bernoulli: p, p(1−p). Binomial: np, np(1−p). The success rate over n trials has
SD √(p(1−p)/n): ±16% at n = 10, p = 0.5.</details>

2. Var(X + Y) in general.
<details><summary>Answer</summary>Var X + Var Y + 2 Cov(X, Y). Independent → covariance 0. Paired designs exploit positive
covariance: Var(X − Y) = Var X + Var Y − 2Cov.</details>

3. Law of total expectation and of total variance.
<details><summary>Answer</summary>E[X] = E[E[X|Y]]. Var X = E[Var(X|Y)] + Var(E[X|Y]): within-group + between-group (e.g.
within-episode vs between-episode variance).</details>

4. Independence vs uncorrelated.
<details><summary>Answer</summary>Independent ⇒ uncorrelated, not the reverse (X ~ N(0,1), Y = X²: correlation 0, fully
dependent). Equivalent for jointly Gaussian variables.</details>

5. You roll a die until a 6: expected number of rolls?
<details><summary>Answer</summary>Geometric with p = 1/6 → 6.</details>

6. Robot succeeds with p = 0.9 per sub-task, 10 independent sub-tasks: chance of a full success?
<details><summary>Answer</summary>0.9¹⁰ ≈ 0.35. Long-horizon success decays geometrically: why per-stage reliability matters so
much.</details>

7. Probability that at least one of 6 independent tests at α = 0.05 is a false positive.
<details><summary>Answer</summary>1 − 0.95⁶ ≈ 0.26. Hence Holm / Bonferroni.</details>

8. Birthday-style: 50 rollouts, each start drawn from 365 marked poses: chance of a repeated start?
<details><summary>Answer</summary>1 − Π_{k<50}(1 − k/365) ≈ 0.97. Random start sampling repeats a lot: use a fixed, balanced set.</details>

9. Gaussian: what fraction lies within 1, 2, 3 σ?
<details><summary>Answer</summary>68%, 95%, 99.7%.</details>

10. Sum of independent Gaussians; product of Gaussian densities.
<details><summary>Answer</summary>Sum: Gaussian with summed means and variances. Product of densities (same variable): Gaussian
with precision-weighted mean: the Kalman update.</details>

11. Conditional of a 2-D Gaussian.
<details><summary>Answer</summary>X|Y=y ~ N(μx + Σxy/Σyy (y − μy), Σxx − Σxy²/Σyy): linear regression in disguise.</details>

12. Monte Carlo estimate error scaling.
<details><summary>Answer</summary>SD ∝ 1/√N regardless of dimension: 4× samples to halve the error.</details>

13. Sample from a categorical with only uniform random numbers.
<details><summary>Answer</summary>Cumulative sums, draw u ~ U(0,1), return the first index with cumsum > u (binary search); or the
Gumbel-max trick: argmax(log p + Gumbel noise).</details>

14. Reservoir sampling: sample k items uniformly from a stream of unknown length.
<details><summary>Answer</summary>Keep the first k; for item i > k, replace a random slot with probability k/i.</details>

15. Importance sampling: formula and danger.
<details><summary>Answer</summary>E_p[f] = E_q[f p/q]. High variance when q has lighter tails than p (huge weights): off-policy RL
ratio clipping exists for this.</details>

## B. Statistics
16. Standard error vs standard deviation.
<details><summary>Answer</summary>SD: spread of the data. SE: spread of an estimate (SD/√n for a mean).</details>

17. What a 95% confidence interval means (and does not).
<details><summary>Answer</summary>The procedure covers the true value in 95% of repeated experiments. Not "95% probability the
true value is in this interval" (that is a Bayesian credible interval).</details>

18. p-value definition.
<details><summary>Answer</summary>P(data at least as extreme | H0). Not P(H0 | data), not effect size.</details>

19. Type I vs Type II error; power.
<details><summary>Answer</summary>I: false positive (α). II: false negative (β). Power = 1 − β: depends on effect size, n, α,
variance.</details>


20. 0 successes in 20 trials: a quick upper bound on the true rate?
<details><summary>Answer</summary>Rule of three: ≈ 3/n = 15% (95%).</details>


21. t-test assumptions; what for binary outcomes?
<details><summary>Answer</summary>Approximately normal means, independent samples (equal variance for Student). Binary: Fisher
exact / χ² (unpaired), McNemar (paired), or bootstrap.</details>


22. Multiple comparisons: Bonferroni vs Holm vs FDR.
<details><summary>Answer</summary>Bonferroni α/m (conservative); Holm step-down (uniformly more powerful, same guarantee); FDR
(Benjamini-Hochberg) controls the false-discovery proportion: for screening many ideas.</details>

23. Minimum detectable effect: how to state it before an experiment.
<details><summary>Answer</summary>Given n, α and power, the smallest difference you could reliably detect; if it is larger than
the effect you care about, do not run the experiment as planned.</details>

24. Simpson's paradox: robot example.
<details><summary>Answer</summary>Policy A wins on easy and on hard starts separately but loses overall because it was run on more
hard starts. Fix: stratify / pair / balance starts.</details>

25. Correlation vs causation: how to get causal evidence in a robot lab?
<details><summary>Answer</summary>Randomised, controlled, one factor changed (ablation), paired starts, counterbalanced order.</details>

26. Pre-registration: why do it for a robot experiment?
<details><summary>Answer</summary>Fix the metric, n and decision rule before seeing results: prevents garden-of-forking-paths and
cherry-picked checkpoints.</details>

27. Regression to the mean: where does it bite in model selection?
<details><summary>Answer</summary>Picking the best checkpoint on a noisy eval overestimates its true performance; re-evaluate the
winner on fresh trials.</details>

28. Cohen's κ: what for?
<details><summary>Answer</summary>Agreement between two raters beyond chance (e.g. two people labelling failure causes). κ < 0.6:
your taxonomy is ambiguous.</details>

## C. Linear algebra
29. Rank, null space, and what a singular matrix means geometrically.
<details><summary>Answer</summary>Rank = dimension of the image; null space = vectors mapped to 0; singular = squashes space into a
lower dimension (non-invertible, det 0).</details>

30. Eigenvalues/vectors vs singular values.
<details><summary>Answer</summary>Av = λv (square, may be complex). SVD A = UΣVᵀ for any matrix, σ ≥ 0, σ² = eigenvalues of AᵀA.</details>

31. Condition number and why it matters.
<details><summary>Answer</summary>κ = σ_max/σ_min: relative error amplification when solving Ax = b. Large κ → unstable solutions,
slow gradient descent.</details>

32. Positive definite: definition and a test.
<details><summary>Answer</summary>xᵀAx > 0 for x ≠ 0. Symmetric with all eigenvalues > 0; Cholesky succeeds. Covariance matrices
are PSD.</details>


33. Orthogonal matrix properties; why rotation matrices are special orthogonal.
<details><summary>Answer</summary>QᵀQ = I, preserves lengths and angles, det ±1; rotations have det +1 (no reflection).</details>

34. Matrix multiplication cost; why the order of a chain matters.
<details><summary>Answer</summary>(m×n)(n×p) = O(mnp). (AB)v vs A(Bv): the second is matrix-vector twice, much cheaper.</details>

35. Trace and determinant in terms of eigenvalues.
<details><summary>Answer</summary>Trace = sum, determinant = product.</details>

36. Projection of b onto the column space of A.
<details><summary>Answer</summary>P = A(AᵀA)⁻¹Aᵀ; P² = P, symmetric.</details>

## D. Calculus and optimisation
37. Chain rule for f(g(x)) and backprop in one sentence.
<details><summary>Answer</summary>f'(g(x))·g'(x). Backprop applies it from the loss backwards, reusing intermediate products
(reverse-mode autodiff: one pass for all parameters).</details>

38. Gradient of xᵀAx and of ||Ax − b||².
<details><summary>Answer</summary>(A + Aᵀ)x (2Ax if symmetric); 2Aᵀ(Ax − b).</details>

39. Jacobian vs Hessian.
<details><summary>Answer</summary>Jacobian: first derivatives of a vector function (m × n). Hessian: second derivatives of a scalar
function (n × n): curvature.</details>

40. Lagrange multipliers in one line.
<details><summary>Answer</summary>Optimise f subject to g = 0 by solving ∇f = λ∇g (stationary point of f − λg).</details>

41. Taylor expansion and why gradient descent works.
<details><summary>Answer</summary>f(x + d) ≈ f(x) + ∇fᵀd; with d = −η∇f the decrease is η||∇f||² > 0 for small η.</details>

42. Convexity: definition and why it is nice.
<details><summary>Answer</summary>f(θx + (1−θ)y) ≤ θf(x) + (1−θ)f(y). Every local minimum is global.</details>

43. Log-sum-exp is a smooth what?
<details><summary>Answer</summary>A smooth maximum: max(x) ≤ LSE(x) ≤ max(x) + log n; its gradient is the softmax.</details>

## E. CS basics they slip in
44. Big-O of: dict lookup, sorting, heap push/pop, BFS on a grid.
<details><summary>Answer</summary>O(1) average; O(n log n); O(log n); O(rows × cols).</details>

45. Process vs thread; why Python data loaders use processes.
<details><summary>Answer</summary>Threads share memory, processes do not. The GIL serialises Python bytecode, so CPU-bound
decoding needs processes (DataLoader workers).</details>

46. Floating point: why is 0.1 + 0.2 != 0.3, and how do you compare floats?
<details><summary>Answer</summary>Binary cannot represent 0.1 exactly. Compare with a tolerance (relative + absolute), never ==.</details>
