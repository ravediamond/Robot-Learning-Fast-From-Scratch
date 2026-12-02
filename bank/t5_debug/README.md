# Tier 5: fix the broken script

Why: "here is a broken training script, fix it" is a reported research-engineer round (NVIDIA: "ML debugging"), and it
trains the skill you care about most: catching an agent's code when it is wrong. Every bug is ONE line and none of them
crash: each one silently gives wrong numbers. That is the realistic kind.

Protocol (AI off):
1. Read the file top to bottom BEFORE running anything. Say every suspicious line out loud with the symptom it would
   cause in a real run ("val loss looks great but the robot fails", "loss scale changes with accum"...).
2. Then run `uv run pytest bank/t5_debug -k e04` and use the failures.
3. For each fix, add a comment `# BUG: <what broke> / <how a real run would have shown it>`.

| File | Bugs | Budget | Themes |
|---|---|---|---|
| E04 `e04_debug_bc_train.py` | 7 | 40 min | data split, normalisation stats, gradients, accumulation, EMA, eval mode, checkpoint |

The bug list is on the `solutions` branch (`git diff master solutions -- bank/t5_debug`).

**Follow-ups:**
1. Which of these bugs would a unit test catch, and which only an evaluation on the robot?
2. What would you log by default so that this class of bug shows up on day one?

<details><summary>Answers</summary>

1. Unit-testable: scaling, checkpoint keys, EMA math, accumulation. Only visible downstream: leakage (val looks great,
   robot fails), stats mismatch, train-mode eval (noisy val curve).
2. Step-0 loss vs the theoretical value, grad norm per step, train/val episode ids saved with the run, a
   normalised-action histogram at inference, one logged inference input image, the dataset fingerprint, and a tiny
   "overfit one batch" smoke test.
</details>
