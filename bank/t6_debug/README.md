# Tier 6: fix the broken script (part of the 20% debugging + take-home slot)

Why: NVIDIA research rounds list "ML debugging"; "here is a broken training script, fix it" is the round that also
trains the skill you care about most: catching Claude Code when its code is wrong. Every bug is ONE line, and none
of them crash: they silently give wrong numbers. That is the realistic kind.

Protocol (AI off):
1. Read the file top to bottom BEFORE running anything. Say every suspicious line out loud with the symptom it
   would cause in a real run ("val loss looks great but the robot fails", "loss scale changes with accum"...).
2. Then run `uv run pytest bank/t6_debug -k e37` and use the failures.
3. For each fix, add a comment `# BUG: <what broke> / <how a real run would have shown it>`.

| File | Bugs | Budget | Themes |
|---|---|---|---|
| E37 `e37_debug_bc_train.py` | 7 | 40 min | data split, normalisation stats, gradients, accumulation, EMA, eval mode, checkpoint |
| E38 `e38_debug_next_token.py` | 4 | 20 min | targets, attention scale, mask, softmax axis |
| E39 `e39_debug_policy_runtime.py` | 5 | 25 min | image scale and layout, history order, action un-normalisation, safety clamp |

E37 is the real format (one script, several bugs, ~45 min). E38 is Mistral-flavoured. E39 is deployment: the bugs that
make a policy that was fine in training jerk or freeze on the arm. The bug list per file is on the `solutions` branch
(`git diff master solutions -- bank/t6_debug`).

**Follow-ups for every debug round:**
1. Which of these bugs would a unit test catch, and which only an evaluation on the robot?
2. What would you log by default so that this class of bug shows up on day one?

<details><summary>Answers</summary>

1. Unit-testable: shapes, axes, scaling, mask, checkpoint keys, EMA math, accumulation. Only visible downstream:
   leakage (val looks great, robot fails), stats mismatch, train-mode eval (noisy val curve), history order (jerky robot).
2. Step-0 loss vs the theoretical value, grad norm per step, train/val episode ids saved with the run, a
   normalised-action histogram at inference, one logged inference input image, the dataset fingerprint, and a tiny
   "overfit one batch" smoke test.
</details>
