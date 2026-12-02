# Take-home rehearsal: 90 minutes, AI agents allowed

Why: Physical Intelligence's SWE loop has a 1.5 h mini-project with Codex/Claude and a $500 credit (build and run
a full pipeline, a UI, "present the results and a scale-up plan"); Hugging Face uses a take-home plus a defence;
1X and Covariant offer take-homes. Here AI is ALLOWED: what is graded is your judgement, the result and the
write-up. This is the one place in the repo where you practise directing agents well.

## The brief (do it once now, again in three weeks with a different dataset)

Using a public LeRobot SO-101 dataset (or your own `ravediamond/so101_bowls_all_trimmed`):
1. Load it, run data QA (episode lengths, gaps, idle starts, action→state lag). 15 min.
2. Train a small policy (state-only chunk MLP, then add the image if time allows) with an episode-level split. 30 min.
3. Evaluate: offline val loss against the hold-position baseline, with per-episode bootstrap intervals. 15 min.
4. Write `REPORT.md`: what you did, the numbers with intervals, three failure modes you saw or expect, what you would
   do with 10× the compute and a real robot (the scale-up plan). 20 min.
5. Present it in 5 minutes, out loud, recorded. 10 min.

## Grading (be honest)
- [ ] A number with an interval and a baseline, not just a loss curve.
- [ ] Episode-level split and train-only stats (say so in the report).
- [ ] One thing you checked by hand that the agent got wrong or could have.
- [ ] A scale-up plan with concrete bottlenecks (data loading, robot time, eval).
- [ ] Under 90 minutes.
