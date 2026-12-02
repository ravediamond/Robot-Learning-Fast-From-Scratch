# Quiz: project deep-dive, pushback and "why you" (Mistral, HF, NVIDIA presentation rounds)

Reported: Mistral has a personal-project presentation, Hugging Face a take-home defence, NVIDIA a research
presentation. Without a PhD, this round is your best lever: a deep, measurable walk-through of your own data /
evaluation / deployment work. There are no model answers for your project: the answers below are what a strong
answer CONTAINS. Record yourself, 2 minutes max per answer, then check against the list.

## A. Walk-through
1. "Walk me through the system you built."
<details><summary>A strong answer contains</summary>The question it answers, the setup (SO-101, Orin, data), the one result
you are surest of with its number, n, interval and baseline, the one that failed and why (a mechanism), what you would do
next. Under 3 minutes, then stop and let them dig.</details>

2. "What is the one number you are most sure of, and why?"
<details><summary>A strong answer contains</summary>The number, n, the interval, the paired/blinded protocol, the cheapest
baseline it beats, and the check you ran to trust the measurement itself.</details>

3. "Which of your published numbers would you not bet on today?"
<details><summary>A strong answer contains</summary>A real one, why (small n, a bug found later, a proxy metric), and what you
changed in your process. Honesty here is scored highly; "none" is a red flag.</details>

4. "Tell me about a result that did not work."
<details><summary>A strong answer contains</summary>The pre-registered bar, the outcome, the mechanism you found (not "it
didn't work"), what it ruled out, and the decision it changed (e.g. reranking with a world model abandoned → evaluator role).</details>

5. "How do you know the code Claude Code wrote for your experiments is right?"
<details><summary>A strong answer contains</summary>Tests on invariants, a trivial baseline the result must beat, one case
where it was wrong and how you caught it (e.g. a port that did not match upstream), re-deriving key numbers yourself.</details>

6. "Why SO-101 and an Orin? What can and can't you conclude from cheap hardware?"
<details><summary>A strong answer contains</summary>Fast iteration, real contact and latency, cost; limits: precision,
backlash, one arm, one scene → claims about methodology and relative comparisons, not absolute capability.</details>

7. "If you had 10× the compute and a team of three, what would you do in the first month?"
<details><summary>A strong answer contains</summary>A prioritised plan tied to the bottleneck you measured (data diversity,
eval throughput, latency), with what you would NOT do.</details>

8. "Explain your evaluation protocol as if I were sceptical."
<details><summary>A strong answer contains</summary>Fixed starts, pairing, counterbalancing, blinding, success definition
written before, power / minimum detectable difference, intervals, failure taxonomy with agreement.</details>

## B. Pushback (hold or update, with reasons)
9. "50 rollouts is nothing. Your conclusions are noise."
<details><summary>A strong answer contains</summary>Agree on what n can and cannot show; give the interval and the minimum
detectable difference; explain pairing; state which conclusions survive and which do not.</details>

10. "World models are a distraction; just collect more demos."
<details><summary>A strong answer contains</summary>Where you agree (for policy success today, data wins), where world models
earn their keep (evaluation, failure prediction, planning, cheap counterfactuals), and the experiment that would decide it.</details>

11. "Why not just use a VLM as a success judge?"
<details><summary>A strong answer contains</summary>You can, after measuring its precision/recall against human labels; biases
(position, viewpoint); cost and latency; when a cheap classifier or a progress model is better.</details>

12. "Your baseline is too weak."
<details><summary>A strong answer contains</summary>Name the cheapest strong baseline (hold position, copy-last, episode-length
predictor, a stronger policy), whether you ran it, and what changes if it wins.</details>

13. "This is engineering, not research."
<details><summary>A strong answer contains</summary>For a research engineer that is the point: reproducing, measuring and
deploying correctly is what lets research claims be true; give an example where your engineering changed a conclusion.</details>

14. "Why should we hire you over a PhD?"
<details><summary>A strong answer contains</summary>Ten years of shipping data/ML/eval systems, evidence of fast
reproduction (merged LeRobot PRs, ports), rigorous evaluation on real hardware, and that you raise the team's throughput.
No apology for the missing PhD.</details>

## C. Research reasoning
15. "A paper reports +15% with a new reranker. How would you check it on your arm?"
<details><summary>A strong answer contains</summary>Decision first, the cheapest baseline, a pre-registered bar, paired
protocol, n from a power estimate, one factor changed, what result would make you stop.</details>

16. "Prediction loss goes down, planning success does not. Hypotheses in order."
<details><summary>A strong answer contains</summary>Latent distance ≠ progress, planner exploiting the model off-distribution,
horizon error growth, goal ambiguity, collapse in irrelevant dims; a test for each, cheapest first.</details>

17. "When would you abandon a research direction after a week?"
<details><summary>A strong answer contains</summary>When the cheapest test that could have shown signal shows none and the
measurement is trusted; when the upside does not change a decision; write down the kill criterion before starting.</details>

18. "JEPA vs a video generative model for a startup with 3 robots and 1 GPU node."
<details><summary>A strong answer contains</summary>A choice, the reason (compute, latency, what you need the model for),
what you give up, and the signal that would make you switch.</details>

## D. Team and motivation
19. "Why this company / this team?"
<details><summary>A strong answer contains</summary>Something specific to their work (a paper, a product decision, a JD line)
connected to something you already did; not generic enthusiasm for robotics.</details>

20. "Tell me about a disagreement with a senior person and how it ended."
<details><summary>A strong answer contains</summary>The disagreement on substance, the data you brought, the outcome
(including being wrong), the relationship afterwards.</details>

21. "Tell me about a time you made a mistake that cost the team time."
<details><summary>A strong answer contains</summary>Own it, the cost in numbers, the fix, the process change that prevents it.</details>

22. "How do you decide what NOT to do?"
<details><summary>A strong answer contains</summary>An example of a cut you made (scope, a paper, a side project), the
criterion, and the result.</details>

23. "You are a staff engineer now. Why take a step into a new field?"
<details><summary>A strong answer contains</summary>The long-term goal, what transfers (data, eval, systems, leadership), what
you are learning, and that you chose it deliberately with evidence (contributions, a portfolio).</details>

24. "What do you want to learn here in your first year?"
<details><summary>A strong answer contains</summary>Concrete skills tied to their stack (large-scale training, a real fleet,
a specific model family) and how you will contribute while learning.</details>

25. "Questions for us?"
<details><summary>A strong answer contains</summary>Two or three that show you thought about their work: how they evaluate
policies, their data flywheel bottleneck, what a research engineer owns end to end in the first 3 months.</details>
