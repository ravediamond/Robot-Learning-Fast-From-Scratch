# Robot Learning Fast From Scratch

39 coding exercises, ~270 quiz questions, 9 design prompts with interviewer pushes, and a take-home. Chosen from what
robot-learning **research engineer** loops actually ask (2024–2026 reports) and weighted by how often each is reported.
No duplicates: every exercise trains something no other exercise does, and quiz questions already covered by an
exercise's follow-ups were removed. Exercises first: you hit a wall, read only what unblocks you, and it sticks
because you needed it.

The long lessons stay in `robot-learning-from-scratch`. Use that repo as a reference library when a tier README's
"Stuck? read this" is not enough (map at the bottom).

## What the loops ask (evidence, December 2026)

| Round | Where it is reported | Here |
|---|---|---|
| Live PyTorch: MHA from scratch, batched, causal mask; transformer + inference loop | Mistral (verbatim, 2 reports); Skild (unverified) | Tier 1 |
| "Straightforward" Python / practical systems: cache, sync to a mock DB, implement an interface, parse/validate data, in-place matrix inverse | PI, GDM robotics, Covariant, Skild | Tier 2 + LeetCode mediums |
| **Fundamentals quiz: ML, math/stats, robotics** (where industry candidates fail through rustiness) | GDM robotics ("robotics quiz", "ML quiz", older "the Quiz"), 1X, Figure (BC vs RL), NVIDIA | `quiz/` |
| **LLM fundamentals and scaling quiz** (a candidate expecting engineering got "pure LLM questions") | Mistral | `quiz/llm-and-scaling.md` |
| **Open-ended robot system design** (teleop, data): the round that rejected the GDM candidate | GDM robotics, Gemini Robotics, Figure | `design/` |
| ML debugging | NVIDIA research | Tier 6 |
| Take-home / AI-assisted mini-project + defence | PI (90 min, agents allowed), HF, 1X, Covariant | `takehome/` |
| Project presentation / deep-dive | Mistral, HF, NVIDIA | `quiz/project-deep-dive.md` |
| Robot-learning implementations (flow matching, chunking, eval stats, rotations) | **not found live in any report**: inferred from PI / Uma / HF job descriptions | Tiers 3–4 |
| World models, JEPA, RL | Uma and AMI job descriptions; 1X RL design question | Tier 5 (stretch) |

Evidence is thin (often one Glassdoor review per role). Nothing public for Uma, AMI Labs, PI research roles, Kyutai,
Genesis. Paris loops lean practical: Mistral = PyTorch from memory, HF = take-home you defend, Wandercraft = three
1-hour programming + robotics technicals.

Time split recommended by the research: transformers 30% · DSA + practical systems 25% · robot-learning code 25% ·
debugging + take-home 20%. Quizzes and design on top, every day, because that is where people fail.

## Setup (once)

```bash
uv sync
uv run pytest bank/t1_transformers -k e01     # fails: your turn
git fetch origin solutions:solutions          # solutions + bug lists live there
```

## One session (60 min)

| Min | Do |
|---|---|
| 0–35 | **One exercise, cold.** Timer on, AI off. Read only the docstring. Say tensor shapes out loud while you type. Run the tests when you think you are done. |
| (stuck 10 min) | Read **only** that exercise's "Stuck? read this" in the tier README. Still stuck after 20 min: read the solution as a worked example (`git diff master solutions -- <file>`), close it, write it again from scratch. |
| 35–45 | **Follow-ups out loud** (tier README), as if to an interviewer. Then open the answers. |
| 45–57 | **8–10 quiz questions** (`quiz/`), out loud, then open. Phone-friendly: read them on GitHub on the bike or the commute too. |
| 57–60 | Log in `PROGRESS.md`: time, first bug, follow-ups and quiz questions missed. |

Plus 15 min of LeetCode mediums on most days (NeetCode 250: arrays/hashing, intervals, BFS/graphs, heaps; or
`drills/` in the old repo). From week 2: one design prompt (35 min, recorded) and one take-home per week.

**Done = under budget from a blank file, 48 hours later, AI off.** Over budget: redo it 48 h later.
**Quiz done = answered right twice, 3+ days apart.**

## Order (built around your applications)

| When | Exercises | Quiz / design | Why now |
|---|---|---|---|
| Days 1–5 (Mistral first) | E01, E06, E07, E08, E15, E38 | `llm-and-scaling` | Mistral's live round, verbatim, and their LLM quiz |
| Days 6–10 | E09, E10, E11, E13 · E16, E17, E18, E19 · E37 | `ml-fundamentals` · design D1 | practical rounds + the data/eval angle you apply with |
| Days 11–15 | E21, E20, E23, E24 · E39 · E26, E27, E28 | `robotics-fundamentals`, `math-prob-stats` · D3, D4 · take-home | robot code, your stats edge, the robotics quiz |
| Days 16–20 | E02–E05 · E12, E14 · E22, E25 · E29–E31 | `robot-learning`, `project-deep-dive` · D5, D6 | breadth, second pass of every missed question |
| Before Uma / AMI | E32–E36 | D8 | world-model roles |

## Rules
1. No AI in exercise files. Ask AI for concepts or hints only, after 10 minutes alone.
2. Solutions only after green tests, or after 20 minutes truly stuck (then rebuild from blank within 48 h).
3. Shapes in comments on every tensor line.
4. Honest `PROGRESS.md`.

## Map

- `bank/t1_transformers` E01–E08 · `bank/t2_systems` E09–E15 · `bank/t3_robot_learning` E16–E25 ·
  `bank/t4_robotics_math` E26–E31 · `bank/t5_stretch` E32–E36 · `bank/t6_debug` E37–E39.
  Each tier folder: a README (why, stuck notes, follow-ups with answers), `eNN_*.py` (you write), `test_eNN_*.py`.
- `quiz/`: `ml-fundamentals` (61) · `math-prob-stats` (46) · `robotics-fundamentals` (49) · `llm-and-scaling` (37) ·
  `robot-learning` (50) · `project-deep-dive` (25).
- `design/`: 9 prompts (2 verbatim from reports) with what a strong answer covers, plus 12 interviewer pushes.
- `takehome/`: the 90-minute AI-allowed rehearsal.
- `scripts/make_stubs.py`: builds `master` (exercises) from `solutions`.

**Deeper lessons in `robot-learning-from-scratch`** (only when stuck notes are not enough): E01–E06 → W3 · E07, E08 → W3 d5,
`drills/live` L03–L04 · E11 → W13 d1 · E15 → W3 d4 · E16 → W2 d1 · E17, E19 → W1 d5, W2 d5 · E18 → W2 d2 · E20 → W6 d1 ·
E21 → W4 d3 · E22 → W5 d3 · E23, E24 → W6 d2, W12 d2 · E25 → W5 d4 · E26, E28 → W8 d1 · E27 → W8 d2 ·
E30, E31 → W8 d3, W14 d3 · E32 → W4 d2 · E33, E34 → W7 d1–d2 · E35 → W7 d5 · E36 → W10 d1–d2.

## Main sources
- Google DeepMind robotics RE loop (Glassdoor): https://www.glassdoor.com/Location/Google-DeepMind-Mountain-View-Location-EI_IE1596815.0,15_IL.16,29_IC1147431.htm
- Mistral RE / AI engineer loops (Glassdoor): https://www.glassdoor.com/Interview/Mistral-AI-Research-Engineer-Interview-Questions-EI_IE9945031.0,10_KO11,28.htm · https://www.glassdoor.com/Interview/Mistral-AI-AI-Engineer-Interview-Questions-EI_IE9945031.0,10_KO11,22.htm
- Physical Intelligence SWE loop (cache + 90-min agent mini-project): https://prachub.com/interview-experiences/physical-intelligence-software-engineer-interview-experience-hand-coding-a-cache-then-a-90-minute-mini-project-running-4-5-ai-agents
- 1X, Figure, Skild, Covariant, Wandercraft, NVIDIA (Glassdoor): https://www.glassdoor.com/Interview/1X-Technologies-Reinforcement-Learning-Research-Engineer-Interview-Questions-EI_IE2346235.0,15_KO16,56.htm · https://www.glassdoor.com/Interview/Figure-AI-Interview-Questions-E9642582.htm · https://www.glassdoor.com/Interview/Skild-AI-Interview-Questions-E10127923.htm · https://www.glassdoor.ca/Interview/covariant-ai-Software-Engineer-Interview-Questions-EI_IE2594976.0,12_KO13,30.htm · https://www.glassdoor.com/Interview/Wandercraft-Interview-Questions-E2029625.htm · https://www.glassdoor.com/Interview/NVIDIA-Research-Scientist-Interview-Questions-EI_IE7633.0,6_KO7,25.htm
- Uma job descriptions: https://jobs.dover.com/uma · AMI Labs: https://jobs.techeurope.io/jobs/ami-labs-ami-engineer-paris-ztyn4t · HF LeRobot ML engineer: https://www.thatstartupjob.com/job/69390ffbc318a4fdcda88c8f/Open-Source-Machine-Learning-Engineer-AI-for-Robotics-Paris-Office
- MLE interviews 2.0 (Yuan Meng): https://www.yuan-meng.com/posts/mle_interviews_2.0/
