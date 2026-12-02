# Robot Learning Fast From Scratch

Everything to prepare robot-learning **research engineer** interviews, in one repo:

| Part | What | Count |
|---|---|---|
| `bank/` | **Core exercises E01–E39**, chosen and weighted by what interview loops actually ask (2024–2026 reports) | 39 |
| `quiz/` | Questions with short answers: ML, math/stats, robotics, LLM + scaling, robot learning, project deep-dive | ~270 |
| `design/` | Robot system-design prompts (2 verbatim from reports) + 12 interviewer pushes | 9 |
| `takehome/` | 90-minute AI-allowed mini-project, the PI / HF format | 1 |
| `labs/` | **Deeper labs L01–L51**: everything from the old 14-week course not already covered by a core exercise | 51 |
| `leetcode/` | Robotics-flavoured LeetCode mediums with tests and pattern notes | 33 |
| `lessons/` | The full lessons (concepts from zero, examples, traps), each section mapped to its exercise or lab | 14 |

No duplicates: every exercise and lab trains something no other one does, and quiz questions already asked by an
exercise's follow-ups were removed. Exercises first: you hit a wall, read only what unblocks you, and it sticks.

## What the loops ask (evidence, December 2026)

| Round | Where it is reported | Here |
|---|---|---|
| Live PyTorch: MHA from scratch, batched, causal mask; transformer + inference loop | Mistral (verbatim, 2 reports); Skild (unverified) | Tier 1, L07–L08 |
| "Straightforward" Python / practical systems: cache, sync to a mock DB, implement an interface, parse/validate data, in-place matrix inverse | PI, GDM robotics, Covariant, Skild | Tier 2, `leetcode/` |
| **Fundamentals quiz: ML, math/stats, robotics** (where industry candidates fail through rustiness) | GDM robotics ("robotics quiz", "ML quiz", older "the Quiz"), 1X, Figure (BC vs RL), NVIDIA | `quiz/` |
| **LLM fundamentals and scaling quiz** (a candidate expecting engineering got "pure LLM questions") | Mistral | `quiz/llm-and-scaling.md` |
| **Open-ended robot system design** (teleop, data): the round that rejected the GDM candidate | GDM robotics, Gemini Robotics, Figure | `design/` |
| ML debugging | NVIDIA research | Tier 6, L51, every lab's review file |
| Take-home / AI-assisted mini-project + defence | PI (90 min, agents allowed), HF, 1X, Covariant | `takehome/` |
| Project presentation / deep-dive | Mistral, HF, NVIDIA | `quiz/project-deep-dive.md` |
| Robot-learning implementations (flow matching, chunking, eval stats, rotations) | **not found live in any report**: inferred from PI / Uma / HF job descriptions | Tiers 3–4, labs |
| World models, JEPA, RL | Uma and AMI job descriptions; 1X RL design question | Tier 5, labs i |

Evidence is thin (often one Glassdoor review per role). Nothing public for Uma, AMI Labs, PI research roles, Kyutai,
Genesis. Paris loops lean practical: Mistral = PyTorch from memory, HF = take-home you defend, Wandercraft = three
1-hour programming + robotics technicals.

Time split recommended by the research: transformers 30% · DSA + practical systems 25% · robot-learning code 25% ·
debugging + take-home 20%. Quizzes and design on top, every day, because that is where people fail.

## Setup (once)

```bash
uv sync
uv run pytest bank/t1_transformers -k e01     # fails: your turn
git fetch origin solutions:solutions          # solutions, model answers and bug lists live there
```

## One session (60 min)

| Min | Do |
|---|---|
| 0–35 | **One core exercise, cold.** Timer on, AI off. Read only the docstring. Say tensor shapes out loud while you type. Run the tests when you think you are done. |
| (stuck 10 min) | Read **only** that exercise's "Stuck? read this" in the tier README; still stuck, the matching section in `lessons/`. After 20 min: read the solution as a worked example (`git diff master solutions -- <file>`), close it, write it again from scratch. |
| 35–45 | **Follow-ups out loud** (tier README), as if to an interviewer. Then open the answers. |
| 45–57 | **8–10 quiz questions** (`quiz/`), out loud, then open. Phone-friendly: read them on GitHub on the bike too. |
| 57–60 | Log in `PROGRESS.md`: time, first bug, follow-ups and quiz questions missed. |

Plus 15 min of `leetcode/` on most days (a week folder at a time). From week 2: one design prompt (35 min, recorded)
and one take-home per week. Labs (1 hour each, their own protocol in `labs/README.md`) replace a core session when a
core exercise shows a gap or a lab matches the role you interview for next.

**Done = under budget from a blank file, 48 hours later, AI off.** Over budget: redo it 48 h later.
**Quiz done = answered right twice, 3+ days apart.**

## Order (built around your applications)

| When | Core exercises | Labs | Quiz / design | Why now |
|---|---|---|---|---|
| Days 1–5 (Mistral first) | E01, E06, E07, E08, E15, E38 | L01–L04 only if E01 feels impossible | `llm-and-scaling` | Mistral's live round, verbatim, and their LLM quiz |
| Days 6–10 | E09, E10, E11, E13 · E16, E17, E18, E19 · E37 | L07, L08 (GPT-2) | `ml-fundamentals` · design D1 | practical rounds + the data/eval angle you apply with |
| Days 11–15 | E21, E20, E23, E24 · E39 · E26, E27, E28 | L21–L23, L29, L51 | `robotics-fundamentals`, `math-prob-stats` · D3, D4 · take-home | robot code, your stats edge, the robotics quiz |
| Days 16–20 | E02–E05 · E12, E14 · E22, E25 · E29–E31 | L14, L20, L24–L27, L34–L37 | `robot-learning`, `project-deep-dive` · D5, D6 | breadth + your data/eval/deploy edge |
| Before a specific team | E32–E36 | VLA teams: L09–L13 · Uma / AMI: L44–L46 · 1X: L47–L48 · Wandercraft: L41–L43 | D8 | match the loop you face next |
| Any time after | — | the rest of the ★★ labs, then ★ | second pass of missed questions | depth |

## Rules
1. No AI in exercise files. Ask AI for concepts or hints only, after 10 minutes alone (`CLAUDE.md` puts Claude Code in tutor mode).
2. Solutions only after green tests, or after 20 minutes truly stuck (then rebuild from blank within 48 h).
3. Shapes in comments on every tensor line.
4. Honest `PROGRESS.md`.

## Map

- `bank/t1_transformers` E01–E08 · `bank/t2_systems` E09–E15 · `bank/t3_robot_learning` E16–E25 ·
  `bank/t4_robotics_math` E26–E31 · `bank/t5_stretch` E32–E36 · `bank/t6_debug` E37–E39.
  Each tier folder: a README (why, stuck notes, follow-ups with answers), `eNN_*.py` (you write), `test_eNN_*.py`.
- `labs/` L01–L51 by area (a PyTorch basics · b transformers · c perception and VLA · d policies · e evaluation ·
  f robot data · g deployment and infra · h robotics and simulation · i world models and RL · j debug); index and
  priorities in `labs/README.md`.
- `leetcode/` w1–w8: hash maps and stacks → sliding windows → heaps → grid BFS/DFS → graphs → DP → scheduling → design.
  Pattern notes in `leetcode/PATTERNS.md`.
- `lessons/` 01–14: the old course's lessons; each file starts with a table "section → exercise or lab".
- `quiz/`: `ml-fundamentals` (61) · `math-prob-stats` (46) · `robotics-fundamentals` (49) · `llm-and-scaling` (37) ·
  `robot-learning` (50) · `project-deep-dive` (25).
- `design/`, `takehome/`, `PROGRESS.md`, `CLAUDE.md` (tutor mode for Claude Code).
- `scripts/make_stubs.py`: builds the core exercises on `master` from `solutions` (labs and LeetCode are stored as
  exercises on `master` and as solutions on `solutions` directly).

**Deeper lessons for core exercises** (`lessons/`): E01–E06 → 03 · E07, E08 → 03 day 5 · E11 → 13 day 1 · E15 → 03 day 4 ·
E16 → 02 day 1 · E17, E19 → 01 day 5, 02 day 5 · E18 → 02 day 2 · E20 → 04 day 1, 06 day 1 · E21 → 04 day 3 · E22 → 05 day 3 ·
E23, E24 → 06 day 2, 12 day 2 · E25 → 05 day 4 · E26, E28 → 08 day 1 · E27 → 08 day 2 · E30, E31 → 08 day 3, 14 day 3 ·
E32 → 04 day 2 · E33, E34 → 07 days 1–2 · E35 → 07 day 5 · E36 → 10 days 1–2.

## Main sources
- Google DeepMind robotics RE loop (Glassdoor): https://www.glassdoor.com/Location/Google-DeepMind-Mountain-View-Location-EI_IE1596815.0,15_IL.16,29_IC1147431.htm
- Mistral RE / AI engineer loops (Glassdoor): https://www.glassdoor.com/Interview/Mistral-AI-Research-Engineer-Interview-Questions-EI_IE9945031.0,10_KO11,28.htm · https://www.glassdoor.com/Interview/Mistral-AI-AI-Engineer-Interview-Questions-EI_IE9945031.0,10_KO11,22.htm
- Physical Intelligence SWE loop (cache + 90-min agent mini-project): https://prachub.com/interview-experiences/physical-intelligence-software-engineer-interview-experience-hand-coding-a-cache-then-a-90-minute-mini-project-running-4-5-ai-agents
- 1X, Figure, Skild, Covariant, Wandercraft, NVIDIA (Glassdoor): https://www.glassdoor.com/Interview/1X-Technologies-Reinforcement-Learning-Research-Engineer-Interview-Questions-EI_IE2346235.0,15_KO16,56.htm · https://www.glassdoor.com/Interview/Figure-AI-Interview-Questions-E9642582.htm · https://www.glassdoor.com/Interview/Skild-AI-Interview-Questions-E10127923.htm · https://www.glassdoor.ca/Interview/covariant-ai-Software-Engineer-Interview-Questions-EI_IE2594976.0,12_KO13,30.htm · https://www.glassdoor.com/Interview/Wandercraft-Interview-Questions-E2029625.htm · https://www.glassdoor.com/Interview/NVIDIA-Research-Scientist-Interview-Questions-EI_IE7633.0,6_KO7,25.htm
- Uma job descriptions: https://jobs.dover.com/uma · AMI Labs: https://jobs.techeurope.io/jobs/ami-labs-ami-engineer-paris-ztyn4t · HF LeRobot ML engineer: https://www.thatstartupjob.com/job/69390ffbc318a4fdcda88c8f/Open-Source-Machine-Learning-Engineer-AI-for-Robotics-Paris-Office
- MLE interviews 2.0 (Yuan Meng): https://www.yuan-meng.com/posts/mle_interviews_2.0/
