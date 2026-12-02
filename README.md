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

Labs, extra exercises and LeetCode are a library, not part of the daily session (see "The library" below).

**Done = under budget from a blank file, 48 hours later, AI off.** Over budget: redo it 48 h later.
**Quiz done = answered right twice, 3+ days apart.**

## The path: 20 sessions, nothing else required

Time is the constraint, so the default is a fixed, short path: **20 sessions of 1 hour** (4 weeks at 5 a week, or
less with weekend sessions). It covers every round that is reported. Each session = one exercise (35 min) + its
follow-ups (10 min) + 8 quiz questions (12 min). Do it in this order and do not open anything else unless an
interview needs it.

| # | Exercise | Quiz (8 questions) | Why |
|---|---|---|---|
| 1 | E01 MHA from scratch | `llm-and-scaling` | Mistral's live round, verbatim |
| 2 | E06 decoder + KV cache | `llm-and-scaling` | Mistral's "basic inference loop" |
| 3 | E07 sampling + E08 cross-entropy | `llm-and-scaling` | same round, small pieces |
| 4 | E15 shapes and GPT-2 param count | `llm-and-scaling` | Tesla / Mistral internals |
| 5 | E37 fix the BC script (7 bugs) | `ml-fundamentals` | ML debugging round |
| 6 | E09 LRU cache | `ml-fundamentals` | reported (PI) |
| 7 | E10 sync to a mock DB | `ml-fundamentals` | reported (GDM robotics) |
| 8 | E11 validate robot records | `ml-fundamentals` | reported style (Covariant) + your data angle |
| 9 | E16 trajectory windows | `math-prob-stats` | data roles |
| 10 | E18 training loop + exact resume | `math-prob-stats` | every RE loop assumes it |
| 11 | E19 BC with chunks, closed loop | `robot-learning` | the take-home in miniature |
| 12 | E21 flow matching | `robot-learning` | pi0 / SmolVLA head |
| 13 | E20 ACT pieces | `robot-learning` | most common LeRobot baseline |
| 14 | E23 Wilson, Fisher, trials | `math-prob-stats` | your edge |
| 15 | E24 McNemar, paired bootstrap, Holm | `math-prob-stats` | your edge |
| 16 | E39 fix the policy runtime | `robot-learning` | deployment bugs |
| 17 | E26 rotations | `robotics-fundamentals` | robotics quiz |
| 18 | E28 planar arm FK / IK | `robotics-fundamentals` | robotics quiz |
| 19 | E31 async chunks on a fast loop | `robotics-fundamentals` | latency design |
| 20 | take-home (90 min, AI allowed) | `project-deep-dive` | PI / HF format |

**Weekends (optional, 1 hour):** design D1, then D3, then D4 (35 min each, recorded) · 5 LeetCode drills from
`leetcode/w1`–`w3` (GDM and 1X ask "straightforward" mediums).

**Apply in parallel.** Send the Mistral application after session 4; the path keeps running while interviews get
scheduled.

## The library: open only when a specific loop needs it

Everything below is optional. It exists so you never have to go back to the old repo; it is not a second course.

| Interview coming up with… | Open |
|---|---|
| a transformer-heavy loop (Mistral, an LLM lab) | E02–E05, L07–L08 (GPT-2 from scratch, real weights) |
| a VLA team (PI, HF, Figure) | E22, E25, L11–L13 |
| a data / evaluation / deployment role (your angle) | ★★ labs: L21–L23, L29, L34, L37, L51 (pick 3, not all) |
| Uma / AMI (world models) | E33–E35, L44–L46 |
| 1X / RL questions | E36, L47–L48 |
| Wandercraft / heavy robotics | E27, E29, E30, L41–L43 |
| PyTorch feels foreign on E01 | L01–L04, then back to E01 |

The full lab list and priorities: `labs/README.md`. Lessons for any topic: `lessons/` (each file starts with a
"section → exercise" table).

**Stop rule:** if a session runs past 75 minutes, stop, log where you were stuck, and continue tomorrow. The old
course failed because sessions silently grew to 2 hours.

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
