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
debugging + take-home 20%. Quizzes and design on top, because that is where people fail.

## Setup (once)

```bash
uv sync
uv run pytest bank/t1_transformers -k e01     # fails: your turn
git fetch origin solutions:solutions          # solutions, model answers and bug lists live there
```

## How to do one exercise

1. Read only the docstring. AI off. Write it; say tensor shapes out loud while you type.
2. Run its tests. Stuck: the exercise's "Stuck? read this" in the tier README, then its section in `lessons/`.
   Truly stuck: read the solution as a worked example (`git diff master solutions -- <file>`), close it, rewrite it
   from a blank file later.
3. Answer its follow-ups out loud, then open the answers.
4. Answer a few questions from the quiz file of the same domain (table below).
5. Log it in `PROGRESS.md`.

Each docstring gives a "Budget": that is the time the round allows in a real interview, a target, not a schedule.
**Done = solved alone from a blank file, a few days later, within that budget.**

## Knowledge map: what each exercise teaches you

| Domain | After it you can | Core exercises | Labs | Quiz |
|---|---|---|---|---|
| **Transformers and LLM internals** | write attention (causal, padding, GQA, cross), RoPE, norms, MoE, a KV-cached decoder, sampling, cross-entropy; compute params, FLOPs, memory | E01–E08, E15 | L06–L08 (GPT-2 from scratch, real weights) | `llm-and-scaling` |
| **PyTorch foundations** | shapes, broadcasting, autograd by hand, modules, a training loop that does not blow up | (assumed by all) | L01–L05 | `ml-fundamentals` |
| **Practical systems coding** | O(1) cache, idempotent sync with retries, data validation, time alignment, numerics, in-place linear algebra | E09–E14 | — | `math-prob-stats` (E) |
| **Algorithms (LeetCode mediums)** | hash maps, stacks, sliding windows, heaps, BFS/DFS, graphs, DP, design | — | `leetcode/` w1–w8 | — |
| **Robot data** | episode windows, splits without leakage, normalisation, LeRobot format, QA, curation, mixtures, video at scale, flywheel | E11, E16, E17 | L14, L29–L33 | `robot-learning` (E) |
| **Training** | warmup + cosine, accumulation, clipping, exact resume, DDP | E18 | L05, L40 | `ml-fundamentals` (D) |
| **Imitation-learning policies** | BC with chunks, ACT, flow matching, diffusion, tokenizers, LoRA, CFG, DAgger, closed-loop evaluation | E19–E22, E25, E32 | L09, L15–L19 | `robot-learning` (A) |
| **VLM / VLA** | CLIP/SigLIP, visual tokens, block masks, a mini VLA | E22, E25 | L11–L13 | `robot-learning` (C), `llm-and-scaling` (H) |
| **Evaluation and statistics** | Wilson, Fisher, power, McNemar, paired bootstrap, Holm, AUROC monitors, protocols, failure taxonomy, latency stats, reproducibility | E23, E24 | L21–L28 | `math-prob-stats` (B), `robot-learning` (F) |
| **Deployment on the robot** | async chunks, RTC, export with parity, quantisation, safety layer, fleet rollout, checkpoint forensics | E31, E39 | L34–L39 | `robot-learning` (G) |
| **Robotics math and control** | quaternions, SE(3), cameras, FK/IK, Kalman, PID, MuJoCo, IoU/NMS | E26–E30 | L10, L41–L43 | `robotics-fundamentals` |
| **World models and self-supervision** | SIGReg, collapse metrics, JEPA with EMA, CEM planning, probes, a mini LeWM | E33–E35 | L44–L46 | `robot-learning` (D) |
| **Reinforcement learning** | GAE, PPO, SAC, IQL, advantage conditioning, reward models | E36 | L20, L47–L50 | `ml-fundamentals` (G), `robot-learning` (B) |
| **Debugging** | find silent one-line bugs in training, attention and deployment code | E37–E39 | L51 + every lab's `review_*.py` | — |
| **Talking** | robot system design, your project deep-dive, pushback, an informal chat | — | `design/`, `takehome/`, `prep/` | `project-deep-dive` |

## Order

Ordered by what interviews ask most, then by your angle (data / evaluation / deployment). Go down the list at your own
pace; skip ahead to a domain when an interview with a matching team is coming (table below).

1. **Transformers (Mistral's live round):** E01 → E06 → E07 → E08 → E15
2. **Debugging:** E37
3. **Practical systems (PI, GDM, Covariant):** E09 → E10 → E11
4. **Data and training:** E16 → E17 → E18 → E19
5. **Policies:** E21 → E20
6. **Evaluation and statistics (your edge):** E23 → E24
7. **Deployment:** E39 → E31
8. **Robotics math (the robotics quiz):** E26 → E28 → E27
9. **Rest of the core:** E02 → E03 → E04 → E05 · E12 → E13 → E14 · E22 → E25 · E29 → E30 · E38 · E32 → E33 → E34 → E35 → E36
10. **Labs, by domain**, starting with your angle: L21–L28 → L29–L33 → L34–L39 → L51, then any other domain

Alongside, whenever you like: the quiz file of the domain you are in, one design prompt now and then (D1, D3, D4 first),
a few LeetCode drills, and the take-home once E16–E24 are done.

**Interview coming up? Jump to:**

| Team | Do first |
|---|---|
| Mistral / an LLM lab | transformers domain + L07–L08 + `llm-and-scaling` |
| PI, HF, Figure (VLA) | policies + VLA domains (E21, E20, E22, E25, L11–L13) + take-home |
| Data / eval / deploy roles (Uma data, fleet) | data, evaluation, deployment domains + design D5, D6, D9 |
| Uma world models, AMI Labs | world-models domain (E33–E35, L44–L46) + design D8 |
| 1X | RL domain (E36, L47–L48) + `ml-fundamentals` (G) |
| Wandercraft, GDM robotics | robotics domain (E26–E30, L41–L43) + `robotics-fundamentals` + design D1 |
| PyTorch feels foreign on E01 | L01–L04 first, then back to E01 |

## Rules
1. No AI in exercise files. Ask AI for concepts or hints only, after 10 minutes alone (`CLAUDE.md` puts Claude Code in tutor mode).
2. Solutions only after green tests, or after 20 minutes truly stuck (then rebuild it from blank a few days later).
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
- `prep/research-engineer-chat-prep.md`: what a research engineer should know and discuss (landscape, data, evaluation,
  deployment, engineering practice), your Shisso Robotics stories with numbers, likely questions, debates, questions to ask.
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
