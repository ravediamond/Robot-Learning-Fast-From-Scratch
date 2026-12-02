# Robot Learning Fast From Scratch

The 20% of preparation that gives 80% of the chances for a robot-learning **research engineer** role, chosen from what
interview loops actually ask (2024–2026 reports) and from your angle: data, evaluation and deployment on real robots.

| What | Why it is in the 20% |
|---|---|
| **[Cheat sheet](prep/research-engineer-chat-prep.md)**: your 60-second story, 3 things to land, numbers, Shisso stories, likely questions | Without a PhD, your project deep-dive and how you talk about real results is the biggest lever. Every loop has this round. |
| **[PyTorch snippets](prep/pytorch-snippets.md)**: the idioms in every policy repo, with the gotchas | Read and write PyTorch fluently in the live round, and spot an agent's silent bugs. Every block is run by `scripts/check_snippets.py`. |
| **18 exercises** (below) | The coding rounds that are reported, the robot code your stories rest on, JEPA world models for Uma / AMI Labs, and the core of RL. |
| **[Top 50 questions](quiz/top-50.md)** | The fundamentals quizzes (ML, robotics, LLM) are where experienced engineers fail through rustiness. |
| **[3 design prompts](design/README.md)** + interviewer pushes | The open-ended robot design round is the reported rejection point. |
| **[One take-home](takehome/README.md)** (90 min, AI allowed) | PI, HF, 1X and Covariant use take-homes or AI-assisted mini-projects. |

Everything else (the other exercises, 51 labs, LeetCode, lessons, 270 questions) is archived on the branches
`archive/full-library` and `archive/full-library-solutions`. Open them only if a specific interview needs more.

## The 18 exercises, in order

| # | Exercise | Gives you | Evidence |
|---|---|---|---|
| E01 | Multi-head attention from scratch, causal + padding | the live coding round, word for word | Mistral (2 reports) |
| E02 | Decoder with a KV cache + greedy decoding | "transformer + basic inference loop", KV-cache questions | Mistral |
| E03 | Cross-entropy from scratch | stable softmax, masking, label smoothing: LLM-quiz basics | Mistral quiz |
| E04 | Fix the broken training script (7 bugs) | the debugging round, and catching agents' bugs | NVIDIA ("ML debugging") |
| E05 | LRU cache with TTL | the practical coding round | Physical Intelligence |
| E06 | Sync to a flaky mock database | idempotency, retries, conflicts | Google DeepMind robotics |
| E07 | Trajectory window dataset | LeRobot-style episodes: history, chunks, padding, no leakage | data roles (Uma, PI) |
| E08 | Behaviour cloning with chunks, closed-loop eval | the take-home in miniature; why val loss lies | PI / HF take-home format |
| E09 | Flow matching action head | how pi0 / SmolVLA generate actions | VLA teams |
| E10 | Wilson, Fisher exact, trials needed | how to say a success rate honestly | your edge |
| E11 | McNemar, paired bootstrap, Holm | how to compare policies on a real robot | your edge |
| E12 | Async action chunks on a fast control loop | "a 300 ms VLA on a 30 Hz arm" | deployment rounds, your Orin work |
| E13 | Action-conditioned JEPA step, EMA target, stop-gradient | how V-JEPA 2-AC / DINO-WM-style world models train | Uma RE World Models JD ("JEPA experience highly valued"), AMI Labs |
| E14 | SIGReg + effective rank | anti-collapse, the regulariser of the LeWM you trained | same; your LeWM deep-dive |
| E15 | CEM planning in latent space | how a world model picks actions, and why it plans worse than it predicts | same; your G1b story |
| E16 | GAE + PPO clipped objective | RL on top of imitation; learned rewards | 1X RL design question, GDM robotics quiz |
| E17 | Validate and clean robot frame records | data parsing and validation: schema, duplicates, gaps, limits, quarantine | Covariant ("data parsing/validation"), data roles (Uma, PI) |
| E18 | Fix the on-robot policy wrapper (5 bugs) | image layout, history order, un-normalised actions, safety clamp | deployment debugging; the code agents write for your arm |

Folders: `bank/t1_transformers` (E01–E03), `bank/t5_debug` (E04, E18), `bank/t2_systems` (E05–E06, E17),
`bank/t3_robot_learning` (E07–E11), `bank/t4_deployment` (E12), `bank/t6_world_models` (E13–E15), `bank/t7_rl` (E16). Each folder's README has, per exercise, a short
"Stuck? read this", follow-up questions an interviewer would ask, and their answers.

## How to do one exercise

1. Read only the docstring. AI off. Write it; say tensor shapes out loud while you type.
2. Run its tests: `uv run pytest bank -k e01`. Stuck: the "Stuck? read this" in the folder README. Truly stuck: read
   the solution as a worked example (`git diff master solutions -- <file>`), close it, rewrite it from blank later.
3. Answer its follow-ups out loud, then open the answers.
4. Log it in `PROGRESS.md`.

The "Budget" in each docstring is the time a real interview gives. **Done = solved alone from a blank file, a few
days later, within that budget.**

## Order of everything

1. **Today:** the cheat sheet; say the 60-second story out loud twice. Then sections 1–5 of the PyTorch snippets
   (the rest after E04 and E18).
2. **E01 → E02 → E03**, then apply to Mistral.
3. **E04**, then **E05 → E06 → E17**.
4. **E07 → E08 → E09**, then the take-home.
5. **E10 → E11 → E12 → E18**.
6. **E13 → E14 → E15**. Move them before E10 if a world-model interview (Uma, AMI Labs) comes first.
7. **E16**, before any RL-heavy loop (1X, Google DeepMind).
8. Alongside, whenever you have a few minutes: questions from `quiz/top-50.md` (section F before any chat), and the
   design prompts D1 → D2 → D3.

## Setup

```bash
uv sync
uv run pytest bank -k e01                     # fails: your turn
git fetch origin solutions:solutions          # solutions and bug lists
```

## Rules
1. No AI in exercise files. Ask AI for hints only, after 10 minutes alone (`CLAUDE.md` puts Claude Code in tutor mode).
2. Solutions only after green tests, or after 20 minutes truly stuck (then rebuild it from blank a few days later).
3. Shapes in comments on every tensor line.

## Main sources
- Google DeepMind robotics RE loop (Glassdoor): https://www.glassdoor.com/Location/Google-DeepMind-Mountain-View-Location-EI_IE1596815.0,15_IL.16,29_IC1147431.htm
- Mistral RE / AI engineer loops (Glassdoor): https://www.glassdoor.com/Interview/Mistral-AI-Research-Engineer-Interview-Questions-EI_IE9945031.0,10_KO11,28.htm · https://www.glassdoor.com/Interview/Mistral-AI-AI-Engineer-Interview-Questions-EI_IE9945031.0,10_KO11,22.htm
- Physical Intelligence SWE loop (cache + 90-min agent mini-project): https://prachub.com/interview-experiences/physical-intelligence-software-engineer-interview-experience-hand-coding-a-cache-then-a-90-minute-mini-project-running-4-5-ai-agents
- 1X, Figure, Covariant, NVIDIA (Glassdoor): https://www.glassdoor.com/Interview/1X-Technologies-Reinforcement-Learning-Research-Engineer-Interview-Questions-EI_IE2346235.0,15_KO16,56.htm · https://www.glassdoor.com/Interview/Figure-AI-Interview-Questions-E9642582.htm · https://www.glassdoor.ca/Interview/covariant-ai-Software-Engineer-Interview-Questions-EI_IE2594976.0,12_KO13,30.htm · https://www.glassdoor.com/Interview/NVIDIA-Research-Scientist-Interview-Questions-EI_IE7633.0,6_KO7,25.htm
- Uma job descriptions: https://jobs.dover.com/uma · HF LeRobot ML engineer: https://www.thatstartupjob.com/job/69390ffbc318a4fdcda88c8f/Open-Source-Machine-Learning-Engineer-AI-for-Robotics-Paris-Office
