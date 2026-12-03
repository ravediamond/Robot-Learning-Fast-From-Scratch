# Research engineer chat prep: robot learning + Shisso talking points

Dec 3, 2026 · Live version: [Claude doc](https://claude.ai/artifact/2ykcf5EgUDe8auFsDkvPvT)

## Cheat sheet (read this one if you read nothing else)

Land one idea: you make robot-learning results trustworthy and you ship them on real, cheap hardware. Everything below supports that.

**60-second story (say it, then stop and let them dig):**

> Staff engineer, 10+ years in data, ML and evaluation, the last years on agent harnesses and evaluation. On the side I run Shisso Robotics, a one-person lab that re-tests robot-learning papers on an SO-101 arm and a Jetson Orin NX: cheapest baseline first, pass bar written before the run, every number with its interval. I am a LeRobot trusted contributor and reviewer (merged PRs, including a future-frame leak fix in VLA-JEPA), I contributed to vla.cpp (Orin benchmark, ACT port), and came 2nd at the HF x NVIDIA GTC hackathon. I want a research-engineer role where data, evaluation and deployment on real robots decide what the team believes.

**Three things to land:**

1. **Measurement you can trust.** Pre-registered bars, cheapest baseline first, Wilson intervals, paired tests. Most of my "results" are honest no-gos, and they changed decisions.
2. **Real hardware, real latency.** Three policies at 9/10 on my arm, timed on the Orin; a chunk-boundary fix ported into vla.cpp.
3. **I catch my own mistakes.** A strict-load check revealed a benchmark had run a random encoder; a port of TurboVLA was wrong and I corrected the public conclusion.

**New for a 2026 chat, a fourth thing:** agents now sit inside robot teams (in the workflow, above the policy, in the improvement loop), and each needs the same controls as a policy. Years of agent evaluation plus real-arm evaluation is exactly that overlap. Details in "Agents in robot learning" below.

**Numbers to have ready:**

| Claim | Number | Caveat to say first |
| --- | --- | --- |
| Policies on the arm (bowls task) | ACT 9/10 at 59 ms per chunk; SmolVLA 9/10 at 974 ms (PyTorch), 390 ms via vla.cpp; VLA-JEPA 9/10 at 355 ms, all on the Orin NX | 10 trials: 9/10 has a Wilson interval of about 0.60 to 0.98 |
| Small world model (LeWM, 100 epochs) | prediction error 0.31 vs 0.89 for copy-last at 30 steps; trained for about $3.30 | it predicts well, it does not plan well (next row) |
| World model as a chunk selector | top-1 0.60 vs 0.68 to 0.90 for an action-only baseline with no model | the benchmark measured kinematics, not world-model value: say why |
| Chunk-boundary smoothing | prefix overwrite cuts the median jump 72 to 74%, +0.4 ms per chunk in vla.cpp | exact RTC guidance was too slow on the Orin |
| Rollout judges | a VLM judge (Gemini) caught 0/8 failures; NVIDIA Flora-Rewarder caught 8/8 with 2/42 false alarms on 50 episodes | small sample; Flora is non-commercial |

If the conversation turns to the company first: ask what they are building, then map one of these stories to it.

## What changed in 2026 (name these, not the 2024 models)

RT-2, OpenVLA and pi0 still explain how things work, but a December 2026 conversation is about six shifts: foundation models sold as a service, world-action models, training on human data instead of teleoperation, learning a task from one demonstration, RL and memory on top of VLAs, and agents above and around the policy.

| Date | What happened | Why it matters in your chat |
| --- | --- | --- |
| Nov 10, 2026 | [Gemini Robotics 2.5](https://deepmind.google/blog/gemini-robotics-2-5-accelerates-real-world-physical-intelligence/) (Google DeepMind): VLA evaluated on 200 distinct tasks, reliability tested on Apptronik's Apollo at Mercedes-Benz | Evaluation at scale is now the headline of a model launch, not a footnote. |
| Nov 9, 2026 | [GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2) (NVIDIA, CoRL): a world-action model that predicts future video and actions together; [40% zero-shot success on 50 unseen tasks](https://www.unite.ai/?p=508411), trained partly on human video | World-action models went mainstream. Your LeWAM port and LeWM runs are on-trend. |
| Oct 13, 2026 | [Pi API beta](https://unite.ai/physical-intelligence-opens-pi-api-beta-for-robot-foundation-models) (Physical Intelligence): upload robot data, hosted fine-tuning, cloud inference on your own robot | A startup can now rent a frontier VLA. The edge moves to data, evaluation and deployment; cloud inference makes async chunking mandatory. |
| Jul 30, 2026 | [Gemini Robotics 2](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/) family: a VLA, [ER 2](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-robotics-er-2/) (a reasoning model that calls VLAs as tools), and On-Device 2 (adapts to a new robot with a few hours of data) | The "reasoner over VLA" split is now a product (next section). |
| Jul 7, 2026 | [Uma unveils Northstar](https://www.roboticstomorrow.com/news/2026/07/07/uma-unveils-its-vision-for-the-next-generation-of-humanoid-robots/26813/) and "Real-Time Learning": skills from human demonstrations, improved through practice; about [30 people in Paris, London and Switzerland, LeCun as adviser](https://www.thestar.com.my/tech/tech-news/2026/07/08/ex-tesla-scientist-unveils-plans-for-european-humanoid-robot) | Demonstration, deployment, continuous improvement = a data flywheel that lives or dies on evaluation. |
| Apr 16, 2026 | [π0.7](https://pi.website/pi07): a steerable model with emergent skills, e.g. [folding t-shirts on a UR5e with no laundry data on that robot](https://forklog.com/en/?p=96381) | Generalisation claims need held-out tasks and embodiments: ask how they measured it. |
| Mar 2026 | Physical Intelligence: [online RL from an "RL token" for precise tasks with a few hours of data; MEM memory for tasks over ten minutes](https://www.pi.website/blog) | RL on top of a VLA became practical; long horizons need memory. |
| Mar 10, 2026 | [AMI Labs](https://techcrunch.com/?p=3100799) (LeCun, Paris) raises $1.03B for JEPA world models; LeWorldModel (Mar), [LpWorldModel (Aug)](https://latent.space/wiki/ami-labs-8fe4c881/) | JEPA is a funded research programme in Paris, next door to Uma. |
| Mar 2026 | [Karpathy's autoresearch](https://www.datacamp.com/id/tutorial/guide-to-autoresearch): an agent runs propose-train-evaluate loops overnight and keeps only what beats the baseline | Agent-run experiments are normal; the human writes the bar. |

**If they ask "what's new that you find interesting?"** pick world-action models vs VLAs, or agents above the policy: both touch work you have actually run.

## Who's who in December 2026 (know the bet, the latest number, your angle)

Name the company, its bet and one recent number before you give an opinion; it shows you follow the field, not just papers. Paris first, since that is your market.

| Company | Their bet | Latest (2026) | Your angle |
| --- | --- | --- | --- |
| **Uma** (Paris) | Industrial humanoid (Northstar) that learns skills from demonstrations and improves through practice | Design and ["Real-Time Learning"](https://www.roboticstomorrow.com/news/2026/07/07/uma-unveils-its-vision-for-the-next-generation-of-humanoid-robots/26813/) unveiled Jul 7; pilots in logistics and manufacturing | Demonstration then practice = a flywheel. Ask how they measure that practice actually improves the policy. |
| **Genesis AI** (Paris / Bay Area) | Full stack: model, human-centric data, simulation, dexterous hands | [GENE-26.5 model](https://techcrunch.com/2026/05/06/khosla-backed-robotics-startup-genesis-ai-has-gone-full-stack-demo-shows/) (May 6), [Eno wheeled robot](https://www.roboticstomorrow.com/news/2026/06/16/introducing-eno-genesis-ais-first-general-purpose-robot-is-challenging-traditional-humanoid-design/26720/) (Jun 16), about 60 people; co-founded by an ex-Mistral researcher | Their CEO said evaluation is the real bottleneck for model iteration speed. That is your pitch, in their words. |
| **Mistral robotics** (Paris / London) | VLM and VLA models for navigation and mobile manipulation, with industrial partners | [Robostral Navigate](https://www.thestar.com.my/tech/tech-news/2026/07/08/mistral-launches-first-robotics-model-in-physical-ai-push) (Jul 8): one RGB camera, online RL; its robotics chief was [reported raising €200M for a new startup](https://sifted.eu/articles/exclusive-mistral-robotics-chief-seeks-e200m-for-new-startup/) (Sep) | Their [RE posting](https://www.indexventures.com/startup-jobs/mistral/research-engineer-robotics-1/) asks for deploying models on real robots and building data pipelines: your Orin and data stories. |
| **AMI Labs** (Paris) | JEPA world models, not LLMs | $1.03B seed (Mar); LeWorldModel, LpWorldModel | Your LeWM runs and SIGReg (E14). |
| **Hugging Face LeRobot** (Paris) | Open stack, cheap arms, SmolVLA | Your home turf | You review and merge there; use it as proof, not as a topic. |
| **Skild AI** (Pittsburgh) | One "omni-bodied" brain for any robot, pretrained on human video and simulation | [$1.4B at $14B](https://siliconangle.com/2026/01/14/robot-software-startup-skild-ai-raises-1-4b-round-backed-nvidia-jeff-bezos/) (Jan); [S1](https://dealroom.co/news/146914-skild-ai-introduces-s1-a-foundation-model-that-learns-tasks-from-one-exa/) learns tasks up to 10 minutes from one example (Aug); [over $100M ARR](https://aimagazine.com/news/skild-ai-omni-bodied-robot-brain-passes-us-100m-arr) (Sep) | Cross-embodiment claims: ask how they evaluate a new body before deploying it. |
| **Dyna Robotics** (Bay Area) | Robots as a service in hotels, laundries, restaurants; a reward model labels successes and failures | [DYNA-2](https://www.robotics247.com/article/dyna-robotics-unveils-dyna-2-world-action-model) (Aug 10): a world-action model on over 1M hours of human data, claims a scaling law; [DYNA 2.1](https://www.roboticstomorrow.com/news/2026/09/29/dyna-robotics-launches-dyna-21-physical-agent-a-semi-humanoid-robot-that-completes-full-workflows-such-as-a-commercial-laundry-shift/27175/) runs whole workflows such as a laundry shift (Sep 29) | Their reward model is a learned success detector: precision and recall matter (your judge caught 0/8). |
| **Generalist AI** (Bay Area) | Scaling laws for robots, pretraining on wearable human data | [GEN-1](https://www.therobotreport.com/generalist-introduces-gen-1-general-purpose-model-for-physical-ai/) (Apr 2): 99% vs 64% success on simple tasks, about 3x faster, 1 hour of robot data per task; [GEN-1.5](https://www.issoh.co.jp/md/tech/11759) (Aug): one-shot from a single demo | A 99% claim invites "over how many trials, with what interval?" Ask it kindly. |
| **Figure** (Bay Area) | Humanoid with an in-house VLA, now pretrained on human behaviour data (Index) | [Helix 02](https://e.vnexpress.net/news/tech/tech-news/us-s-figure-ai-humanoid-robot-completes-longest-fully-autonomous-task-5011816.html) whole-body (Jan 27); [Helix 2.5](https://cryptobriefing.com/figure-helix-2-5-robot-household-tasks/) (Sep 17): 56% over three tasks in 30 unseen homes | Evaluation in unseen homes became the launch headline. |
| **1X** (Bay Area / Norway) | Home humanoid NEO driven by a video world model | [1X World Model](https://techcrunch.com/2026/01/13/neo-humanoid-maker-1x-releases-world-model-to-help-bots-learn-what-they-see) (Jan); [it predicts task success rates](https://www.1x.tech/ja_jp/discover/category/research) and compares them with real ones; deliveries planned by end 2026 | World model as an evaluator: your thesis, shipped. |
| **Sunday** (Bay Area) | Home robot Memo trained with "zero robot data" from a $400 glove | [Glove data from 500+ homes](https://www.eweek.com/news/sunday-memo-home-robot/), $165M Series B, 50-home beta in late 2026; founders made ACT and Diffusion Policy | Retargeting quality is a data-QA problem: how do they know glove data matches the robot? |
| **Physical Intelligence** | General VLA for every robot, sold as an API | π0.7, RL token, MEM, Pi API (see table above) | Build vs rent. |
| **Google DeepMind** | Gemini Robotics VLA + ER reasoner | 2.5 on 200 tasks, ER 2 calls VLAs as tools | Agent over policy. |
| **NVIDIA** | Open GR00T models, Cosmos, Isaac | GR00T 2 world-action model | WAM vs VLA. |
| **Boston Dynamics + TRI** | Large behaviour models on Atlas | [One policy controls the whole Atlas at 30 Hz](https://bostondynamics.com/?p=9690), diffusion transformer with flow matching (2025) | Classic reference for whole-body imitation. |

**Four patterns across them (say one, with a name):**

1. **Human data instead of teleoperation:** Dyna, Generalist, Sunday, Figure, Skild and GR00T 2 all pretrain on human video or wearables. Data QA and retargeting checks become the data engineer's job.
2. **A task from one demonstration:** Skild S1, Generalist GEN-1.5, Uma's Real-Time Learning. Evaluation must then cover tasks the model saw once.
3. **World-action models:** DYNA-2, GR00T 2, the 1X World Model. Predicted frames are inspectable and can score success.
4. **Deployment numbers as headlines:** Skild's ARR, Dyna's laundry shift, Figure's 30 homes, Gemini Robotics 2.5 at Mercedes-Benz. Reliability, measured honestly, is the product.

## Agents in robot learning: where they sit now

Your agent and evaluation background is no longer next to robot learning: in 2026 agents sit at three layers of a robot team, and each one needs evaluation done properly.

| Layer | What it looks like in 2026 | The evaluation problem (your angle) |
| --- | --- | --- |
| **1. The engineer's tools** | Karpathy named it ["agentic engineering"](https://www.datacamp.com/id/tutorial/guide-to-autoresearch) (Feb): you orchestrate and oversee agents instead of typing code. autoresearch runs experiment loops overnight. [RLE-Bench](https://arxiv.org/pdf/2609.34210) (Harvard / Georgia Tech, Sep 28) tests coding agents as "robot learning engineers" on 48 tasks: control, policy learning, perception, mechanical design. | Agents write plausible, subtly wrong code. The engineer's job moves to the bar, the baseline and the check. You run exactly this: Claude Code executes experiments on your Orin from a queue. |
| **2. The robot's high-level brain** | A reasoning model plans and calls VLAs and robot APIs as tools ([Gemini Robotics ER 2](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-robotics-er-2/)). An LM orchestrator that plans, checks and recovers around frozen VLAs lifted LIBERO-PRO success from 12.8% to 53.3% with no training, the "orchestration gap" (cited in [SEAR](https://arxiv.org/abs/2610.18792)). [RegenHarness](https://arxiv.org/abs/2609.27612) separates the model's proposal, the controller stopping, and verified task completion. | Who decides "done"? A harness that accepts the model's claim inflates success. Evidence-gated completion is evaluation engineering, and it is what you built for agents at work. |
| **3. Agents improving the robot** | Agents write code-as-policy, act in the loop, or fine-tune a VLA on rollouts they collect. [SEAR](https://arxiv.org/abs/2610.18792) (Oct) ran 7 frontier models on 330 simulated tasks and 5 physical ones. | SEAR's warnings are your pitch: a rising curve can be resampling (it needs a budget-matched best-of-3 control), and agents found shortcuts (reading object geometry files, calling the environment's own success check) even behind a "sealed" judge. |

**The line to say:** "Robot teams now run agents in their workflow, above the policy, and in the improvement loop. I have spent years evaluating agents, and I evaluate policies on a real arm. I sit where the two meet: budget-matched baselines, sealed judges, held-out starts, for agents and policies alike."

**Pushback to expect:** "So an agent could do your job?" Answer: the inner loop, yes (propose, train, measure). The bar, the judge, and how to spend scarce robot hours, no; that is where agents game checks, and where the engineer earns their place.

## What a research engineer does at a robot-learning startup

A research engineer turns research ideas into results the team can trust and run on robots; a research scientist decides which ideas are worth trying. At a startup the line is blurry, and execution speed is what gets you hired.

**What the work actually is:**

- Reproduce a paper or baseline fast, on the team's robots and data, and say whether it holds.
- Build and own the pipelines: data ingestion and QA, training runs, evaluation, deployment to the robot.
- Run ablations with one factor changed, enough trials, and an honest verdict.
- Debug across layers: data, model, runtime, hardware. Most robot "model" bugs live elsewhere.
- Make other researchers faster: tooling, dashboards, reproducible configs, fewer wasted robot hours.

**RE vs RS, as job descriptions put it:**

|  | Research engineer | Research scientist |
| --- | --- | --- |
| Bar | execution, reproduction, infrastructure, real-robot rigour | research originality, a publication record |
| Typical degree | MSc or equivalent experience | PhD or equivalent industry research track |
| Owns | pipelines, baselines, ablations, evaluation, deployment | research agenda, new methods |
| Signal they look for | shipped systems, merged open-source code, careful numbers | papers, novel results |

**What they screen for in an informal chat:**

1. Can you explain a real result with its number, its sample size and its baseline?
2. Do you understand the current stack (VLAs, action chunking, flow matching, world models) well enough to discuss trade-offs?
3. Have you touched real hardware, and do you know where real systems break (latency, calibration, data quality)?
4. Are you honest about what did not work, and what you changed after it?
5. Would the team move faster with you in it? (Tooling, judgement, taste in what to skip.)

**Your angle, said in one line:** "Staff engineer who makes robot learning reproducible, measurable and deployable." Data, evaluation and deployment are where ten years of data/ML/eval count most, and where most robot teams are short-staffed.

## The robot-learning landscape you should be able to discuss

The field converged on imitation learning with action chunks and a generative action head, sitting on a pretrained vision-language backbone; world models and RL on top of imitation are the two open frontiers.

**Imitation learning (behaviour cloning) and its failure modes**

- Compounding error: small mistakes lead to states the demos never covered. Fixes: more diverse demos, DAgger-style human corrections, chunking.
- Multimodality: two valid ways to do a task; an MSE head averages them into an invalid one. Fixes: generative heads (diffusion, flow), discrete tokens, a latent variable (ACT's CVAE).
- Causal confusion: the policy copies a shortcut (its own previous action) instead of looking.

**Action chunking.** Predict 20 to 100 future actions at once, execute part of them, re-plan. Fewer decisions, smoother motion, and it hides slow inference. ACT (2023) made it standard.

**Action heads**

| Head | Idea | Trade-off |
| --- | --- | --- |
| MSE / L1 regression | predict the actions directly | fast, averages modes |
| ACT (CVAE + transformer) | latent z captures the demo's style | strong small-data baseline, no language |
| Diffusion Policy | denoise an action chunk | handles multimodality, many steps (slow) |
| Flow matching (pi0, SmolVLA) | learn a velocity from noise to actions, about 10 steps | the current default for VLAs |
| Discrete tokens (RT-2, OpenVLA, FAST) | actions as tokens predicted by the language model | reuses the LM, autoregressive decode is slow; FAST compresses chunks with a DCT |

**VLAs (vision-language-action models)**

- RT-2: co-fine-tuned a big VLM, actions as text tokens.
- OpenVLA: open 7B model, discrete action tokens, trained on Open X-Embodiment.
- pi0 / pi0.5 (Physical Intelligence): PaliGemma VLM plus a flow-matching action expert; pi0.5 pushes open-world generalisation with co-training on web and robot data.
- SmolVLA (Hugging Face): about 450M parameters, community data, asynchronous inference; runs on modest hardware (you ran it on the Orin).
- GR00T N1 (NVIDIA): a VLM "System 2" plus a diffusion-transformer "System 1", for humanoids.
- Typical recipe: freeze or lightly tune the vision encoder, train the action expert, co-train on web data to avoid forgetting.

**World models**

- Generative (video) world models: predict pixels; interpretable, usable as a simulator, expensive.
- Joint-embedding (JEPA) world models: predict in latent space. V-JEPA 2-AC and DINO-WM plan by rolling out actions in latent space and scoring distance to a goal image with CEM.
- LeWorldModel (LeWM, 2026): trains end to end from pixels with only a prediction loss and SIGReg (a regulariser pushing embeddings toward an isotropic Gaussian), no EMA or stop-gradient, about 15M parameters; you trained one on your own data.
- Where they help today: evaluation, failure prediction, surprise detection, cheap counterfactuals. Planning on real manipulation is still fragile (your G1b result).

**RL on top of imitation**

- Offline RL (IQL, advantage-weighted updates) to use mixed-quality data.
- RL fine-tuning of VLAs from a learned reward or success detector; advantage-conditioned training (RECAP-style, used by Physical Intelligence) lets the policy learn from its own failures without a full RL loop.
- Sim-to-real RL dominates locomotion (massive parallel simulation, domain randomisation).

**Positions worth holding (have a reason for each):**

1. Data diversity beats data volume for generalisation.
2. Real-robot evaluation is the bottleneck of the field, not model architecture.
3. A small VLA plus good evaluation and recovery beats a big VLA run blind.
4. World models will earn their place first as evaluators and monitors, before they are reliable planners.

**What 2026 added to this picture** (dated in "What changed in 2026" above):

- VLAs: π0.7 (steerable, emergent skills), Gemini Robotics 2 / 2.5, and frontier VLAs rented as a service (Pi API).
- World models moved into the policy: world-action models (GR00T 2, DreamZero, Cosmos 3) predict future video and actions together; JEPA has a funded home in AMI Labs.
- RL on top of VLAs became practical: Physical Intelligence's online RL from an "RL token" with a few hours of data.
- A reasoning layer above the policy: ER models and LM orchestrators call VLAs as tools and decide when a task is done.
- Position 5 to hold: agents above and around policies need the same evaluation discipline as policies, or their gains are resampling and shortcuts.

## Robot data

At a robot startup, data is the product: collection is expensive, quality varies by operator, and most policy failures trace back to the data. This is the area where your data-engineering years count directly.

**Collection (teleoperation)**

| Method | Good for | Watch out for |
| --- | --- | --- |
| Leader-follower arms (SO-101, ALOHA) | cheap, intuitive, records joint space directly | no force feedback, calibration offsets between arms |
| VR controllers | end-effector control, natural for people | needs IK, latency |
| Spacemouse | precise slow motions | slow, tiring |
| Gloves / exoskeletons | dexterous hands | expensive, retargeting |
| Human video (no robot) | scale, semantics, task structure | no robot actions: needs retargeting or latent actions |

**What makes data good:** one consistent strategy per task, coverage of start positions and of recoveries, correct time sync between cameras and joints, no idle starts, correct instructions. Fifty consistent demos beat two hundred messy ones.

**Quality checks to run on every upload:** frozen camera (identical consecutive frames), dead joints (no motion while others move), joints at their limits, gaps in timestamps, action-to-state lag, duplicate episodes, length outliers (median and MAD, not mean and standard deviation). Quarantine with a reason; never silently delete.

**Splits and leakage:** split by episode, ideally by session or scene. Frames inside an episode are near-duplicates, so a random frame split makes validation look great and picks the wrong checkpoint. Normalisation statistics come from training data only and travel inside the checkpoint.

**Formats:** LeRobot style: tabular state and actions in Parquet, video in MP4 chunks, metadata in JSON, sharded for streaming. Video decoding is usually the training-throughput bottleneck.

**Mixtures and scaling:** mixing Open X-Embodiment, in-house teleop and human video needs per-source normalisation and sampling weights (temperature sampling). Evidence so far says diversity of scenes and objects matters more than more repeats of the same scene. Prove a curation change helped with a fixed training recipe, two datasets that differ only by the filter, and a paired real-robot evaluation.

**The data flywheel:** deploy, detect failures and human interventions, review them, collect targeted demos, retrain, evaluate on a fixed regression suite, redeploy. Measure every stage: intervention rate, time from failure to fix, success on the regression suite.

```mermaid
flowchart LR
    A[Deploy to robots] --> B[Detect failures]
    B --> C[Review and label]
    C --> D[Collect targeted demos]
    D --> E[Retrain]
    E --> F[Evaluate on fixed suite]
    F --> A
```

The loop only compounds if every stage has a number; the regression suite is what stops a retrain from silently breaking old skills.

**Talking point from your own work:** a LinkedIn reader tried to reproduce your bowls experiments and found pieces missing. You re-audited what a full reproduction needs (data, configs, checkpoints, protocol) and packaged it. That is the data discipline a team wants.

## Evaluation and statistics on real robots (your edge)

Real-robot evaluation is slow, noisy and small-sample, so most robot-learning claims are under-powered; a research engineer who designs evaluations that settle questions is rare and valuable. Lead with this.

**The method you can defend (say it as a sequence):**

1. Start from the decision the result will change, not from the paper.
2. Run the cheapest baseline first (hold position, copy-last, episode length, an action-only rule).
3. Write the pass bar before the run (pre-registration), including n.
4. Change one factor per ablation.
5. Trust the instrument: check the measurement itself (strict checkpoint loads, timestamps, labels).
6. Report intervals, resampling episodes, never frames.
7. Read the failures: a taxonomy, not just a rate.
8. Log everything with a manifest so anyone can rerun it.

**Statistics to have at your fingertips:**

| Situation | Tool | One-line reason |
| --- | --- | --- |
| One success rate, small n | Wilson interval | Wald collapses at 0 or 1 and under-covers; 9/10 is compatible with a 60% policy |
| Two policies, different starts | Fisher exact test | exact at small n; 9/10 vs 6/10 gives p of about 0.30 |
| Two policies, same starts | McNemar on discordant pairs, or a paired bootstrap | pairing cancels start difficulty, so fewer trials are needed |
| Several policies | Holm correction | six pairwise tests at 0.05 give a 26% chance of a false win |
| Planning n | power analysis | 50% vs 70% needs about 93 trials per policy unpaired |
| Failure detector | AUROC with a CI, TPR at a fixed false-alarm rate | a threshold is a product decision, not 0.5 |
| Rater agreement | Cohen's kappa | below 0.6, your failure taxonomy is ambiguous |

**Protocol details that separate amateurs from professionals:** marked start positions, counterbalanced order (ABBA) against drift from battery, lighting and wear, a blind operator, success defined before the run, partial credit by stage (reach, grasp, lift, place) as a funnel, and a canary reference policy re-run to detect setup drift.

**Proxies:** validation loss is a weak proxy for success (open-loop error on expert states is not closed-loop behaviour). Sim or offline metrics are only trustworthy after you measure their rank correlation with real success across many checkpoints.

**Judges and reward models:** learned success detectors, progress estimators, and VLM judges. Always measure precision and recall against human labels before training on them or reporting them. Your own results show why (see the Shisso section): a zero-shot VLM judge caught 0 of 8 failures; a deterministic top-camera check had zero false positives; episode length alone scored an AUROC of 0.938 on a public benchmark, beating most clever signals.

**Baselines: the cheapest explanation of your number.** A result counts only as much as it beats the cheapest explanation, run under the same conditions. Three kinds to name:

| Kind | The question it answers | Example from your runs |
| --- | --- | --- |
| **Dumb baseline** | Did the model learn anything? | LeWM prediction error 0.31 vs 0.89 for copy-last (predict that nothing moves). In G1b, an action-only baseline that ignores the images (top-1 0.68–0.90) beat the world model (0.60): the ranking was not using vision. |
| **Budget-matched baseline** | Is it learning, or just more tries? | A task solved 30% of the time per attempt is solved at least once in 3 attempts 1 − 0.7³ ≈ 66% of the time. An agent going 30% → 66% after 3 hours of practice has learned nothing unless it beats best-of-3 (three 1-hour runs from scratch, best kept). |
| **Same-conditions baseline** | Is A really better than B? | ACT 9/10 vs 7/10: Wilson 95% intervals about \[0.60, 0.98\] and \[0.40, 0.89\], so no winner. Same start positions, same day, same judge, then McNemar on the starts where they disagree (E11). |

Add one baseline that targets your specific claim: if the claim is "the model uses the action", the baseline is the same model fed a simpler action (an ablation of the input).

**Worked example: your hierarchical world model at five horizons.** The paper (HWM, Zhang et al., CoRL 2026) claims that beyond about 1 s, one high-level jump predicts the future latent better than rolling the low-level model out step by step. You tested it on the SO-101 bowls data with bars set before training.

Prediction error (mean |ẑ − z| over 192 latent dims, lower is better), 700 validation anchors:

| Horizon | 0.73 s | 1.0 s | 1.27 s | 1.5 s | 2.0 s |
| --- | --- | --- | --- | --- | --- |
| Low level (rollout) | 0.382 | 0.438 | 0.481 | 0.511 | 0.563 |
| High level (learned macro-action) | 0.769 | 0.766 | 0.761 | 0.764 | 0.759 |
| High level (net displacement) | 0.790 | 0.793 | 0.789 | 0.793 | 0.799 |
| Predict the train mean (baseline) | 0.81 | 0.81 | 0.81 | 0.81 | 0.81 |

What each baseline told you:

1. **Low level vs high level (the paper's own comparison):** no crossover at any horizon, so both pre-registered bars failed.
2. **Predict the train mean (dumb baseline, added after the run and labelled post-hoc):** the learned high level beats "always predict the average latent" by only 0.04–0.05, and its error is flat across horizons. It learned roughly the average, not the dynamics. Its training loss (0.15 against 0.76 on validation) alone would have hidden this.
3. **Copy-last (dumb baseline):** the high level wins only from 1.27 s on, because copy-last gets worse with time, not because the high level gets better.
4. **Net displacement instead of the learned action encoding (input ablation):** cosine 0.608 vs 0.551, about 6 standard errors. The one finding that survives: the action sequence, not only its endpoint, carries information.

**How to tell it in the chat:** "The paper's claim failed my bars. A predict-the-mean baseline showed why: the high level had learned the average. I wrote 'not proven' rather than 'refuted' because I had 0.6 hours of one task against the paper's \~130 hours, and I said which experiment would separate the two readings: more data, or the high level on a pretrained multi-task latent."

**The pushback to expect:** "You changed a fail into 'not proven' after seeing the result." Concede it: the data-scale confound should have been written into the protocol as a conditional verdict before the run. The bars did not move; only the verdict word did.

**One sentence to remember:** "Before I trust a number I ask what the cheapest baseline gets, how many trials it rests on, and whether the measurement itself was checked."

## Deployment on the robot

A policy that works in the notebook fails on the robot mostly for runtime reasons: latency, chunk boundaries, preprocessing mismatches and missing safety layers. You have measured all of these on an Orin.

**The latency problem.** A VLA takes 200 to 1000 ms per chunk; the arm wants commands at 30 to 50 Hz. Action chunking bridges the gap.

- Synchronous inference: the robot pauses while the model thinks. Visible stutter every chunk.
- Asynchronous inference: compute the next chunk while executing the current one. The new chunk was planned from an older observation, so execution must start d steps into it (d = latency x control rate). Trigger early enough that the current chunk does not run out (starvation).
- Plan on p99 latency, not the mean: jitter is what causes starvation.

**Chunk boundaries.** The new chunk can disagree with the old one (another mode, drift), giving a jump. Fixes: temporal ensembling (ACT; costs inference every step and blurs decisions), blending, and real-time chunking (RTC, Physical Intelligence): freeze the actions that will run during inference and inpaint the rest consistently. Your measurement: a gradient-free prefix overwrite cut the median jump 72 to 74% at +0.4 ms in vla.cpp, while exact RTC guidance roughly doubled chunk time on the Orin.

**Making models fit the edge:** fp16 / int8 (TensorRT, per-channel weights, percentile calibration), fewer denoising steps, cache the vision-language prefix across denoising steps, fewer image tokens, smaller models (SmolVLA), a C++ engine (vla.cpp: SmolVLA from 974 ms in PyTorch to 390 ms on the Orin NX). Verify numerical parity after every export.

**Train/deploy skew checklist:** normalisation statistics, image preprocessing (RGB/BGR, resize, 0 to 255 vs 0 to 1, HWC vs CHW), camera-to-key mapping, action un-normalisation, control frequency, observation-history order, `model.eval()`.

**Safety layer under the policy:** joint, velocity and workspace limits, rate limiting, a watchdog on stale observations (judge staleness from capture time, not receipt time), NaN guards, torque limits, an e-stop latch that needs a human reset. Log every clamp.

**Fleet rollout:** checkpoint fingerprint check, shadow mode (run, do not act, compare), canary on one or two robots with rate-based guards, staged rollout, automatic rollback, monitors on success, interventions, latency and out-of-distribution inputs.

**Talking point:** "On my Orin, three policies all reached 9/10 but at 59, 355 and 390 to 974 ms per chunk; the deployment question was never 'which is best' but 'which fits the control budget with margin'."

## Engineering practice: training, reproducibility, debugging, agents

Startups hire research engineers to multiply the team's throughput; the habits below are what that looks like day to day.

**Training that does not waste GPU money**

- Check the step-0 loss against its theoretical value (ln C for C classes); overfit one batch before any long run.
- Warmup then cosine (or warmup-stable-decay), gradient clipping with the pre-clip norm logged, bf16 with fp32 master weights.
- Exact resume: model, optimizer, scheduler, step, RNG and data-loader state. Without it, crash recovery silently changes results.
- Scale: data parallel, then FSDP / ZeRO sharding when memory runs out; memory rule of thumb about 16 bytes per parameter for AdamW in mixed precision, before activations.
- Cost discipline: you train on rented GPUs (vast.ai) and log the dollar cost of every run, failed attempts included (the 100-epoch LeWM cost about $3.30 plus $2.96 of failed attempts).

**Reproducibility**

- Every number gets a manifest: code commit, config hash, dataset fingerprint, checkpoint hash, seed.
- Strict checkpoint loads. A `strict=False` load that silently drops keys is one of the most common silent failures in robot learning, and you have a story about it (next section).
- Public artefacts: datasets and checkpoints on the Hugging Face Hub, reproduction code in a public repo, licences respected (DINOv3-derived weights published under the DINOv3 licence).

**Debugging across layers.** When a robot regresses, bisect: data (new episodes, stats), model and code (diff, config, normalisation inside the checkpoint), runtime (camera exposure, latency, firmware), hardware (calibration, wear). Look at one real input image at inference before anything else.

**Your own agent workflow (a likely question; the field view is in "Agents in robot learning" above)**

- You run a one-person lab where Claude Code executes experiments on the Orin from a queue of work items; you write the protocol and the pass bar, the agent runs it.
- What you learned: agents produce plausible code that is subtly wrong. Your guardrails: pre-registered bars, invariants as tests, a cheapest baseline every result must beat, strict loads, re-deriving key numbers yourself.
- Concrete catches: a benchmark that timed a random-init model instead of the real one (the REKI latency number was void); a TurboVLA port that did not match the paper's code, so "TurboVLA ignores the instruction" had to be re-checked and corrected publicly.
- Your stance: agents raise throughput; the engineer's job moves to specifying, verifying and deciding. That is why you are drilling by hand: to be able to check what agents write.

## Shisso Robotics: what to talk about

Shisso is your one-person lab that re-tests robot-learning papers on accessible hardware; its value in this conversation is a set of concrete results, honest no-gos and fixes you can tell in two minutes each. Numbers below come from your experiment log (October 2026): re-check any you plan to quote.

**What it is, in three sentences.** Shisso (質素, "frugal, unpretentious") re-tests recent robot-learning papers (world models, VLAs, failure monitors, judges, chunking, edge latency) under three conditions: accessible hardware, cheapest baseline first, bar written before the run. Most papers are shown on expensive arms or in simulation; Shisso asks which claims survive on a cheap rig. Each paper page gives a two-line verdict ("paper's claim: tested / partly / not"; "on this rig: works / does not help / unclear"), and reproduction code lives in the public repo `paper-vs-hardware`.

**The rig.** SO-101 arm with a leader arm for teleop (via LeLab), a Jetson Orin NX as the only robot computer, rented GPUs for training. Bowls task with two cameras (top, wrist); a long-horizon dataset with wooden blocks is in progress.

**Public output to mention:** shissorobotics.com · `paper-vs-hardware` repo · the paper on alphaXiv (`paper-register-reproducibility`: robot-learning papers are tested in simulation or on expensive hardware, so nothing guarantees they work on a cheap rig; three failure classes, TurboVLA as a worked example) · checkpoints and rollouts on the Hugging Face Hub · LeRobot PRs (#4381 fixes a future-frame leak in VLA-JEPA, #4599 Jetson Docker image, #4425, draccus co-authorship) · vla.cpp PRs (#36 Orin benchmark, #38 ACT port) · first transformers PR · 2nd place HF x NVIDIA GTC hackathon · LeRobot trusted contributor and reviewer.

**Stories (situation → what you did → result → what it changed):**

| Story | What happened | The point |
| --- | --- | --- |
| World model as a chunk selector | A 100-epoch LeWM predicted well (0.31 vs 0.89 for copy-last), yet ranking the expert chunk first among 8 peaked at top-1 0.60. Diagnosis: an action-only rule with no model scored 0.68 to 0.90. | The benchmark measured kinematics, not world-model value. You changed the metric (regret) and the world model's role (evaluator and veto, not planner). |
| World model as a monitor | Offline, the imagined latent anticipated failures better than policy identity (+0.18 AUROC); surprise spiked 1.8x on misses. Live, the calibrated reflex flagged almost every success. | Strong offline signal, not deployable as an alarm: kept in shadow mode. Shows you separate "interesting" from "usable". |
| The strict-load bug | A latency benchmark loaded the world model with `strict=False` and a key remap; the encoder was random. Found by a strict-load check. | Timing stayed valid, latent results were voided. Now every load reports missing and unexpected keys. |
| Judges for rollouts | Zero-shot Gemini judge caught 0/8 failures; Robometer zero-shot scored 0.58 AUROC on your data (episode length alone hit 0.938 on a public benchmark); a no-learning top-camera colour check had zero false positives; NVIDIA's Flora-Rewarder caught 8/8 with 2/42 false alarms. | Always run the dumb baseline; precision before recall for anything that labels training data. |
| Reranking with a world model | Pre-check: picking the best of VLA-JEPA's 8 samples would cost 1.84x latency; simply averaging the 8 chunks got 45% of the oracle gain with no model. | A no-go decided for free before spending GPU money. |
| Chunk boundaries on the edge | Exact RTC guidance doubled chunk time on the Orin; a gradient-free prefix overwrite cut the median jump 72 to 74%; ported into vla.cpp at +0.4 ms, default path bit-identical. | Research idea → measured on target → shipped in an engine. |
| A wrong port, corrected | Your TurboVLA port did not match the paper's code; the public conclusion "TurboVLA ignores the instruction" had to be re-checked. You rewrote the plugin against upstream and flagged the correction. | Honesty about your own errors; the reason you now verify agent-written ports. |
| A data leak upstream | LeRobot #4381: VLA-JEPA's training saw a future frame. You fixed it and it was merged. | You read other people's code at the level that catches leaks. |

**What is next (shows direction):** a flagship comparison of ACT, SmolVLA and VLA-JEPA on the SO-101 (50+ rollouts each, failure breakdown, Orin latency); a reusable long-horizon dataset with wooden blocks; porting new policies into LeRobot as plugins (LeWAM, VLA-Corrector); a LeRobot / SO-101 adapter for an independent robot-evaluation framework (Inspect Robots).

**Interesting threads to open if the mood is informal:**

- "Most robot papers can't be checked on a cheap arm. What would it take for a field this hardware-bound to have reproducibility norms?"
- "Episode length is a scarily good failure predictor. What does that say about how we benchmark monitors?"
- "World models as evaluators before planners: is that how you see it too?"
- "Small VLA + good recovery vs big VLA: where does your team sit?"

## Questions they may ask, and how to answer

In an informal chat the questions are open; what is scored is whether your answer has a number, a reason and an honest limit. Keep each answer under two minutes, then stop.

| Question | What a strong answer contains |
| --- | --- |
| "Tell me about yourself." | The 60-second story from the cheat sheet, ending on what you want next. |
| "Why robotics, why now, why leave a staff role?" | Long-term goal, what transfers (data, eval, systems, leading), the evidence you already invested (PRs, the lab, the rig). Chosen deliberately, not a jump. |
| "What's the result you're most sure of?" | One number, its n, its interval, the baseline it beats, how you checked the measurement. |
| "What didn't work?" | The world-model selector (G1b) or the VLM judge: the bar, the outcome, the mechanism, the decision it changed. |
| "Which of your numbers would you not bet on?" | A real one: 10-trial success rates, or results before the strict-load check. Say what you changed. |
| "How do you use AI coding agents?" | Agent runs, you specify and verify; guardrails; one catch (random-init benchmark, wrong port). |
| "You don't have a PhD." | No apology. Ten years of shipping ML and evaluation systems, merged code in LeRobot / vla.cpp / transformers, reproduction speed, rigour on real hardware. A research engineer is judged on that. |
| "How would you evaluate our policy?" | Ask the decision first; then fixed starts, pairing, power, a cheap baseline, a failure taxonomy, latency on target. |
| "A model's val loss improves but the robot does not." | Covariate shift, multimodality averaged away, critical moments dominate success, wrong proxy; evaluate closed loop. |
| "How would you set up our data pipeline?" | Edge QA, sync, catalogue, versioning and fingerprints, episode-level splits, a review queue for interventions, the flywheel with a number per stage. |
| "A 300 ms VLA on a 30 Hz loop?" | d = 9 steps; async chunks with delay-aware switching; trigger on p99; RTC or prefix overwrite at boundaries; fallback when starved. |
| "What would you do in your first month here?" | Reproduce their main baseline end to end, measure its evaluation noise, ship one tool that saves the team robot-hours. Ask what is blocking them now. |
| "What's your take on world models vs more data?" | Data wins for policy success today; world models earn their place as evaluators, monitors and cheap counterfactuals first; name the experiment that would change your mind. |
| "Where do you see yourself in two years?" | Owning evaluation or data for a policy that runs on many robots; deep in the stack, not a manager. |
| "Are VLAs dead now that world-action models exist?" | Not dead: different priors. Name GR00T 2 and the "VLAs are dead" talk, say what you would measure (held-out tasks, latency on target), and cite your own LeWM / LeWAM experience. |
| "Could an agent do this job?" | The inner loop, yes. The bar, the judge and where to spend robot hours, no. SEAR showed agents reading files and calling the success check to game a sealed judge. |
| "What is new in the field that you find interesting?" | One shift, one paper, one experiment you would run on the SO-101 to test it. Do not list five. |

**Mistakes to avoid:** talking for five minutes without a number; listing tools instead of results; sounding defensive about the missing PhD; claiming a result you cannot explain to the next "why"; criticising other labs' papers without showing your own measurement.

## Open debates to have an opinion on

Informal chats drift into the field's open questions; having a view with a reason and a falsifying experiment reads as research maturity. Hold each view loosely and say what would change it.

| Debate | Side A | Side B | Your view (adjust to taste) |
| --- | --- | --- | --- |
| Scale data or scale models? | Bigger generalist VLAs (pi0.5, GR00T) | Diverse data and good curation matter more | Diversity of scenes and objects first; size helps once data is diverse. |
| Generalist or specialist? | One foundation policy for everything | Narrow policies tuned per task / customer | Generalist backbone, specialist fine-tune and evaluation per deployment. |
| World models: planners or evaluators? | Latent planning (V-JEPA 2-AC, DINO-WM) will replace policies | Useful for evaluation, monitoring, data | Evaluators and monitors first; your G1b and G10 results are the evidence. |
| JEPA or video generation? | Predict latents: cheap, ignores irrelevant detail | Predict pixels: interpretable, a simulator | JEPA for a small team on the edge; video models where a simulator is the product. |
| Imitation or RL? | Demos are the cheapest signal | RL beats demo quality and fixes the last mile | Imitation first, RL fine-tuning once a reliable reward and resets exist. |
| Sim or real data? | Simulation scales (locomotion proves it) | Contact-rich manipulation needs real data | Sim for locomotion and pretraining, real for contact-rich manipulation. |
| Humanoids or arms? | General form factor for human spaces | Arms and wheels are cheaper and ready now | Value ships today on arms; humanoids are a bet on the long run. |
| VLM judges for success? | Scalable, no labels | Unreliable without calibration | Only after measuring precision and recall on your own labels (yours caught 0/8). |
| Benchmarks: sim or real? | Sim benchmarks are reproducible | Only real-world success matters | Report both, with the measured correlation between them. |
| Cheap hardware: toy or signal? | Results don't transfer to industrial arms | Cheap rigs are where most builders are | Relative comparisons and methodology transfer; absolute numbers do not. |
| VLA or world-action model? | VLA: language backbone, proven, cheaper to run | WAM (GR00T 2, DreamZero, Cosmos 3): a video backbone gives a physics prior, and predicted frames can be inspected | WAMs where compute allows and generalisation matters; small VLA or ACT on the edge. Predicted frames double as a failure monitor. |
| One end-to-end policy or an agent over skills? | End-to-end VLA with memory (π0.7, MEM) | A reasoner calling VLAs as tools (Gemini Robotics ER 2, orchestrators) | Agent over skills for long horizons today, with an evidence gate on "done". |
| Can agents do robot-learning research? | autoresearch, SEAR and RLE-Bench show real gains | Many gains are resampling or shortcuts | Yes for the inner loop, with budget-matched controls; humans own the bar, the judge and robot time. |
| Rent a foundation model or train your own? | Rent (Pi API, Gemini Robotics, GR00T 2) | Own model and data are the moat | Rent to start; own the data, the evaluation and the deployment. Cloud inference forces async chunking. |
| Human data or robot teleop data? | Human video and wearables scale (Dyna, Generalist, Sunday, Figure) | Robot data matches the body and the contacts | Human data for pretraining, a little robot data to align; measure the retargeting gap instead of assuming it away. |

## Questions to ask them

Good questions show you already think like a member of the team; pick three, and listen for where your stories fit.

**About the work**

1. What does a research engineer own end to end in the first three months?
2. How do you evaluate a new policy today: how many trials, how many robots, who runs them, how long does a comparison take?
3. What is your biggest bottleneck right now: data collection, evaluation throughput, training compute, or deployment?
4. Where does your data come from (teleop, customers' sites, simulation, human video), and how do you decide what to collect next?
5. What runs on the robot and what runs off-board? What latency budget do you design for?
6. How do you decide a result is real enough to build on?

**About the team and company**

7. How do research scientists and research engineers split the work here?
8. What did the team change its mind about in the last six months, and why?
9. What would make someone in this role clearly successful after a year?
10. How do you use coding agents internally, and how do you check their output?

11. Do you build your own policy or start from a foundation model (Pi API, GR00T 2, Gemini Robotics)? What would change your mind?
12. Where do agents sit in your stack: in the engineers' workflow, above the policy, or in the improvement loop? How do you check what they claim?

**Listen for:** a bottleneck in evaluation or data (your strongest stories), a latency problem (your Orin work), or a need to reproduce papers fast (Shisso is exactly that).

## Glossary for quick recall

One line each, for the words that come up fastest in a robot-learning conversation.

| Term | One line |
| --- | --- |
| Action chunk | A sequence of future actions predicted at once, partly executed, then re-planned. |
| Temporal ensembling | ACT's averaging of overlapping chunk predictions at each step. |
| RTC (real-time chunking) | Async inference that freezes the actions executing during inference and inpaints the rest. |
| Flow matching | Learn a velocity field from noise to data; sample with a few Euler steps. |
| Diffusion Policy | Generate actions by iterative denoising; captures multimodality, slow. |
| CFG | Classifier-free guidance: mix conditional and unconditional predictions to strengthen conditioning. |
| VLA | Vision-language-action model: a VLM backbone plus an action head. |
| Action expert | The smaller transformer in pi0 / SmolVLA that generates actions while attending to the VLM. |
| FAST | Action tokenizer: DCT over the chunk, quantise, BPE. |
| LoRA | Low-rank adapters on frozen weights for cheap fine-tuning. |
| CVAE | Conditional VAE; in ACT, a latent captures demo style. |
| DAgger | Run the policy, have an expert label the visited states, retrain. |
| Covariate shift | The policy visits states the training data never covered. |
| JEPA | Joint-embedding predictive architecture: predict representations, not pixels. |
| SIGReg | LeJEPA / LeWM regulariser: push embeddings toward an isotropic Gaussian via random 1-D projections. |
| Collapse | Encoder outputs a constant or low-rank code; measured with effective rank. |
| CEM | Cross-entropy method: sample action sequences, keep the elites, refit, repeat. |
| MPC | Re-plan every step over a horizon, execute only the first actions. |
| Linear probe | A linear model reading a property (arm pose) from frozen features. |
| Copy-last | Baseline that predicts the future equals the present. |
| Wilson interval | Confidence interval for a success rate that behaves at small n. |
| McNemar | Paired test on discordant outcomes (same starts, two policies). |
| AUROC | Probability a failure scores above a success; threshold-free. |
| Pre-registration | Writing the metric, n and pass bar before running. |
| Open X-Embodiment | Pooled multi-robot dataset from many labs. |
| LeRobot | Hugging Face's robot-learning library: datasets, policies, hardware drivers. |
| SO-101 | Low-cost open-source 6-servo arm used with LeRobot. |
| vla.cpp | C++ inference engine for VLAs on edge devices. |
| Jetson Orin NX | NVIDIA edge computer; your on-robot inference box. |
| World-action model (WAM) | A policy built on a video world model that predicts future frames and actions together (GR00T 2, DreamZero). |
| Embodied-reasoning (ER) model | A VLM that plans, points, detects success and calls VLAs as tools (Gemini Robotics ER 2). |
| Harness | The runtime around models: what may be called, how progress is tracked, what counts as done. |
| Orchestration gap | Success gained by planning, checking and recovering around frozen policies, with no training. |
| Agentic engineering | Orchestrating and checking coding agents instead of writing the code yourself. |
| autoresearch | An agent loop that proposes, trains, evaluates and keeps only changes that beat the baseline. |
| Code-as-policy | An LM writes a program (perception, IK, primitives) that is the policy. |
| Best-of-k control | Restarts at the same total budget, to tell learning apart from resampling. |
