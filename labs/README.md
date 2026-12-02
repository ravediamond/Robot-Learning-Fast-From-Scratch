# Labs L01–L51: the deeper exercises

Every exercise from the old 14-week course that the core bank (E01–E39) does not already cover. Labs whose content
duplicated a core exercise were folded into it (see the table at the bottom), so nothing here repeats a core exercise.

**Core first.** The E exercises are weighted by what interviews ask. Do a lab when (a) a core exercise shows a gap
(PyTorch basics: L01–L05), (b) it matches the role you are about to interview for, or (c) it is marked ★★.
★★ = your application angle (data / evaluation / deployment research engineer): these labs are your edge.

## Inside a lab folder (about 1 hour)

| Step | File | What you do |
|---|---|---|
| 1 | `predict.md` | Write your guesses BEFORE reading anything (wrong guesses help). |
| 2 | `README.md` → the lesson | The one-page summary, then the linked section in `lessons/` if you need it. |
| 3 | `predict_run.py` | `uv run python predict_run.py` from the lab folder; compare with your guesses. |
| 4 | `wXdY_*.py` (the lab) | Fill the `TODO`s. `uv run pytest <lab folder> -k "not review"` until green. AI off. |
| 5 | `review_*.py` | Code that looks right and is wrong: find the one planted bug, fix it, write a one-line `WHY:` at the top. `-k review` turns green. |
| 6 | `questions.md` | Answer out loud like an interviewer is listening; model answers in `answers.md` on the `solutions` branch. |

Some labs include a script for your Mac and your real data (`download_bowls.py`, `inspect_real.py`, `extract_frames.py`,
`train_real.py`, `train_char.py`, `length_null_real.py`): optional, they need internet or your SO-101 dataset.

## The labs

| ID | Lab | Adds beyond the core | Priority |
|---|---|---|---|
| **a. PyTorch basics** ||||
| L01 | Tensors and shapes | shapes, padding + masks, `unfold` for action chunks | do first if E01 feels impossible |
| L02 | Indexing, broadcasting, einsum | `gather`, masked mean, pairwise distances | same |
| L03 | Autograd | grads by hand, finite differences, stop-gradient | same |
| L04 | nn.Module and the training loop | train/eval, overfit one batch | same |
| L05 | Training that does not blow up | step-0 loss checks, first non-finite module (hooks) | ★ |
| **b. Transformers** ||||
| L06 | Block, positions, image patches | sinusoidal positions, ViT patchify | ★ |
| L07 | GPT-2 from scratch | the full 124M model with Hugging Face names | ★ before Mistral |
| L08 | Load OpenAI's GPT-2, generate, train | real weight loading (Conv1D transposes), char model on your book | ★ before Mistral |
| **c. Perception and VLA** ||||
| L09 | CNN encoders for policies | conv via unfold, receptive field, spatial softmax, random shift | ★ |
| L10 | Box IoU and NMS | vectorised IoU, NMS | ★ |
| L11 | CLIP and SigLIP | both contrastive losses, zero-shot accuracy | ★ |
| L12 | VLM plumbing | pixel shuffle, projector, pi0/SmolVLA block masks, prefix assembly | ★ |
| L13 | A mini VLA (capstone) | instruction-following VLA with a flow action expert | ★ before VLA teams |
| **d. Policies** ||||
| L14 | Your real SO-101 data, by hand | LeRobot parquet by hand, gaps, idle starts, action→state lag | ★★ |
| L15 | Pixel + state policy | CNN + state chunk policy, on toy pixels then your data | ★ |
| L16 | Conditional flow + CFG | classifier-free guidance | ★ |
| L17 | Flow vs MSE head, closed loop | bimodal obstacle world, collisions with Wilson CIs | ★ |
| L18 | ACT, the full policy | the CVAE transformer, β and seed sweep | ★ |
| L19 | DAgger | expert relabelling, BC vs DAgger paired | ★ |
| L20 | Reward models | success classifier, precision-first threshold, pairwise progress | ★★ |
| **e. Evaluation** ||||
| L21 | Failure monitors | AUROC with ties + CI, TPR@FPR, conformal threshold | ★★ |
| L22 | Closed-loop evaluator | fixed paired starts; val loss ranks policies wrongly | ★★ |
| L23 | The protocol | counterbalanced blocked schedule, blinding, record validation | ★★ |
| L24 | Comparing several policies | rank probabilities, minimum detectable difference | ★★ |
| L25 | Failure taxonomy | Cohen's κ, per-cause rates, stage funnel | ★★ |
| L26 | Latency on the target | percentiles, deadlines, sync vs async budgets, starvation | ★★ |
| L27 | Reproducibility + report | fingerprints, manifests, diffs, results table, a design | ★★ |
| L28 | Research verdict | paper → pre-registered experiment → pass / fail / not-proven | ★★ |
| **f. Robot data** ||||
| L29 | Dataset QA at scale | frozen cameras, dead joints, robust outliers, quarantine | ★★ |
| L30 | Curation, splits, versioning | near-duplicates, group splits, fingerprint, removal ledger | ★★ |
| L31 | Mixtures, scaling, ablations | temperature sampling, power-law fit, seeded ablations | ★★ |
| L32 | Video and storage at scale | storage and decode budgets, worker sharding, shuffle buffer | ★★ |
| L33 | The data flywheel + design | intervention segments, review queue, collection planning | ★★ |
| **g. Deployment and infra** ||||
| L34 | Export with parity | ONNX export, numerical parity, dynamic batch | ★★ |
| L35 | Quantisation | per-tensor vs per-channel int8, calibration, fake quant + STE | ★★ |
| L36 | Real-time chunking | shift, soft mask, guided flow sampling, seam jumps | ★★ |
| L37 | The safety layer | limits, rate limits, capture-time watchdog, NaN guard, e-stop latch | ★★ |
| L38 | Fleet rollout + design | fingerprint check, shadow mode, canary rate test | ★★ |
| L39 | Checkpoint forensics | load report, key remapping, safe load, fraction changed | ★★ |
| L40 | DDP and exact resume | 2 CPU processes == 1 process; bit-identical resume | ★ |
| **h. Robotics and simulation** ||||
| L41 | 3D kinematics | rotations, transforms, SO-101-like FK, Jacobian, IK | ★ (Wandercraft) |
| L42 | Cameras and calibration | Kabsch, hand-eye fit | ★ |
| L43 | MuJoCo basics | substeps, PD + gravity compensation, IK in sim | ★ |
| **i. World models and RL** ||||
| L44 | Probes and baselines | ridge and MLP probes, R², copy-last | ★ before Uma / AMI |
| L45 | Mini LeWM from pixels (capstone) | encoder + predictor + SIGReg, collapse at λ = 0 | ★ before Uma / AMI |
| L46 | Latent planning and surprise | latent vs probe-decoded cost, surprise AUROC | ★ before Uma / AMI |
| L47 | PPO, the full loop | solves Reach2D | ★ (1X) |
| L48 | SAC | tanh-Gaussian log-prob, twin Q, temperature, replay | ★ (1X) |
| L49 | Offline RL with IQL | expectile value, AWR; beats BC on mixed data | ★ |
| L50 | RECAP-style conditioning | n-step advantages, improvement indicator, conditioned policy | ★ |
| **j. Debug** ||||
| L51 | Fix the script #2 | a BC script with 7 bugs and one hidden test per bug, 45 min | ★★ |

## Folded into core exercises (not repeated here)

Attention and multi-head attention → E01 · DDPM → E32 · flow matching → E21 · action tokenizers → E22 · LoRA → E25 ·
VAE pieces → E20 · success statistics → E23, E24 · VICReg / SIGReg / EMA → E33, E34 · PID and chunk switching → E30, E31 ·
episode windows → E16 · BC on the toy arm → E17, E19 · REINFORCE + GAE → E36 · timed mock rounds → the core tiers ·
the old live drills L01–L08, L10 → tier 1 and E26. The lessons for all of these are still in `lessons/`.
