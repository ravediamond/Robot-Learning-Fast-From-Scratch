# L44: Is my latent any good? Probes and baselines

> **Full lesson for this day:** [the lesson](../../../lessons/07-jepa-world-models.md#day-3-probes-and-baselines) (concepts from zero, examples, traps).
> This file is the one-page summary. Order of work: `predict.md` → the lesson → `predict_run.py` → the exercise → the review file → `questions.md`.


A world model's loss going down proves nothing. Three cheap instruments, always together:

1. **Linear probe**: freeze the encoder, fit `y ≈ W z + b` for a known quantity y (position, gripper
   opening) on TRAIN episodes, report R² on HELD-OUT episodes. Closed-form ridge:
   `[W; b] = (Xᵀ X + λI)⁻¹ Xᵀ Y` with X = [Z, 1].
2. **MLP probe**: same with a small MLP. Linear low + MLP high = the information is there but
   entangled (nonlinearly encoded). Both low = it is not there.
3. **Copy-last baseline** for prediction: error of "z_{t+1} = z_t". A predictor that does not beat it
   clearly has learned nothing about dynamics (low error can come from slow scenes for free).

`R² = 1 − Σ (y − ŷ)² / Σ (y − ȳ)²` (sums over samples and dims; ȳ from the evaluated set).

## Today's build (`w7d3_probes.py`)
`ridge_probe`, `apply_probe`, `r2`, `mlp_probe`, `copy_last_error`.
Test data: synthetic latents that encode position nonlinearly: linear R² low, MLP R² high.

Run: `uv run pytest labs/i_world_models_rl/L44_probes_baselines`
