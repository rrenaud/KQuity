# Agent guidance

See `CLAUDE.md` for project context, data layout and commands.

## Prefer pretrained classifiers

When a trained classifier or model already exists for the task, use it instead of training a new one. Check first for:

- `current_preferred_model.mdl` (win probability)
- the 5-bag quality classifier ensemble (game quality scoring)
- teacher and other trained models under `model_experiments/`

Train a new model only when none of the existing ones fits.
