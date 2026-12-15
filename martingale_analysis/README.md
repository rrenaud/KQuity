# Is KQ win probability a martingale?

[What it tests](#what-it-tests) · [Results](#results) · [Running it](#running-it) · [Files](#files)

## What it tests

A calibrated win probability pₜ is a martingale: E[pₜ₊₁ | pₜ] = pₜ. Two cheap checks follow from that:

- **Quadratic variation ratio** R = Σ_games Σ(Δp)² / Σ_games p₀(1 − p₀), with the last step going to the outcome (0 or 1). A martingale gives R ≈ 1; R > 1 means the model jitters too much, R < 1 that it reacts too slowly.
- **Drift**: E[Δp | p] should be zero in every bin of p, and successive moves should be uncorrelated.

The notebook also shows where in the game p moves, how jump-heavy the steps are, and why R alone can be gamed by smoothing (read it next to log loss).

## Results

On the same 2,354 held-out stream games (95% game-level bootstrap CIs):

| model | R |
|---|---|
| KQuity (stand-in, see below) | 1.06 (1.02–1.09) |
| HiveMind's built-in `win_probability` | 1.47 (1.44–1.51) |

KQuity's binned drift stays within about ±0.001 of zero. HiveMind's drifts back toward 50% from both sides, so it overreacts and then partly reverts. The tournament holdouts give KQuity R ≈ 1.06–1.08, and the low-quality tail of the filtered pool ≈ 1.02.

The KQuity numbers come from a stand-in retrained with the repo's recipe (100 leaves × 100 trees, symmetry augmentation, top 60k quality-filtered games, 50% state drop), because `current_preferred_model.mdl` is not in git. Pass `--model current_preferred_model.mdl` to `prepare_inputs.py` to score the real one; only the tournament holdouts are then guaranteed unseen.

No per-player data is used or shown.

## Running it

Needs sibling checkouts of [KQ_hivemind_data](https://github.com/rrenaud/KQ_hivemind_data) (the three `.kqg` files listed in `prepare_inputs.py --help`) and [kq_stream_highlights](https://github.com/rrenaud/kq_stream_highlights) (`cache/game_events`, and `public/chapters` for the small preferred-model comparison).

```
(cd kq-rs && cargo build --release --workspace)
python martingale_analysis/prepare_inputs.py      # ~2 min, writes martingale_analysis/work/
marimo edit martingale_analysis/martingale_calibration.py
```

`--hivemind-data` and `--highlights` point the prep script elsewhere; the notebook reads `KQ_MARTINGALE_WORK` and `KQ_STREAM_HIGHLIGHTS` for the same paths. Training 60k games with `--drop 0.5` fits in 15 GB of RAM.

## Files

- `martingale_calibration.py`: the marimo notebook.
- `prepare_inputs.py`: trains the stand-in with `kq train`, builds the evaluation sets, and writes `kq predict` output to `work/`.
