# Failed experiment: modelling how queens change over their careers

[Summary](#summary) · [Question](#question) · [Setup](#setup) · [Variants](#variants) · [Results](#results) · [Why the per-queen drift failed](#why-the-per-queen-drift-failed) · [What the shared vectors learned](#what-the-shared-vectors-learned) · [Caveats](#caveats) · [Conclusion](#conclusion) · [Files and reproduction](#files-and-reproduction)

Runs on 2026-12-26 (Pacific), fold 0, branch `queen-intent`. Code: `queen_style.py` (`+career`, `+stage`, `+exp`), `queen_career.py`.

## Summary

Three ways of letting a queen's style change over time were tried. **None improves held-out prediction of queen next actions enough to keep.**

| Model | Held-out NCE | vs baseline (NCE points) | 95% interval | Verdict |
|---|---|---|---|---|
| `ids+ctx+time` (baseline) | 0.7795 | — | — | keep |
| `+career`: per-queen early/late vectors | 0.7795 | −0.001 | [−0.011, +0.010] | no effect |
| `+stage`: one early/late drift shared by all queens | 0.7791 | −0.038 | [−0.045, −0.032] | tiny, not worth it |
| `+exp`: shared vector per experience bin | 0.7802 | +0.072 | [+0.061, +0.084] | worse |
| `anon+ctx+time` (no queen identity) | 0.7819 | +0.245 | [+0.229, +0.261] | reference |
| `anon+ctx+time+exp`: experience, no identity | 0.7827 | +0.078 vs `anon+ctx+time` | [+0.065, +0.090] | worse |

NCE is the normalized cross-entropy: CE / entropy of the base-rate queen action mix, so 1 means no better than the base rate. Lower is better. The baseline's base-rate entropy is 2.3442 nats, scored on 6,039,432 held-out states of queens with an embedding. One NCE point is 0.01 NCE (≈ 23 milli-nats). The intervals are a paired bootstrap over held-out games for one training run each, so they leave out seed-to-seed variation.

## Question

The queen-style model gives each queen one 16-number embedding fitted on all her games from 2022–2026. Players change: newcomers learn and veterans adopt new metas. The question was whether a crude temporal element, interpolating between an early-career and a late-career vector, predicts a queen's play better and shows how queens change.

## Setup

- **Data:** cache `cache_scale/queens/all`, 154,058 games, the `context_t3` skill/scene context and the `intents_skdbg` action set (29 queen next actions).
- **Base model:** the queen-style GRU, `ids+ctx+time`: the pretrained state-sequence GRU plus a queen embedding, skill-tier and scene context, an era trend and a game-version-group vector. Same hyperparameters as `queens_v7_skdbg`: `--hp-from runs/queens_search_ctx/search.json`, 2 epochs.
- **Evaluation:** fold 0 (`game_id % 5 == 0`) held out. NCE on states of queens with an embedding. Each variant is paired against the same config without it (`report()` in `queen_style.py`).

## Variants

- **`+career` (per queen).** The vector is emb + (α − ½)·emb_d, with emb_d one extra 16-number drift per queen, initialised at zero. α is the queen's position in her career: the rank of this game among all her queen games in the cache, ordered by era and then game id, scaled to 0 (first) … 1 (last). α is 0.5 for a single game. α uses the total length of her career in the data, so it looks ahead in time.
- **`+stage` (shared).** The same, but with one drift vector shared by every known queen: emb + (α − ½)·s. This asks how the average queen changes from early to late career.
- **`+exp` (shared, past only).** A vector per experience bin is added to the queen's vector. The bin counts her queen games in the cache before this game: 0–9, 10–29, 30–99, 100–299, 300–999 or 1000+, plus one bin for anonymous queens. It uses no future games. It also reaches logged-in queens who are below the embedding cut-off.
- **`anon+ctx+time+exp`.** Experience with no identity: does knowing only how experienced the queen is help when the model doesn't know who she is?

## Results

**Prediction.** See the [summary table](#summary). The `+stage` gain is 0.038 NCE points, about 0.05% of the loss, and is probably within seed noise. `+exp` is reliably slightly worse, so experience adds nothing once the model knows the queen and the date.

**The per-queen drift is not just noise in direction.** On held-out states the early and late vectors differ. The model is run on each state three times: with the actual α, at α = 0 and at α = 1.

| Career stage (actual α) | States | NCE points, actual − early | NCE points, actual − late |
|---|---|---|---|
| 0.00–0.25 | 1,408,314 | −0.020 | −0.266 |
| 0.25–0.50 | 1,480,925 | −0.068 | −0.175 |
| 0.50–0.75 | 1,572,821 | −0.183 | −0.063 |
| 0.75–1.00 | 1,577,372 | −0.228 | −0.023 |

Early states are predicted better by the early vector and late states by the late one. But the static vector already sits at the average and does just as well overall. By career stage, career minus static is −0.020, −0.006, +0.004 and +0.017 NCE points, all within ±0.02.

## Why the per-queen drift failed

- **The drift is larger than the identity.** Median |late − early| is 1.18, against a median queen-vector length of 0.74.
- **It is largest where data is thinnest.** Spearman of drift size with career games is −0.59, with career years −0.44 and with training games −0.60. Real change should grow with time; noise shrinks with data. This looks like noise.
- **It overshoots.** For 181 queens with ≥ 2000 held-out states both before and after mid-career:
  - The observed change in action mix lines up with the predicted change (median per-queen correlation +0.47).
  - But what the model still misses runs against the drift (median correlation −0.12), so the predicted change is too big.
- **The largest drifts are mostly queens with 130–300 games**, such as The Applebees apple (175 games, KL 60 milli-nats), Ryan Vile (194) and Precious (173). Long careers like maddawg (550 games over 4.1 years) drift less.
- **Average change, late vs early** (log ratio of action shares, 197 queens with ≥ 4000 test states): more speed-gate tags (opponent's +0.050, own +0.039), fewer queen kills (−0.037), fewer bump assists (−0.030) and fewer deaths to speed warriors (−0.022). These are small. The per-queen drift found no stable, repeatable change.

## What the shared vectors learned

- **`+stage`:** the shared drift has length 0.21, against a median queen vector of 0.80, so it is small. Its effect on the queen's action prior is saved in `shared_ids_ctx_time_stage_f0.npz` (`stage_prior`).
- **`+exp`:** vector lengths by bin (anonymous, 0–9, 10–29, 30–99, 100–299, 300–999, 1000+) are 0.10, 0.46, 0.31, 0.25, 0.16, 0.09 and 0.10. So it mostly marks newcomers (0–9 games), whose play differs most. Those states mostly belong to queens without an embedding, and NCE here is scored only on queens with an embedding, so this effect can't show in the `ids` rows. The `anon` pair tests it directly: with no queen identity, adding experience still makes held-out NCE slightly worse (+0.078 points). So experience bins don't help even where the model has nothing else to go on. They don't stand in for identity either: knowing the queen is worth 0.245 points.

Queen side-games by bin: anonymous 109,909; 0–9: 5,526; 10–29: 8,186; 30–99: 19,285; 100–299: 32,979; 300–999: 52,091; 1000+: 80,140.

## Caveats

- **One fold and one seed per model.** The bootstrap covers game sampling, not training randomness. Seed-to-seed variation hasn't been measured for this model, so the `+stage` gain should not be treated as real without more seeds or folds.
- **Career position and experience go up with calendar time.** The model already gets the era trend and the game-version group. So these variants are credited only for change beyond what the date explains, which is the intended question.
- **`+career`'s α looks ahead.** It depends on how many games the queen plays later. That's fine for describing style but unusable for prediction in real time. `+exp` doesn't have this problem.
- **The data starts in 2022.** Careers that started before then show up as "early" here.
- **Untried fixes.** These might rescue a per-queen drift but weren't run:
  - shrinking the drift (a penalty on its size or a lower learning rate) so that only well-observed queens move;
  - using calendar date instead of game rank;
  - giving drift only to queens with 300+ games.

  Given the size of `+stage` (the best a shared trend can do), any gain from these would most likely be under 0.1 NCE points.

## Conclusion

At this model's resolution, queen style is stable across careers. A single vector per queen, with the date handled by the era and version inputs, captures what the data supports. Keep `ids+ctx+time` as the main queen model. Treat per-queen early/late differences (`emb_early`, `emb_late` in `emb_ids_ctx_time_career_f0.npz`) as noisy and don't present them as how a player changed.

## Files and reproduction

- Code: `queen_style.py` (`+career`, `+stage`, `+exp`; `Pool.career_alpha`, `Pool.career_exp`) and `queen_career.py` (early/late replay and its report).
- Jobs (gpuq, experiment `state-seq-queens`):
  - `scripts/queens_career.sh`: `run-20261226T082946Z-8e85ed5f0f`, 12:31–12:53 AM PST.
  - `scripts/queen_career_replay.sh`: `run-20261226T085408Z-27b56fea9b`, ended 12:55 AM PST.
  - `scripts/queens_stage.sh`: `run-20261226T093847Z-a7b818ab54`, 1:40–3:00 AM PST.
  - Base commit `889bd99` plus uncommitted `queen_style.py`. Copies of the source used are in `runs/queens_v7_skdbg/career_src/` and `stage_src/`.
- Outputs in `runs/queens_v7_skdbg/`:
  - per-state held-out predictions: `<cfg>_f0.npz` and `.json` (with training curves);
  - embeddings: `emb_*_f0.npz` (for `+career`: `emb_delta`, `emb_early`, `emb_late`, `career_era`, `career_games`);
  - shared vectors: `shared_*_f0.npz`;
  - career replay sums per queen, α bin and map: `career_ids_ctx_time_career_f0.npz`.
- Reports: `results_queens_v7_skdbg.{txt,json}` (gains with intervals) and `results_queen_career.{txt,json}` (drift analysis).
