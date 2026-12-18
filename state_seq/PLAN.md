# Plan: leaf-distilled state-sequence models for win probability

For Claude Code, working in the KQuity repo. Put this file at `state_seq/PLAN.md` on a new branch `state_seq` cut from **main**.

[Goal](#goal) · [Decisions](#decisions) · [Ground rules](#ground-rules) · [Phase 0: data and eval harness](#phase-0-data-and-eval-harness) · [Phase 1: per-state MLPs](#phase-1-per-state-mlps-locate-the-gap) · [Phase 2: recurrent models](#phase-2-recurrent-models-over-the-state-sequence) · [Phase 3: transformer port](#phase-3-conditional-transformer--ssm-port) · [Phase 4: representation payoff](#phase-4-optional-representation-payoff) · [Statistics rules](#statistics-rules) · [Deliverables](#deliverables) · [Stop rules](#stop-rules)

## Goal

The `seq_model` branch (Feb 2026, `sequence_model/PROGRESSION.md`) built transformers on raw event tokens. Even with the 52 LGB features injected and logit distillation, they stalled about 2 pp below LightGBM. This plan tests two hypotheses:

1. **The gap is a per-state tabular gap, not a sequence gap.** Neural nets fit LGB's threshold-heavy function of the 52 features poorly. Richer teacher targets fix this: per-tree contributions or leaf routing (DeepGBM's GBDT2NN idea) instead of one scalar logit.
2. **Game history carries win-probability signal beyond the current state.** This is tested directly by a recurrent model that is residual on the frozen LGB teacher.

**Primary metric:** per-state log loss in milli-nats on the 2026 late-tournament holdout (`tourn2026`, 1,231 games), with `tourn_old` (693 games) as confirmation. Accuracy is secondary. A win counts only if the paired game-bootstrap 95% CI against the teacher excludes 0 on `tourn2026` and has the same sign on `tourn_old`.

## Decisions

**Don't build on the `seq_model` branch.** It is 135 commits behind main. It reads the legacy `.bin` format through its own `read_packed_games` and tokenizes through the slow `preprocess.GameEvent` path. Since then, `current_preferred_model.mdl` and `quality_filtered/` have both been rebuilt (2026-12-09). The tokenizer and vocab are the most expensive parts of that branch, and none of this plan needs them. The models here consume **per-state feature vectors** from main's `event_codec.fast_materialize_from_codec`, so every step lines up exactly with an LGB state.

- Copy only `sequence_model/model.py` pieces (GPT block, `CausalLinearAttention`, Mamba scan), and only in Phase 3.
- Cite `sequence_model/PROGRESSION.md` in the writeup as prior work. Read it with `git show seq_model:sequence_model/PROGRESSION.md`.

**Recurrent first, transformer only if needed.**

- A GRU's running state is a natural fit for the counting that attention struggled with.
- Its input is already a state summary, so it only has to learn the residual value of history.
- It streams causally for live prediction.
- Its hidden state is the compact, contextual per-state representation that the leaf-SVD work (`leaf_game_rep/`) was reaching for.
- Phase 3 of `seq_model` compared Mamba and linear attention on raw tokens only, never on state vectors, so this is untested.

## Ground rules

- **Data access:** only through `packed_games.py` / `event_codec.py`, never by parsing `.kqg` directly. Build `kq-rs` first (`cd kq-rs && cargo build --release --workspace`) so loading takes the fast path.
- **LightGBM threads:** always pass `num_threads=16` (or set `OMP_NUM_THREADS=16`). It deadlocks on the 256-CPU machine with default threads.
- **Holdouts:** exclude every holdout game ID from training and validation. That means the IDs in `late_tournament_games/` and in `KQ_hivemind_data/late_tournament_games_2026/wide_gt7teams_last10_game_ids.txt`. Assert this in code.
- **Teacher:** `current_preferred_model.mdl` (100 trees × 100 leaves, 52 features). Assert `booster.num_feature() == 52` and `num_trees() == 100`.
- **Symmetry:** use `symmetry.py` for team swaps. Recompute teacher outputs on swapped features rather than negating them, since the teacher is only approximately antisymmetric (deviation about 0.013).
- **Seeds:** at least 3 per arm, paired (same seeds and data order across arms).
- **Hardware:** RTX 4090. Every phase-1 run should take minutes; flag any run expected to take over 2 hours before starting it.
- **Writeups:** follow repo conventions (TOC with `·` separators, `fill_between` for variance bands).

## Phase 0: data and eval harness

No models yet. Files: `state_seq/build_data.py`, `state_seq/teacher.py`, `state_seq/evaluate.py`, `state_seq/test_state_seq.py`.

1. **Splits.**
   - Train: the top 200K games of `quality_filtered/encoded/all_games.kqg` (sorted by quality score, matching the preferred recipe's size), symmetry-augmented to 400K.
   - Val: the next 10K games, not augmented.
   - Eval: `tourn_old` from `late_tournament_games/encoded/all_games.kqg`; `tourn2026` from `leaf_game_rep/cache/fresh/tourn2026.csv.gz` (rebuild with `leaf_game_rep/build_fresh_tournament.py` if missing) via `fast_materialize`.
   - Use `drop_state_probability=0`: sequence models need every state. Write a `--max-games` flag so everything runs end to end on 5K games first.
2. **Per-state arrays** (memmapped `.npy` per split, plus a CSR `game_offsets` array):
   - `features` (n, 52) float32; `labels` int8; `game_ids` int64; `timestamps` float32.
   - `teacher_logit` (n,) from `predict(raw_score=True)`.
   - `leaves` (n, 100) uint8 from `predict(pred_leaf=True)`.
   - `contrib` (n, 100) float16: each tree's leaf value, looked up from `booster.dump_model()['tree_info'][t]` leaf values by leaf index.
3. **Teacher sanity test:** `contrib.sum(1) + init_score` equals `teacher_logit` within 1e-3 on 10K random states.
4. **Cross-fitted teacher (optional arm, about 6 minutes of CPU).** Train 5 LGB models on game-level folds of the train set using `train_model.py`'s preferred recipe, and store out-of-fold `teacher_logit_oof` and `contrib_oof`. Training states are ones the teacher has already fit; out-of-fold targets avoid distilling that overfit.
5. **`evaluate.py`:** given per-state predicted logits for an eval set, report:
   - log loss in milli-nats, accuracy, ECE;
   - log loss by game-time bucket (0–30 s, 30–90 s, 90 s+);
   - deltas against the teacher (and any other arm) with a paired game bootstrap (2,000 resamples over games of seed-averaged per-game mean loss, as in `leaf_game_rep/downstream.py`).
   - Write `results_<tag>.json` and `.txt`.
6. **Acceptance:** the teacher's `tourn2026` log loss is in the same range as `leaf_game_rep/results_downstream*.txt` (about 561 milli-nats; the eval protocol may differ slightly, so note any gap). Record the number of states per game, the p99 game length in states, and the dataset sizes in the README.

## Phase 1: per-state MLPs (locate the gap)

No history. File: `state_seq/train_mlp.py`.

- **Model:** MLP 52 → 3×256 (SiLU, dropout 0.1) → heads.
- **Training:** AdamW (lr 1e-3, wd 1e-4, cosine), batch 8,192 states, early stopping on val log loss.
- **Input arms:** standardized features vs piecewise-linear encoding (PLE) of each feature, with bins at quantiles or at the teacher's split thresholds taken from `dump_model()` (Gorishniy et al. 2022). PLE built from the teacher's thresholds is itself a form of tree distillation, and cheap.

| arm | auxiliary target (always plus BCE on the true label) |
|---|---|
| 1a | none |
| 1b | MSE on `teacher_logit` (what `seq_model` did) |
| 1c | MSE on `contrib` (100-d, per-tree contributions) |
| 1d | 100 heads × 100-way cross-entropy on `leaves` (one Linear 256 → 10,000, reshaped) |
| 1e | MSE on SVD-32 of the leaf one-hot (TruncatedSVD fit on train states only) |
| 1f | MSE on a DeepGBM-style 32-d leaf embedding (below) |
| 1g | best of 1b–1f with out-of-fold teacher targets |

**1f embedding:** pretrain `EmbeddingBag(10_000, 32, mode='sum')` → `Linear(32, 100)` to reconstruct `contrib` from the leaf indices (offset each tree's leaf index by `100 * t`). Freeze it, and use each state's 32-d embedding as the target. Because it must reconstruct 100 per-tree outputs, it can't collapse to one dimension.

- Sweep the auxiliary loss weight λ ∈ {0.1, 0.3, 1.0} on val only, then fix it per arm.
- **Report** each arm's gap to the teacher on `tourn2026` and `tourn_old`.
- **Interpretation:**
  - If 1a is near the teacher, the tabular gap is small and the `seq_model` deficit was sequence-side.
  - If 1a trails and 1c–1f close most of the gap, hypothesis 1 holds, and the best target carries into Phase 2.
  - If nothing closes the gap, say so plainly and still run Phase 2b.

## Phase 2: recurrent models over the state sequence

File: `state_seq/train_rnn.py`.

- **Step input:** the phase-1 input encoding, plus log(Δt since previous state + 0.01) and time since game start.
- **Batching:** batches of whole games with `pack_padded_sequence` (cuDNN GRU), 256 games per batch. Check that the p99 length fits; truncate only if needed, and log how often.
- **Loss** at every state, matching the per-state eval.

| arm | model |
|---|---|
| 2a | GRU (2 layers, hidden 256) with a linear head; BCE plus the best phase-1 auxiliary target |
| 2b | **Residual on the teacher:** logit = `teacher_logit` + g(h_t), with g's last layer zero-initialized, trained on BCE only. Same GRU. |
| 2c | The best phase-1 MLP trunk as a per-step encoder (fine-tuned) feeding the GRU, with the phase-1 auxiliary loss kept |
| 2d | 2b with the out-of-fold teacher logit as the base |

- **2b is the key test.** It can match the teacher by learning g ≈ 0, so any reliable improvement is signal from history that the state features lack.
- **Report** by game-time bucket: history should matter more mid and late game.
- **Gate:** if no arm's `tourn2026` CI excludes 0 in the favorable direction, history adds nothing measurable at this data size. Write that up and stop before Phase 3.

## Phase 3 (conditional): transformer / SSM port

Run this only if Phase 2 shows history helps but the GRU looks capacity-limited (for example, 2b gains grow with hidden size).

- Copy the GPT block, `CausalLinearAttention` and the Mamba classes from `git show seq_model:sequence_model/model.py` into `state_seq/seq_models.py`.
- Feed them per-state vectors projected to `n_embd`, not tokens. Block size is the p99 game length in states.
- Use the same heads, losses and arms as 2a/2b.
- Do not port `tokenize_games.py`, `vocab.py` or `context_lookup.py`.

## Phase 4 (optional): representation payoff

Use the best Phase-2 GRU's hidden states as a game representation for the quality classifier.

- Pool hidden states with `lin` weighting (time × (1 − t/duration)), the best weighting in `leaf_game_rep`, then reduce to 32-d (via SVD or the hidden size directly).
- Reuse `leaf_game_rep/fresh_check.py` and `leaf_game_rep/downstream.py` with a new feature cache.
- **Judge by downstream win-prob log loss only**, not by pass rate. That is the main lesson of `leaf_game_rep/writeup.md`.

## Statistics rules

- **Noise floor:** seed SD for LGB on `tourn2026` is about 0.25 milli-nats, and the game-bootstrap 95% half-width is about ±0.5 milli-nats (from `leaf_game_rep`). Treat any difference under about 1 milli-nat as noise without a paired CI.
- **Accuracy:** with about one effective sample per game, the SE is roughly √(0.69 · 0.31 / 1231) ≈ 1.3 pp. Never compare arms on accuracy measured on different eval sets. The old PROGRESSION table compared transformer val accuracy against LGB tournament accuracy.
- **Multiple arms:** with about 15 arms, one 2-SE result is expected by chance. Confirm any phase-1 winner on `tourn_old` and with 2 extra seeds before carrying it forward.

## Deliverables

- Code: `state_seq/{build_data,teacher,evaluate,train_mlp,train_rnn}.py` and `test_state_seq.py` (teacher sum identity, holdout exclusion, symmetry round-trip, packing/unpacking a batch of games).
- Results: `results_*.json` and `.txt` per phase, in the `leaf_game_rep` style.
- `state_seq/writeup.md`: verdict first, a summary table, one section per phase, why it worked or failed, lessons, and reproduction commands. Link it from the README and `mkdocs.yml` (under failed experiments if it fails).
- Commit after each phase with results. Don't push without asking.

## Stop rules

- If Phase 0's teacher numbers don't match the expected range, stop and report before training anything.
- After Phase 1, stop and post the results table for review before starting Phase 2.
- Skip Phase 3 unless the Phase 2 gate passes.
- Don't change `current_preferred_model.mdl`, the quality classifier, or shared modules. New code lives in `state_seq/` only.
