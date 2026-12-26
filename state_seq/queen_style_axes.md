# Which directions of the queen embedding change predicted play?

[Answers](#answers) · [Setup](#setup) · [Phase 1: the swap matrix](#phase-1-the-swap-matrix) · [Phase 2: the Fisher metric](#phase-2-the-fisher-metric) · [Behavioral axes vs PCA](#behavioral-axes-vs-pca) · [What the axes do](#what-the-axes-do) · [Neighbours](#neighbours) · [Uncertainty and caveats](#uncertainty-and-caveats) · [Files](#files)

Model: `runs/queens_all_skd/ids+ctx+time_f-1.pt`, the all-games queen-style GRU (16-number queen embedding, plus skill-tier, scene, era and game-version inputs). Run on 2026-12-24 (Pacific). Script: `queen_style_axes.py`.

## Answers

1. **How many dimensions does behavioral style have? About five.** The Fisher-metric spectrum over the 150 mapped queens has participation ratio 5.1 (queen bootstrap 4.5–5.3). Five axes carry 80% of the behavioral effect and seven carry 90%. Two axes dominate, with 31% and 27%. The embedding itself is spread over about twice as many directions: PCA participation ratio 10.0. The swap-KL matrix of the top 30 queens alone (Phase 1) gives the same picture: participation 4.8, and 33%, 27%, 10%, 9% for the top four axes.
2. **Is the top behavioral axis still skill? Mostly not.**
   - The top axis is **fighting vs gate-tagging**. Per +1 SD: soldier kills −0.7 pp (base 4.8%), worker kills −0.7 pp (base 9.2%), and every kind of gate tag +0.5 to +0.6 pp.
   - It correlates with rating at ρ −0.36 (FWER 0.001), against −0.75 for embedding PC1.
   - The skill-like behavioral direction is axis 3, which is mostly **dying more** (ρ with rating −0.53).
   - Axes 1 and 2 have overlapping eigenvalue intervals, so the split between them is not identified. Only the plane they span is stable. Axis 2 in that plane is **middle warrior-gate tags vs speed-gate tags**.
3. **Which PCs are inert, and which low-variance directions matter?**
   - **PC1 is the skill axis** (ρ −0.75 with rating). It holds 20.7% of the variance but only 17% of the effect.
   - **PC4 is the clearest under-weighted direction.** It has 9.2% of the variance but 21.3% of the effect (middle warrior-gate tags vs speed-gate tags). PC2 also punches above its variance: 12.9% of variance, 22.8% of effect.
   - **PC8 and PC12–16 are close to inert.** PC8 has 5.1% of variance and 2.0% of effect. PC12–16 together have 12.2% of variance and 4.7% of effect.
   - **There is no hidden high-effect direction with very low variance.** That's a null result. PC9–16 hold 23% of the variance and 12% of the effect. The raw Fisher metric's top four eigenvectors lie along directions holding 5.6–12.4% of the variance each, close to the 6.25% average per dimension.
4. **Whose nearest neighbours change most between embedding cosine and the G metric?**
   - Across all 150 queens, the two distances agree only moderately: Spearman 0.51 over all pairs, and a mean Jaccard of 0.25 between the top-5 neighbour sets.
   - Among queens with 300+ games, these have no top-5 neighbour in common between the two distances:
     - DRay, Sloppy Joe, Jason G, Howl, Harambearto, Guido, ✨Alacrity 🎀 ✨, Endork, BonusBossBrian, Uwuuuilovekittiesss, Rennbuck (11 queens). ✨Abby 🦋 keeps one of five.
     - Example: Harambearto's cosine neighbours are Charlie, Asher and Eduardo; the G neighbours are Richard S, ✨Alacrity 🎀 ✨ and Wilkshake. See [Neighbours](#neighbours).

**The second-order picture is accurate here.** ½ dᵀGd reproduces the measured swap symKL of all 435 top-30 pairs:
- Spearman 0.997, slope 0.99, measured/predicted 0.94–1.06 (5–95%) with G at each state's own queen.
- Spearman 1.000, ratio 0.99–1.01 with G averaged over each pair's two queens.

G changes by a median 7% (at most 14%) between queens' embeddings. So for these queens, the embedding space with metric G is, to within a few percent, a faithful map of how differently the model predicts them.

## Setup

- **The queen-swap measurement** (`queen_swap.py`, `swap_top30_t2.npz`):
  - Covers the top 30 KQTrueSkill queens with ≥200 side-games and queen in ≥2 tournaments: 40,671 games and 8.45M queen states.
  - Every state of each of their games is replayed once per queen, with only the swapped side's queen embedding changed. The other queen, the game states, and the skill, scene and time inputs stay as they were.
- **symKL is the mean of the two directions,** (KL(j‖k) + KL(k‖j)) / 2, in nats per state; plots show milli-nats. It's computed over **the queen's own next action only** (a 26-way head), not the other nine players.
- **The embedding enters twice:** as an input to the GRU at every step, and as a direct per-queen bias on the queen's action logits.
  - The Jacobian below goes through both, with nothing detached.
  - If J were the direct bias alone, G's trace would be 75% of the full value (measured on 10k states). So most of the identity effect is a per-queen action prior, and the rest is mediated by the GRU state.

## Phase 1: the swap matrix

Classical MDS of D = symKL (in nats) taken as squared distances: B = −½ H D H.

![Phase 1 spectrum](plots/queen_style_axes/phase1_spectrum.png)

- **Eigenvalues (milli-nats):** 56.0, 45.2, 17.2, 15.3, 11.1, 7.4, 5.2, 4.5, 2.0, then under 1.7.
- **Negative mass: 0.0%.** D behaves as squared Euclidean distances, which is what a locally constant Fisher metric predicts, and Phase 2 confirms it.
- **Effective rank:** participation 4.8, entropy 6.6. Five axes for 80% of the mass, six for 90%.

Spearman correlations of the top 4 axes with rating, log(games) and the 14 actions whose actual share is at least 0.5%: 64 tests with 10,000 permutations, FWER by Westfall–Young maxT.

![Phase 1 correlations](plots/queen_style_axes/phase1_corr.png)

- **Axis 1** contrasts own warrior-gate tags (ρ −0.72) with kills of speed soldiers (+0.69), speed workers (+0.64) and soldiers (+0.61).
- **Axis 2** tracks speed-gate tags (+0.68 opponent's side, +0.62 own side).
- **Axis 3** tracks deaths to soldiers (+0.61).
- **Axis 4** has no correlation that survives correction.
- **Rating is not significant on any axis after correction:** raw p 0.01 on axes 3 and 4, FWER ≥ 0.36. But these 30 queens span only ratings 0.39–1.52.
- **log(games) is null on all axes** (|ρ| ≤ 0.16).

![Phase 1 axes 1-2](plots/queen_style_axes/phase1_axes12.png)

## Phase 2: the Fisher metric

G = E[Jᵀ (diag p − p pᵀ) J], where J is the 26 × 16 Jacobian of the swapped queen's next-action logits with respect to the queen embedding. It's averaged over 612,884 states from 3,000 randomly sampled games of the swap items.

- **How J was computed:**
  - Forward-mode AD isn't available for this model on the GPU. PyTorch has no forward derivative for `pack_padded_sequence`, or for the GPU's fused GRU cell.
  - So the GPU run used central finite differences along the 16 coordinate directions, step 10⁻³. Halving the step twice (to h/4) changes G by 0.07%.
  - On CPU, forward-mode AD through an unpacked copy of the forward pass matches finite differences to within 0.36% on J and 0.03% on G. That copy's logits match the packed model to 1×10⁻⁵.
- **Base points:** G was computed with each state's real queen embedding (G_own), at the mean embedding of the 150 mapped queens, and at each of the 30 swapped queens' embeddings.
- **Validation against the 435 measured pairs,** symKL ≈ ½ dᵀGd with d = e_i − e_j:

| Metric | Spearman | Slope through origin | Measured / predicted, median (5–95%) |
|---|---|---|---|
| G_own | 0.997 | 0.99 | 0.99 (0.94–1.06) |
| G at the mean embedding | 0.997 | 1.01 | 1.00 (0.95–1.09) |
| (G_i + G_j) / 2 per pair | 1.000 | 0.99 | 1.00 (0.99–1.01) |

- **Worst pairs (G_own), measured vs predicted:**
  - ShipWash / MasterJoe: 3.7 vs 3.2 milli-nats
  - Marsh / Huge Beenis: 11.4 vs 12.4
  - woodie / Arde: 14.3 vs 15.6
  
  Using the pair's own two G's removes even these.
- **How much G varies:** across the 30 queens' embeddings, ‖G_q − G_mean‖ / ‖G_mean‖ has median 0.07 and maximum 0.14, and trace ratios range 0.96–1.05. This is why the fit is so good: the metric is nearly constant over the region the top queens occupy.

![Validation](plots/queen_style_axes/phase2_validation.png)

## Behavioral axes vs PCA

Behavioral axes are the eigenvectors of Σ^½ G Σ^½, with G = G_own and Σ the embedding covariance of the 150 queens with ≥200 side-games. Eigenvalue λ means a 1-SD move along that axis changes predicted play by symKL ≈ λ/2.

![Behavioral spectrum](plots/queen_style_axes/phase2_spectrum.png)

| Axis | λ (milli-nats) | 5–95% queen bootstrap | Share of effect | Embedding-variance share of its direction |
|---|---|---|---|---|
| 1 | 5.28 | 4.71–6.44 | 31.2% | 15.7% |
| 2 | 4.50 | 3.39–5.18 | 26.6% | 11.2% |
| 3 | 1.92 | 1.67–2.30 | 11.4% | 17.6% |
| 4 | 1.56 | 1.18–1.83 | 9.2% | 9.2% |
| 5 | 1.00 | 0.83–1.15 | 5.9% | 8.3% |
| 6 | 0.81 | 0.63–0.90 | 4.8% | 7.2% |

**Behavioral effect of each PC** (vᵀGv × its variance):

![PCs](plots/queen_style_axes/phase2_pcs.png)

**Principal angles between the PCA top-k and behavioral top-k subspaces** (largest angle):

| k | Largest angle | All angles | 5–95% queen bootstrap |
|---|---|---|---|
| 1 | 51° | 51° | 29–82° |
| 2 | 61° | 61, 16 | 34–87° |
| 3 | 90° | 90, 13, 9 | 21–87° |
| 4 | 33° | 33, 20, 7, 4 | 23–85° |
| 6 | 84° | 84, 15, 13, 6, 4, 2 | 54–89° |

- **The top-4 subspaces nearly coincide** (angles 33, 20, 7 and 4°), but the ordering inside them differs. PCA ranks PC1 (skill) first, while the behavioral ranking promotes PC4.
- **PC3 and PC4 have almost equal variance** (9.6% vs 9.2%), so which one PCA calls "PC3" is arbitrary. That's why the k = 3 angle is 90° and falls outside its own bootstrap interval.
- **The bootstrap intervals are wide.** With 150 queens and 16 dimensions, only the top-2 behavioral plane (95% within 31°) and the top-4 behavioral subspace are firm. Individual axes 1 and 2 are not.

## What the axes do

Mean predicted next-action share over the sampled states, with each state's real embedding moved ±1 SD along the axis. The table gives +1 SD minus −1 SD, in percentage points, alongside the base shares: middle warrior-gate tags 19.1%, warrior tags on the opponent's gate 16.8% and on their own gate 16.7%, worker kills 9.2%, speed-gate tags 9.0% on the opponent's side and 8.4% on their own, soldier kills 4.8%.

![Moves](plots/queen_style_axes/phase2_moves.png)

| Axis | symKL(+1 SD, −1 SD) | Biggest changes, +1 SD vs −1 SD | ρ with rating (FWER) | Strongest action-share correlations (150 queens) |
|---|---|---|---|---|
| Behavioral 1 | 8.0 mn | more gate tags of every kind; fewer soldier and worker kills | −0.36 (0.001) | soldier kills −0.63, speed-soldier kills −0.51 |
| Behavioral 2 | 6.7 mn | more middle warrior-gate tags (+2.0); fewer speed-gate tags (−1.8 opponent's, −1.6 own) | −0.22 (0.46) | middle warrior-gate tags +0.49, speed-gate tags on the opponent's side −0.49 |
| Behavioral 3 | 2.3 mn | more deaths (to queens, to speed soldiers); fewer middle and opponent's warrior-gate tags | −0.53 (<0.001) | deaths to queens +0.68, to soldiers +0.68 |
| Behavioral 4 | 1.9 mn | fewer worker kills (−1.2) and middle warrior-gate tags (−1.1); more own warrior-gate tags | +0.06 (1.0) | own warrior-gate tags +0.35, speed-worker kills −0.33 |
| PC 1 | 3.7 mn | worker and soldier kills vs own warrior-gate tags | −0.75 (<0.001) | deaths to speed soldiers +0.69 |
| PC 4 | 5.1 mn | more middle warrior-gate tags, fewer speed-gate tags | −0.06 (1.0) | middle warrior-gate tags +0.54 |

Notes on the table:
- **Correlations** are Spearman over the 150 mapped queens. They use 128 tests (8 axes × 16 variables) with 10,000 permutations, and maxT FWER. Action shares are each queen's actual next-action shares over all of that queen's games (in-sample).
- **Signs** of axes and PCs are arbitrary.

## Neighbours

Each queen's 5 nearest queens, by centred cosine of the embeddings (as on the map page) and by the G distance ½ (e_i − e_j)ᵀ G (e_i − e_j), which is the predicted symKL.

- **Overall agreement:** mean Jaccard 0.25 (0.28 for queens under 300 games, 0.24 for 300+). Spearman of the two distances over all 11,175 pairs is 0.51.
- **Why they differ:** cosine ignores the embedding's length and weights inert directions the same as active ones.

Queens with 300+ games whose neighbours change most (no overlap in the top 5, except ✨Abby 🦋, which keeps one):

| Queen (games) | Cosine neighbours | G-metric neighbours |
|---|---|---|
| DRay (337) | ShipWash, Guido, JohnnyKooch | Jess, Keith, ✨Alacrity 🎀 ✨ |
| Sloppy Joe (343) | Gino, Bueno, Amanda Lee | NoBubblegum, HS Bryan, Javan |
| Jason G (477) | CaptTightpants, Tressa, Spoom | Jose Velasco, Rennbuck, Dark Sky |
| Howl (776) | Tressa, Spoom, Callon Henick | QP Mini-Boss James, Jason G, Rennbuck |
| Harambearto (819) | Charlie, Asher, Eduardo | Richard S, ✨Alacrity 🎀 ✨, Wilkshake |
| Guido (404) | ShipWash, DeGlom Spplomberbat, &i | Keith, Bearon Von Buzzhousen, ✨Alacrity 🎀 ✨ |
| ✨Alacrity 🎀 ✨ (1398) | JohnnyKooch, Jess, MasterJoe | Von Ghoul, Bearon Von Buzzhousen, Billy |
| ✨Abby 🦋 (3471) | nickyD, Charlie, Lev | HS Bryan, Bearon Von Buzzhousen, Chacko |

The full list is in `results_queens_all_skd_style_axes_phase2.json` (`neighbours`).

## Uncertainty and caveats

- **Game and state sampling is negligible.** Recomputing G on two halves of the sampled games gives eigenvalues within 1–4% of each other, and top-k angles under 3.5°. In Phase 1, D from random game halves gave top-4 angles under 2.2°.
- **The set of queens is the main uncertainty in Phase 2.** Bootstrapping the 150 queens to re-estimate Σ moves the top-2 behavioral plane by a median of 20° (95%: 31°). The single axes 1 and 2 can swap: their eigenvalue intervals overlap.
- **Embedding uncertainty is not propagated into Phase 2.** In Phase 1, refitting the 30 embeddings on resampled games (`queen_boot.py`) moved the top-1 and top-2 swap axes by a median of 11°, and the top-3 and top-4 subspaces by 19–22°. The original embeddings differ from the unit-weight refit by 9–37°. So a refit doesn't reproduce joint training exactly, and the refit intervals are probably too narrow.
- **Identity effects are only part of a queen's style.** Skill tier, scene and date are separate inputs, so what is measured here is how play differs *given* those. Skill still leaks into the embedding (PC1 ρ −0.75 with rating, even with rating as an input).
- **In-sample.** The model was trained on these games. This describes the styles the model learned; it does not test them on held-out games. The out-of-fold plan (5 fold models) would allow that.
- **Queens with under 300 games are noisier.** Their neighbour sets are no more stable than the rest (Jaccard 0.28 vs 0.24). Their embeddings themselves are less pinned down, which this analysis doesn't measure.
- **G is local.** The near-perfect fit means the second-order picture holds for distances between real queens (up to 45 milli-nats). It says nothing about extrapolating far outside the queens' range.

## Files

- **Script:** `state_seq/queen_style_axes.py`.
  - Phase 1 (CPU): `--phase 1`, about 13 s.
  - Phase 2 (GPU, about 33 min for 3,000 games): `--phase 2`.
  - `--max-games N` for quick runs, `--seed`; `--replot` redraws the Phase 2 plots on CPU.
- **GPU job:** `state_seq/scripts/queen_style_axes.sh` (gpuq run `run-20261224T162906Z-b5b5e88270`, 12:02–12:38 PM PST): a 50-game smoke test, then the full run.
- **Results:**
  - `state_seq/results_queens_all_skd_style_axes_phase{1,2}.{txt,json}`
  - `state_seq/runs/queens_all_skd/style_axes_G.npz`: G_own, G at the mean, G at each of the 30 queens, G on each half of the games, the checks.
- **Plots:** `state_seq/plots/queen_style_axes/`.
