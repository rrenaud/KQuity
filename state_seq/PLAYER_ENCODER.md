# Failure report: a shared player and team encoder does not beat a plain network at full data

[Summary](#summary) · [Background](#background) · [The idea](#the-idea) · [The experiment](#the-experiment) · [Results](#results) · [Why sharing helps, and the flip guarantee mostly doesn't](#why-sharing-helps-and-the-flip-guarantee-mostly-doesnt) · [Caveats](#caveats) · [Recommendation](#recommendation) · [Full tables](#full-tables) · [Files](#files)

Artifact version of this report: https://claude.ai/artifact/Ca8rDVVCSb1qHJx7AHLbae

## Summary

We predict who will win a game of Killer Queen from a snapshot of the game. We tried a neural network that reuses one small sub-network for every player and one for both teams. Trained on 25,000 games, it beat an ordinary neural network on the 2026 tournament games. With 200,000 games the advantage disappears, and both networks match the tree model already in production. **As a production improvement it failed:** it ties at about twice the computation, so the production model stays as it is.

In one paragraph: telling the network "every player slot works the same way, and both teams work the same way" is a built-in hint. With little data, that hint saves the network from learning the same thing eight times, so it predicts better. With plenty of data an ordinary network learns it anyway, and the hint stops mattering.

## Background

### The game

**Killer Queen** is a 5-versus-5 arcade game. Each team, **blue** and **gold**, has a queen and four workers. Workers can collect berries, ride a snail, or turn into armed warriors at **gates**, where they can pick a speed or a warrior upgrade. A team wins by filling its hive with berries, by riding the snail to its goal, or by killing the enemy queen three times.

### The win-probability model

At every moment in a game (every time something happens), we take a snapshot and ask: what is the probability that blue wins from here? The snapshot is 60 numbers:
- **per team:** lives left, berries deposited, warrior counts and, for each of the four workers, whether it carries a berry or has upgrades
- **shared:** who controls each gate, the map, and the snail's position
- **recent history:** a few short summaries, for example seconds since a team last killed the enemy queen

### Terms

- **nl90:** the model currently in production, a gradient-boosted tree model (CatBoost) on those 60 numbers. It is the bar every new model has to beat.
- **Log loss, in milli-nats (mn):** how we score predictions. It rewards confident predictions that turn out right and punishes confident ones that turn out wrong. Lower is better. We report it per game moment, multiplied by 1000. Differences of 1–3 mn are meaningful at this scale; random guessing would score about 693.
- **Holdout sets:** games the models never train on.
  - **tourn2026** (1,231 games from 2026 tournaments) and **tourn_old** (693 older tournament games) are the honest tests.
  - **val** (10,000 ordinary games) is also used to tune settings and decide when to stop training, so it flatters every model a little.
- **Confidence interval and \*:** we resample games at random 2,000 times to see how much a difference could move by chance. A \* means the 95% interval excludes zero, so the difference is unlikely to be luck.

## The idea

An ordinary neural network (a multilayer perceptron, here called **Plain**) sees the 60 numbers as one flat list. It has no idea that worker 1 and worker 3 are the same kind of thing, or that blue's numbers mean the same as gold's. It has to learn each of those facts separately from data.

The **shared encoder** builds that structure in, in three steps:
1. **Player encoder:** one small network reads one worker (berry? speed? wings? bot?) plus the map. The same network is reused for all eight workers.
2. **Team encoder:** a team's four worker summaries are combined (sum and max, so order doesn't matter) with the team's own numbers. The same network is reused for blue and gold.
3. **Game network:** a final network reads both team summaries plus the shared state (gates, snail, map) and outputs the probability that blue wins.

A second, separate idea is the **team-swap guarantee**. If you swap a game's colours, the chance that blue wins should become the old chance that gold wins. Models usually learn this by seeing each game twice, once with colours swapped. It can instead be guaranteed exactly by construction: run the network on the game and on the swapped game, and take the difference. We call that **flip-built-in**.

Combining the two ideas gives four models:

| short name | in the code | what it is |
|---|---|---|
| **Plain** | `mlp` | An ordinary neural network over all 60 numbers. The baseline. |
| **Plain + flip-built-in** | `mlp-anti` | The plain network run on the game and on the team-swapped game; the answer is the difference. |
| **Shared** | `set-sym` | The shared player and team encoders, then a plain network on top. |
| **Shared + flip-built-in** | `set` | The shared encoders, with the team-swap guarantee built in. |

## The experiment

- **Three training-set sizes:** 2,000, 25,000 and 200,000 games (2K, 25K, 200K). The small sizes show whether the built-in structure helps when data is short.
- **Fair tuning:** each model got its own automated search for its best settings (learning rate, size, regularisation): 30 tries at 2K and 25K, 12 at 200K. At 200K we also ran all models with one identical set of settings at about 1 million parameters each, to rule out tuning luck.
- **Repeats:** each final model was trained 3 times with different random seeds, and the predictions were averaged.
- **Same inputs:** every model sees exactly the 60 numbers nl90 uses, so the only difference is the network design.

## Results

Each row is a model's log loss minus the Plain network's, both trained on the same number of games. Negative means the model beat Plain. Brackets are the 95% interval.

**2026 tournaments**

| training games | model | change vs Plain |
|---|---|---|
| 2K | Shared + flip-built-in | +1.54 [−1.7, +4.9] |
| 2K | Shared | +1.71 [−0.6, +4.1] |
| 25K | Shared + flip-built-in | **−2.58 [−4.7, −0.5] \*** |
| 25K | Shared | **−3.71 [−6.5, −1.0] \*** |
| 25K | Plain + flip-built-in | −1.31 [−2.3, −0.3] \* |
| 200K, own tuning | Shared + flip-built-in | −0.44 [−1.5, +0.6] |
| 200K, same settings | Shared + flip-built-in | −0.28 [−1.2, +0.6] |
| 200K, same settings | Plain + flip-built-in | −0.38 [−0.9, +0.1] |

- **25K games:** both shared designs beat Plain on the 2026 tournaments, by 3.7 mn (Shared) and 2.6 mn (Shared + flip-built-in). Both differences are significant, and both designs also beat Plain on val.
- **200K games:** every difference is under half a milli-nat and none is significant. All of these networks land within about 0.5 mn of nl90 on the 2026 tournaments.
- **2K games:** the shared designs win by about 8 mn on val but not on the tournaments. With so little data, the val gain may come from val's different mix of games (see [Caveats](#caveats)) rather than better predictions in general.

**Older tournaments**

| training games | model | change vs Plain |
|---|---|---|
| 2K | Shared + flip-built-in | +0.10 [−5.9, +6.3] |
| 2K | Shared | +1.54 [−3.5, +7.5] |
| 25K | Shared + flip-built-in | −1.50 [−4.6, +1.6] |
| 25K | Shared | +0.36 [−3.7, +4.7] |
| 25K | Plain + flip-built-in | −1.64 [−3.3, −0.0] \* |
| 200K, own tuning | Shared + flip-built-in | −0.69 [−2.2, +0.9] |
| 200K, same settings | Shared + flip-built-in | +0.36 [−0.7, +1.5] |
| 200K, same settings | Plain + flip-built-in | −0.50 [−1.2, +0.3] |

On the older tournaments no design is clearly better at any size. That set has few games, so its intervals are wide.

## Why sharing helps, and the flip guarantee mostly doesn't

- **It's the sharing.** Shared (without the flip guarantee) does as well as or better than Shared + flip-built-in. The flip guarantee on the Plain network helps a little at 25K on the tournaments (about 1.5 mn), but not on val, and not at 2K or 200K.
- **It isn't just size.** At 25K, making the Plain network bigger didn't help: its best settings all scored 572.6–572.9 on val, whatever their size. The shared designs reached 569.7–571.0.
- **What the flip guarantee is good for:** it makes P(blue wins) = 1 − P(gold wins) exact, which matters for displays and what-if tools, and it halves training work. It costs twice the computation per prediction.
- **Side finding:** giving the Plain network the 60 production inputs instead of an older 52-number snapshot improved it by 2.6 mn on val. At 200K, better inputs mattered more than network design.

## Caveats

- Only 3 runs per model and one training subset per size. At 2K, runs vary by 1–5 mn from seed to seed, and some best settings sit at the edge of the search range.
- val is used for tuning, so its differences are optimistic. Trust the tournament numbers more.
- The 2K and 25K training games are the highest-quality games available, while val is the next tier down. That mismatch probably explains why the 2K val gain doesn't show up on the tournaments.
- All models learned only from final outcomes. Other training tricks that help small-data models, such as learning from a stronger model's predictions, were not combined with the shared design.
- The worker slots are already sorted by strength in the input, which gives the Plain network part of the structure for free.

## Recommendation

- **Keep nl90 in production.** At full data the shared design ties both the Plain network and nl90, at about twice the computation.
- **Use the shared design for small-data models,** around 25,000 games or fewer: for example a model per map, per game version, or per local scene. Prefer Shared; use Shared + flip-built-in when exact blue/gold symmetry matters.
- **Possible next step:** combine the shared design with learning from a stronger model's predictions at 5K–25K games, to see if the gains add up.

## Full tables

Log loss in mn; differences negative = better; \* = 95% interval excludes zero. nl90 was trained on the full data in every row, so at 2K and 25K it is a production bar, not a like-for-like comparison.

**Tournaments**

| training games | model | tourn2026 | vs Plain | vs nl90 | tourn_old | vs Plain | vs nl90 |
|---|---|---|---|---|---|---|---|
| 2K | Plain | 583.59 | | +26.7 \* | 569.73 | | +3.1 |
| 2K | Plain + flip-built-in | 583.98 | +0.39 | +27.1 \* | 570.04 | +0.31 | +3.4 |
| 2K | Shared | 585.30 | +1.71 | +28.4 \* | 571.27 | +1.54 | +4.7 |
| 2K | Shared + flip-built-in | 585.13 | +1.54 | +28.2 \* | 569.83 | +0.10 | +3.2 |
| 25K | Plain | 564.17 | | +7.3 \* | 566.12 | | −0.5 |
| 25K | Plain + flip-built-in | 562.86 | −1.31 \* | +6.0 \* | 564.48 | −1.64 \* | −2.1 |
| 25K | Shared | **560.46** | **−3.71 \*** | +3.6 \* | 566.47 | +0.36 | −0.1 |
| 25K | Shared + flip-built-in | 561.60 | **−2.58 \*** | +4.7 \* | 564.62 | −1.50 | −2.0 |
| 200K, own tuning | Plain | 557.46 | | +0.55 | 566.04 | | −0.56 |
| 200K, own tuning | Shared + flip-built-in | 557.01 | −0.44 | +0.11 | 565.35 | −0.69 | −1.25 |
| 200K, same settings | Plain | 557.23 | | +0.32 | 565.96 | | −0.65 |
| 200K, same settings | Plain + flip-built-in | 556.85 | −0.38 | −0.06 | 565.46 | −0.50 | −1.14 |
| 200K, same settings | Shared + flip-built-in | 556.95 | −0.28 | +0.04 | 566.32 | +0.36 | −0.28 |
| all | **nl90** (production tree model) | **556.91** | | | 566.60 | | |

**val (also used for tuning)**

| training games | Plain | Plain + flip | Shared | Shared + flip | Shared + flip vs Plain | nl90 |
|---|---|---|---|---|---|---|
| 2K | 600.47 | 601.97 | 594.08 | **592.62** | −7.85 \* | 560.07 |
| 25K | 572.86 | 573.22 | **569.68** | 570.71 | −2.15 \* | 560.07 |
| 200K, own tuning | 559.95 | | | **559.93** | −0.02 | 560.07 |
| 200K, same settings | 559.95 | 559.92 | | **559.78** | −0.17 | 560.07 |

## Files

The code was written by a separate agent and lives in its worktree, under `state_seq/player_encoder/`; it is not in this commit.

| file | what |
|---|---|
| `pe.py` | data loading, the four models, training |
| `search.py` | per-model settings search, then 3 runs with the best settings |
| `report.py` | evaluation tables (`results_pe_<name>.{txt,json}`) |
| `runs/<tag>/` | predictions, saved models and every search trial |

GPU jobs ran through the shared `gpuq` queue under the experiment name `state-seq-player-encoder`.
