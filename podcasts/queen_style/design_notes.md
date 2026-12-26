# Queen-style model: design and experiment ideas from the podcast series

Ideas the episodes raise for the per-queen model (shared GRU + per-queen embedding, trained on next intent / next event). Each item names the episode it comes from. These are proposals, not results.

[Conditioning](#conditioning) · [Representation](#representation) · [Evaluation](#evaluation) · [Clustering and comparing queens](#clustering-and-comparing-queens) · [Confounds to control](#confounds-to-control) · [Decision quality](#decision-quality)

## Conditioning

- **Rating as an input** (ep 1, 7). Feed the queen's rating, bucketed into learned embeddings as in Maia-2, so the identity vector models style net of skill rather than becoming a rating ladder.
- **Opponent queen** (ep 1). Add the opposing queen's rating or identity. Maia-2's opponent embedding changed up to 6% of predictions.
- **Keep the recurrence** (ep 1). Maia-2 dropped move history because chess is nearly Markov. Our state features omit positions, so history carries more.
- **Where the embedding enters** (ep 8). Feeding it in only at the action head gives a clean counterfactual: same history, different decision-maker. Feeding it into the GRU input, as now, lets it reinterpret history. Worth an A/B.

## Representation

- **Freeze the network, fit only the vector** (ep 2) for new or low-game queens. This tests whether the 50-game minimum can come down (Maia4All gets by with about 20 games).
- **Amortized encoder over a queen's recent games** instead of a lookup table (ep 3). It shares strength across low-data queens and gives per-game embeddings.
- **Per-game style code with a prior centered on the queen's identity vector** (ep 4). Within-queen variation becomes measurable: the variance split between queens and between games.
- **A bottleneck before clustering**, such as a KL penalty or compression (ep 3). A good predictor doesn't guarantee a clusterable space.

## Evaluation

- **Shuffle test** (ep 3). Swap queens' vectors at random and measure how much the loss worsens. This tells you how much the model relies on identity.
- **Re-identification vs. number of held-out games** (ep 2, 8). Identification can be strong even when the per-move gain is small.
- **Per-action reliability and breakdown by leverage** (ep 1). Report where the identity gain comes from: near-forced decisions, or states where the win-probability model says the queen's next action matters.
- **Distribution of the per-queen held-out gain**, not just the mean (ep 8).
- **Drop the scripted opening seconds** and see how much identification survives (ep 8; the analog of Maia skipping openings, ep 1–2).

## Clustering and comparing queens

- **Cluster on policy distance, not raw vectors** (ep 8). Use the expected Jensen–Shannon divergence between queens' action distributions over a reference set of states. Use three reference sets: league-wide, high-leverage (weighted by the win model), and each pair's visited states.
- **Report the states of maximal disagreement** for each pair of clusters. These are the signature decisions (ep 8).
- **Distinctiveness score** for each queen: her distance from the anonymous (embedding-dropout) policy (ep 8).
- **Blend individual and anonymous policies by game-count bucket**, with the blend weight tuned on held-out data (ep 8).
- **Stability** (ep 4, 8). Neighbors and clusters should hold up across seeds and folds. Interpret neighborhoods, not axes.
- **Low-game queens** (ep 8). Show each queen's game count next to her cluster, and exclude queens below a threshold.

## Confounds to control

- **Context vs. style split** (ep 2). Fit a queen's vector separately on two halves of her games, split by map or by team, and compare the gap with the distance between two different queens.
- **Teammates** (ep 5, 8). Queens who changed teams show whether a vector moves with the team.
- **Naive frequency baseline** (ep 5). Cluster plain action frequencies next to the state-conditioned version. Where the two disagree is the role and situation effect.
- **State blind spots** (ep 5). There are no positions in the features, so position-driven choices will look like temperament.
- **Venue, cabinet and time period** (ep 8). These can identify a queen without being style.

## Decision quality

- **Regret per decision from the win model** (ep 7): Q(s, best) − Q(s, chosen). The win model encodes average continuation, so check each flagged queen's realized outcomes against predicted ones.
- **Counterfactual swaps** (ep 6). Use them as probes only. Check how much the two queens' visited states overlap before trusting a swap, and prefer per-state action distributions over rollouts.
- **Check clusters against rating and regret** (ep 7). If clusters line up with rating, the model has found skill dressed up as style.
