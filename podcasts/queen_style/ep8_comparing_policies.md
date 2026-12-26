# Episode 8: Comparing Players by Their Policies

MAYA: Welcome back to the last episode of the series. After seven episodes surveying other fields, today is about what to actually do. The question is simple to state. You've trained a policy conditioned on player identity. How do you compare two players?

DEV: And I'll admit my default answer. You've got a sixteen-dimensional embedding per queen. Run k-means on the embeddings, or UMAP them and squint. Why isn't that the end of the episode?

MAYA: Because the embedding table is the least trustworthy part of the model. Running example: a GRU reads game-state sequences and predicts win probability and each player's next action. We add a small learned vector per queen, a few hundred queens, some with thousands of games and some with a handful, so the action head becomes pi of a given s and z. Early result: identity helps held-out likelihood, but only modestly.

DEV: Fine. And the embeddings are just parameters trained by gradient descent. What's wrong with them?

MAYA: Three things. First, non-identifiability. The embedding enters the network through a linear layer. If you rotate every embedding by some orthogonal matrix and apply the inverse rotation to that first weight matrix, the network computes exactly the same function. Same for rescaling. So the coordinates mean nothing on their own. Euclidean distance survives rotations, but not anisotropic scaling, and the network is free to stretch one direction and shrink another.

DEV: But k-means only cares about distances. If the optimizer happens to stretch an axis, that changes the clusters?

MAYA: It does. Second problem: dead or near-dead directions. Some directions in z-space barely move the output. Two queens can be far apart along a direction the network ignores and look very different in Euclidean distance while their policies are nearly identical. Weight decay helps a bit, but it doesn't tell you which directions matter.

DEV: And the third?

MAYA: The low-data queens. A queen with eight games gets few gradient updates, and with weight decay or a prior on the embedding, her vector stays near wherever it was initialized, usually near the origin. So in embedding space all the rarely seen queens pile up in the middle. Your clustering will discover a cluster there that means "we don't know much about these people," and it looks like a style.

DEV: The "mysterious centrist" cluster. I've seen that in recommender embeddings too.

MAYA: Same phenomenon. So the proposal for this episode is to stop measuring distances in parameter space and measure them in behavior space. Define the distance between queen i and queen j as the expected Jensen-Shannon divergence between their action distributions, averaged over some reference distribution of states. D of i, j equals the expectation, over states s drawn from q, of JS between pi of dot given s and z i, and pi of dot given s and z j.

DEV: Why Jensen-Shannon and not KL?

MAYA: It's symmetric, bounded, and its square root is a proper metric, which clustering methods appreciate. KL blows up when one policy puts near-zero mass on an action the other likes, which happens with rare actions all the time. Total variation would also work. The point is comparing outputs, not parameters.

DEV: Okay, walk me through why that fixes the three problems.

MAYA: Any reparameterization that leaves the function unchanged leaves the distance unchanged, and a direction in z that doesn't change the policy contributes nothing. The low-data shrinkage problem is partly fixed. A shrunken queen will now look like the population-average policy, which is honest, but she still looks like it. We'll come back to that.

DEV: Let me push on the reference distribution. You said states drawn from q. Which states?

MAYA: That's the most important design decision, because different choices of q answer different questions. Option one: league-average states. Sample states from the whole dataset, all games, all players. The distance then answers "if both queens were dropped into the same typical situations, how differently would they act?" That's the cleanest notion of style, because you control for situation.

DEV: But a lot of league-average states are boring. Early game, nothing's happening, everyone flies toward the same spot.

MAYA: Right, and averaging over near-forced decisions pulls every pair toward zero. Which motivates option two: high-leverage states. Weight states by how much the outcome hinges on them. You already have a win-probability model, so you can define leverage as, say, the spread in predicted win probability across the actions available, or how much win probability moves over the next few events. Then the distance answers "how differently do these queens act when it matters?"

DEV: Doesn't that conflate style with skill? In high-leverage states, the better player makes the better move.

MAYA: It can, and you should expect high-leverage distances to correlate more with skill. That's not a bug if you know it. It's why you report more than one. Option three: states either player actually visited. Take the union of states from queen i's games and queen j's games and evaluate both policies there.

DEV: What does that answer that league-average doesn't?

MAYA: An aggressive queen generates states the other queen rarely sees, and you want to know what the other would do there. It's closer to the counterfactual swaps from the ghosting episode. The cost is extrapolation: the model is least reliable for a player in states she never visits.

DEV: So league-average for clean style, high-leverage for decisions that matter, visited states for "trade places." Is there a reason not to just compute all three?

MAYA: None. A few hundred queens times twenty thousand states is a few million passes through the action head, and the GRU trunk is computed once and reused.

DEV: That assumes z only enters at the head. If it goes into the GRU, you can't reuse the trunk.

MAYA: Right, and head-only injection also makes the counterfactual clean: same history, same teammates and opponents, different decision-maker. Feeding z into the recurrence means asking how this queen would have interpreted a history she didn't produce. For comparing policies, inject at the head.

DEV: Is anyone doing this kind of divergence-over-states comparison in published work?

MAYA: A closely related idea appeared in May 2026. Sogliuzzo, Rautureau, and Piette, in "Toward Modeling Player-Specific Chess Behaviors," adapt Maia-2 with champion-specific embeddings for sixteen historical world champions and propose a style metric based on Jensen-Shannon divergence. But their metric differs from ours in an instructive way. They encode board transitions with an autoencoder, project to two dimensions with UMAP, bin into a fifteen by fifteen grid, and compute the divergence between the player's and the model's distributions over those bins.

DEV: So it's a divergence between marginal distributions of moves, not between policies at the same state.

MAYA: Exactly. It asks whether the overall texture of play matches, not whether the decisions match position by position. And they found something striking. Adding a small Monte Carlo tree search dropped average move-matching accuracy from about 45.5 percent for the fine-tuned model to 26.3 percent, while their divergence metric improved, from 0.141 to 0.101.

DEV: That's a huge accuracy drop for a "better style" claim.

MAYA: And the authors flag the caveat themselves: some of the measured similarity may come from smoothing introduced by search and by the dimensionality-reduction pipeline rather than true stylistic fidelity. The lesson for us is about the metric. A marginal-distribution metric can reward a model for spreading probability around. A per-state conditional divergence can't be fooled that way, because a policy that's diffuse at every state gets compared to a sharper one state by state.

DEV: Did they do anything like a re-identification sanity check?

MAYA: Sort of. They report that a player's own train-versus-test divergence stayed at or below about 0.069, while the smallest divergence between different players was about 0.101. That's the shape of check you want: the metric should say a player is closer to their own held-out self than to anyone else.

DEV: Let's go back to the shrinkage problem. Policy-space distance makes a low-data queen look average. How do you deal with that properly?

MAYA: You lean into it, with partial pooling. The statistical intuition is old. Efron and Morris in 1975 took eighteen major-league batting averages after each player's first forty-five at-bats and showed that shrinking every average toward the group mean predicted the rest of the season better than the raw averages. A player who started hot is probably not that good, and the less data you have, the more you shrink.

DEV: And the neural-net version of that is a prior on z.

MAYA: A Gaussian prior on the embedding, which is weight decay, gives you some of it. But there's a more practical version I like: embedding dropout to a shared anonymous policy. During training, with some probability, say ten or twenty percent, you replace a queen's z with a single learned "unknown queen" vector. That forces the network to learn a good population policy for the anonymous vector, and the individual vectors become offsets from it. It's the same trick diffusion models use when they randomly drop the conditioning label.

DEV: What does that buy you over plain weight decay?

MAYA: Two things. First, you get a well-defined reference policy, pi given s and z anonymous, and you can measure every queen's distance from it. That's a clean "how distinctive is this player" number. Second, at inference, you can blend. For a queen with few games, use a mixture of her policy and the anonymous policy, with weights depending on game count, or interpolate in z-space between her vector and the anonymous vector. That's empirical Bayes in spirit: estimate how much queens vary from the population, then trust each individual in proportion to her data.

DEV: How do you pick the blending weight without hand-waving?

MAYA: Bucket queens by game count and choose the weight that maximizes held-out likelihood per bucket. If the optimal weight on the individual stays near zero even for queens with hundreds of games, identity isn't carrying much.

DEV: Which brings me to the elephant. You said identity helps only modestly. If the likelihood gain is small, is there any style to cluster?

MAYA: That's the right first question, and it's the first evaluation. Measure held-out likelihood gain from identity, per queen, on games the embedding never saw. Look at the distribution, not just the average. Often the average gain is small because most decisions are forced by the situation, while a subset of queens have a large, reliable gain. McIlroy-Young and colleagues' individual chess models are a useful calibration. Fine-tuning Maia on a single player's games raised move-prediction accuracy by a bit over four percentage points on average, and the gains were significant for players with at least five thousand games. With about a thousand games, the personalized models were actually worse than the best-matching base model.

DEV: Five thousand games. Most of our queens don't have anywhere near that.

MAYA: Right, but that was full fine-tuning of a big network per player, which overfits with little data. A sixteen-dimensional embedding is much lower capacity, so it should need less. Still, it's a reminder that modest gains are expected, and that the gains concentrate in heavy players. A small average likelihood gain isn't evidence of no style. It's evidence that most moves aren't stylistic.

DEV: What's the second evaluation?

MAYA: Stability. Train the model with several seeds, and with different folds of games held out. Compute the policy distance matrix each time and cluster. Compare clusterings with the adjusted Rand index or pairwise co-assignment rates. If clusters reshuffle across seeds, they're noise. I'd expect embedding-space clusters to be less stable than policy-space ones, for the scaling and dead-direction reasons, and showing that side by side is a good way to convince a skeptic.

DEV: And if the distance matrix is stable across seeds but the clusters aren't?

MAYA: Then style may be a continuum, and forcing k clusters is the mistake.

DEV: Third?

MAYA: Re-identification. Split each queen's games in half, train or fit embeddings on one half, and for each game in the other half ask which queen's policy gives it the highest likelihood. This is "which player would most likely have made these choices." It's the stylometry idea. McIlroy-Young's individual chess models, which weren't trained to identify anyone, picked the right player out of four hundred about ninety-eight percent of the time from a hundred games. Accuracy dropped a lot when you restricted to moves after the opening, which is a reminder that a lot of identifiability comes from habitual openings, and you should ask what your analog of the opening is.

DEV: In Killer Queen, the first few seconds are pretty scripted. Queens fly to the same places.

MAYA: So drop or down-weight them and see how much re-identification survives. And control for the things that identify a player without being style: team, venue, cabinet, time period. If your model can identify a queen because she always plays on one cabinet whose map rotation differs, that's not style.

DEV: You can do that per decision too. One state, one action, which queen most likely made it?

MAYA: Bayes' rule over queens gives a posterior, and looking state by state shows which decisions are signature moves. Which leads to finding states of maximal disagreement.

DEV: Meaning what, concretely?

MAYA: That's the payoff for interpretability. For any pair of queens, or a cluster versus the rest, rank reference states by the divergence between their policies. Look at the top hundred. That's where they differ. If the top states for two clusters are all, say, situations where the queen can either contest the snail or go hunt a warrior, and one cluster consistently hunts, you've found a decision tendency you can name.

DEV: Rank real states, I assume, rather than optimizing synthetic ones.

MAYA: Yes. Optimized states drift off the data manifold, and the model's behavior there says nothing about the players.

DEV: Fourth evaluation, the one I care about most. How do you know your clusters are style and not just skill or role?

MAYA: Test it directly. Skill: regress cluster membership or the leading axes of the distance matrix on a skill proxy, like rating or win rate. If a cluster is essentially "strong queens," you've rediscovered skill. A useful trick is to compute distances using a q made of states that both players reach, and to ignore actions that the win model scores as clear mistakes, so that you're comparing choices between reasonable options. That echoes the style-versus-skill episode: style is the variation among roughly equally good choices.

DEV: And role?

MAYA: For queens, role is fixed but team context isn't. A queen whose team relies on the snail will look different from one whose team runs warriors, so some of queen style is team strategy. If enough queens play on multiple teams, check whether their distances shift with teammates; otherwise report it as a caveat.

DEV: So the eval suite is likelihood gain, stability, re-identification, and an interpretability check against skill and role.

MAYA: Plus one practical thing: report each queen's game count next to her cluster. If the low-data queens all land together, it's the shrinkage cluster again, even in policy space, so exclude queens below a game threshold from clustering.

DEV: Before we wrap, how does this relate to the multi-agent RL work on policy representations?

MAYA: Grover and colleagues, at ICML in 2018, learned policy representations from a small amount of each agent's interaction data, with an objective inspired by imitation learning and agent identification, and evaluated them on prediction, clustering, and downstream RL. That's our likelihood-gain and re-identification checks folded into training. And Pacchiano and colleagues compare RL policies by Wasserstein distances between embeddings of their behavior. Same philosophy: compare policies by what they do, not by their parameters.

DEV: Okay, give me the recipe in one breath.

MAYA: Inject the queen embedding at the action head. Train with embedding dropout to a shared anonymous vector. Build three reference state sets: league-wide, high-leverage weighted by the win model, and each pair's visited states. Compute expected Jensen-Shannon distances between queen policies on each set. Check per-queen held-out likelihood gain, blend low-data queens toward the anonymous policy, and exclude the very low-data ones from clustering. Cluster on the distance matrix, check stability across seeds and folds, check re-identification, then read off the states of maximal disagreement and test whether the clusters are explained away by skill or team.

DEV: And if identity still only helps modestly?

MAYA: Then that's a finding. It says most queen decisions in this game are dictated by the situation, and the style that exists lives in a minority of decisions. The policy distance framework will still tell you which decisions those are, and that's probably the most interesting thing you'll learn.

DEV: That's a good place to end the series.

MAYA: Thanks for listening, all eight episodes.

## Sources

- Sogliuzzo, L., Rautureau, A., & Piette, E. (2026). Toward Modeling Player-Specific Chess Behaviors. arXiv:2605.11893. https://arxiv.org/html/2605.11893
- McIlroy-Young, R., Wang, R., Sen, S., Kleinberg, J., & Anderson, A. (2022). Learning Models of Individual Behavior in Chess. Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '22), 1253–1263. doi:10.1145/3534678.3539367. arXiv:2008.10086. https://ar5iv.labs.arxiv.org/html/2008.10086
- Grover, A., Al-Shedivat, M., Gupta, J., Burda, Y., & Edwards, H. (2018). Learning Policy Representations in Multiagent Systems. Proceedings of the 35th International Conference on Machine Learning, PMLR 80:1802–1811. https://proceedings.mlr.press/v80/grover18a.html
- Pacchiano, A., Parker-Holder, J., Tang, Y., Choromanska, A., Choromanski, K., & Jordan, M. I. (2019, rev. 2020). Learning to Score Behaviors for Guided Policy Optimization. arXiv:1906.04349. https://arxiv.org/abs/1906.04349
- Efron, B., & Morris, C. (1975). Data Analysis Using Stein's Estimator and Its Generalizations. Journal of the American Statistical Association, 70(350), 311–319. Dataset description: https://search.r-project.org/CRAN/refmans/pscl/html/EfronMorris.html ; RAND report version (R-1394): https://www.rand.org/pubs/reports/R1394.html
