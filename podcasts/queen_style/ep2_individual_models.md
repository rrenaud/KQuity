# Episode 2: Personal Models and Behavioral Stylometry

MAYA: Welcome back. Last time we covered Maia and Maia-2, the chess models trained to predict what a human at a given rating will play, not what the best move is. Today we go from rating bands to individual people. Can you build a model of one specific player, and can you tell who's playing just from their moves?

DEV: My question for the whole episode: if a model gets a per-player identity, how much should it help? I keep seeing small gains, and I can't tell if identity barely matters or my metric is wrong.

MAYA: These papers have a fairly clear answer. Four papers today: two on personal models and stylometry, one on compact style vectors, and one on modeling a player from very few games.

DEV: Start with the first one.

MAYA: "Learning Models of Individual Behavior in Chess," by McIlroy-Young, Russell Wang, Siddhartha Sen, Jon Kleinberg and Ashton Anderson. It appeared at KDD in twenty twenty-two. The idea: fine-tune a separate copy of Maia for each player.

DEV: What data?

MAYA: Rated blitz games from Lichess, twenty thirteen through twenty twenty, players roughly in the eleven hundred to two thousand rating range, titled players excluded. The main evaluation set is four hundred players with very long histories, each with held-out test games.

DEV: Which Maia do they start from, and what exactly gets fine-tuned?

MAYA: They start from Maia nineteen hundred, and report that the starting level made little difference. Starting from Maia's weights beat random initialization by a lot, and freezing layers only hurt, so the whole network gets fine-tuned, about thirty thousand steps of SGD with momentum.

DEV: So every player gets a full copy of the network. And the payoff?

MAYA: They measure move-matching accuracy on held-out games, ignoring the first ten plies, because openings are memorized and easy. The comparison is to whichever Maia level best matches that player. On average, the personalized model wins by a bit over four percentage points; the supplement says four point one nine, with a standard error around a tenth of a point.

DEV: Four points. Starting from what?

MAYA: The base Maia is in the low fifties. Their table by training-set size is the most useful part. With five thousand games, base is fifty-three point two and personalized is fifty-five. With twenty thousand games, fifty-two point four versus fifty-six point four. With forty thousand games, fifty-two point eight versus fifty-eight. And with only one thousand games, the personalized model is worse: forty-nine point seven against fifty-two point seven.

DEV: So full fine-tuning on a thousand games overfits and loses three points.

MAYA: The authors speculate it's overfitting on too small a training set. Whatever you call it, retraining every weight on a thousand games lets the model drift away from the general chess knowledge it started with. Freezing the shared network and fitting only a small per-player piece avoids that, and that's where the last two papers go.

DEV: Something else about that table bothers me. Forty thousand blitz games is an enormous number for one person. Those players aren't typical amateurs, they're the most dedicated grinders on the site. And their histories span years. Their rating and style must have changed over that time.

MAYA: Fair on both counts. The paper doesn't justify the selection beyond needing lots of data, so the headline gains are for heavy players, and the gains with little data are the ones that are bad. On change over time, they do one partial check: a holdout made entirely of a later month, December twenty twenty, gave qualitatively identical results. But a single model per player still averages over years of improvement, so "the player's style" means their average style over that window.

DEV: One obvious objection. Maybe the personal model just memorizes the player's opening repertoire, and everything else is noise.

MAYA: They address that. At ply zero to four, every position in the test set appeared in training. By ply thirty, only two hundredths of a percent of test positions had been seen before. The personalized model still beats base Maia throughout the game, on positions it has never seen. It also wins at every level of move quality, from best moves to blunders. So it's learning something about how the person plays, not just which openings they know.

DEV: Did it work for strong players?

MAYA: No, and they say so. Preliminary attempts on grandmasters didn't show the same gains. Their conjecture is that the strongest players tend to play near-optimal moves, so there's less room for a human-specific model to beat an engine. Put differently, an amateur's mistakes are personal, while strong play converges on a narrow set of good moves, which leaves less space for individual habits to show. The results are for amateur blitz.

DEV: Okay. Where does stylometry come in?

MAYA: Once you have four hundred personal models, you can turn them around. Take a set of games from an unknown player, score them under every model, and predict the player whose model fits best. Random chance is a quarter of a percent. With ten games and all moves counted, they pick the right person eighty-six percent of the time. With a hundred games, ninety-eight percent.

DEV: Which includes openings.

MAYA: Right, and this is where it gets interesting. If you only use moves after ply ten, a hundred games gives ninety-five percent. After ply thirty, a hundred games gives fifty-five percent, and ten games only eleven percent. So the opening does a lot of the identification work. But even deep in the middlegame, where per-move accuracy gains are a few points, you still get to fifty-five percent among four hundred people.

DEV: That's the tension you mentioned. Four points of accuracy, and yet near-perfect identification.

MAYA: Yes. Each move gives a small likelihood ratio favoring the true player's model. Over thousands of moves those ratios multiply. The paper sketches a bound: with four hundred candidates and a ten percent relative edge per move, on the order of twenty thousand moves gets you to ninety percent confidence. Their own formula seems to give closer to twenty-five thousand, so treat the exact figure loosely. The point stands: a small, consistent edge per move, summed over many moves, separates people.

DEV: And a baseline that doesn't use a move model?

MAYA: Naive Bayes on centipawn-loss profiles, basically how often you make mistakes of each size, peaked at one point four percent. Mistake statistics don't identify you; your move choices do.

DEV: Second paper.

MAYA: "Detecting Individual Decision-Making Style: Exploring Behavioral Stylometry in Chess," same group, NeurIPS twenty twenty-one. Instead of a network per person, they train one encoder that maps games to vectors, so identification becomes nearest-neighbor search.

DEV: Give me the architecture.

MAYA: A Maia-style convolutional network encodes each move, looking at the board before and after it. A transformer reads the sequence of moves and produces a single five-hundred-twelve-dimensional vector for the game. A player's embedding is just the average of their game vectors.

DEV: Trained with what loss?

MAYA: Generalized end-to-end loss, borrowed from speaker verification. Each batch is forty players times twenty games. The loss pulls each game vector toward its own player's centroid and away from the others, using scaled cosine similarity. A transformer beat an LSTM, about eighty-six percent versus seventy-eight on the main task.

DEV: Training set size?

MAYA: About sixty-four million games from about sixteen thousand players. At evaluation, each candidate has a hundred reference games, and the unknown player has a hundred separate query games. The main task has nearly three thousand candidates, and the query players were not seen in training.

DEV: Results?

MAYA: Using all moves, the top-one accuracy is ninety-seven point nine percent. That's the ninety-eight percent among thousands in the abstract. But look at the baselines. A baseline that only looks at openings gets ninety-two point nine percent on the same task.

DEV: Wait. Openings alone get ninety-three?

MAYA: Ninety-three. That's why the more meaningful number skips the first fifteen moves. There, the opening baseline drops to about twenty-four percent and their model gets eighty-six percent among nearly three thousand people it never trained on.

DEV: How many games do you need?

MAYA: They plot it rather than tabulate it, but they say accuracy starts to saturate around fifty reference and fifty query games, and is reasonable with as few as ten reference games.

DEV: How does it scale to bigger pools?

MAYA: It degrades but holds up: among about forty-one thousand players, top-one accuracy is fifty-four percent. And it beats the per-player fine-tuning approach, from the KDD paper, which was already out as a preprint in twenty twenty, on its four hundred player task: ninety-five percent versus fifty-five. The two papers use different evaluation settings, though, so I wouldn't compare those numbers directly to the KDD paper's own figures.

DEV: Strong players?

MAYA: Harder. On about four hundred unseen top-ranked players from Lichess and Chess.com, among about two thousand candidates, they get thirty-one percent. That's far above the four percent baseline but far below the amateur results.

DEV: What about the embedding space itself? That's what I care about for clustering.

MAYA: Two findings matter. First, attention is highest on early moves and declines through the game. Second, a t-SNE of top players' game vectors clusters by opening choice as White. Then there's an experiment I think every style-embedding project should repeat. They take one player and split their White games into those that opened with e-four and those that opened with d-four. The two halves' centroids are at cosine distance zero point two seven, which is about the same as the distance between two different players.

DEV: So the same person, playing a different opening, looks like a different person.

MAYA: In that embedding, yes. The space captures style, but it's heavily mixed with context: what kind of position you chose to play. If you cluster those vectors, you may be clustering by opening repertoire rather than by decision-making style.

DEV: So in our game, a queen's embedding might learn which maps they play or who their teammates are, not how they decide.

MAYA: It could, and the opening experiment tells you how to check. Split one queen's games by map, or by which team she was on, fit a vector to each half, and compare the distance between her two halves with the distance between two different queens. If her own halves are as far apart as two strangers, the vector is tracking context. Two more ideas carry over from these papers. One: a tiny per-move gain doesn't mean there's no individual signal, since identification accumulates small biases over many decisions. So alongside the log-loss gain, run a re-identification test: from a handful of held-out games, which queen's vector explains them best, and how does that accuracy grow with the number of games? Two: the papers that do personalize well start from a strong population model and fit only a small per-player piece. You can do the same for a new or rarely seen queen: freeze the network and fit just her vector on her few games. That also tells you whether a minimum of fifty games per queen is more than you need.

DEV: So far it's one network per person, or one encoder for everyone. Is there something in between?

MAYA: That's the third paper, a Microsoft Research preprint from February twenty twenty-five: "Generative Modeling of Individual Behavior at Scale," by Nabil Omi, Lucas Caccia, Anurag Sarkar, Jordan Ash and Siddhartha Sen. As far as I can tell it hasn't appeared at a conference yet. It combines the two previous approaches. Like the first paper it's a generative move-prediction model, but instead of a full network per player, each player gets a small vector.

DEV: How does the vector plug into the network?

MAYA: They use multi-head routing adapters. You add an inventory of low-rank LoRA adapters to the base model and treat them as shared latent skills. Each player has a row in a routing matrix that says how much of each adapter to use in each head. That row is the player's style vector. In chess the base is a Maia-style residual network of fifteen point seven million parameters, with thirty-two rank-sixteen adapters and eight heads. That's two hundred fifty-six routing parameters per player.

DEV: Two hundred fifty-six numbers per person. Close to a per-player embedding, but it routes between adapters instead of being concatenated to the input.

MAYA: Right. The data is Lichess blitz, twenty thirteen to twenty twenty: almost forty-eight thousand players and more than two hundred forty million games.

DEV: How much does the style vector buy?

MAYA: Base model fifty-four point four percent move matching, the style-vector model fifty-nine percent. Per-player accuracy ranges from forty-five to sixty-nine percent. They say this is within one point of fully fine-tuned individual models, at about one percent of the per-player compute. They also say full individual fine-tuning still generally does better.

DEV: And Rocket League?

MAYA: One-versus-one replays, a GPT-two-style transformer base trained on more than eight hundred thousand players, then style vectors for two thousand players with a hundred games each. Move matching goes from fifty-three point one to fifty-six point one percent.

DEV: Same pattern again. A few points of accuracy.

MAYA: And very strong identification. With a hundred query games, they pick the right chess player out of almost forty-eight thousand candidates ninety-four percent of the time. On the four hundred player task from the KDD paper, ninety-nine point eight percent. Rocket League, among two thousand players, about eighty-seven percent.

DEV: With or without openings? The stylometry paper showed openings alone get you to ninety-three.

MAYA: As far as I can tell, with. I found no opening cutoff in their evaluation, and their appendix points to the stylometry result that removing openings lowers accuracy. So these numbers are comparable to the all-moves ninety-eight percent, not to the eighty-six percent after move fifteen.

DEV: What about players the model hasn't seen?

MAYA: That's the routing-only fine-tuning. You freeze everything except a new player's routing vector and fit it to their games. For unseen players in a ten-thousand-player pool, chess identification is eighty-seven point six percent. That's lower than for seen players, and they note it.

DEV: Are the vectors actually meaningful, or just good keys for lookup?

MAYA: They test that in a few ways. Vectors fit on disjoint halves of one player's data are more similar to each other than to other players' vectors. Fitting a vector on two players' games merged together gives roughly the average of their separate vectors. And adding a direction for an engine-measured attribute like king danger shifts that attribute with modest side effects.

DEV: Limitations?

MAYA: The main one for us: they treat each player as one stationary style across openings, opponents and game phases. The data is also unbalanced; some players have only ten to fifty games.

DEV: Last one. What if a player only has a handful of games?

MAYA: That's Maia4All, whose official title is "Learning to Imitate with Less: Efficient Individual Behavior Modeling in Chess," by Zhenwei Tang, Difan Jiao, Eric Xue, McIlroy-Young, Kleinberg, Sen and Anderson, published in Transactions on Machine Learning Research in twenty twenty-six. The claim is individual modeling from about twenty games, versus the roughly five thousand the KDD approach needed to beat base Maia.

DEV: How?

MAYA: Two stages, on top of Maia-2, which already has a player-skill embedding. The first stage, called enrichment, fine-tunes Maia-2 with individual embeddings for a set of prototype players with long histories: a hundred per strength level, across eleven levels. The second stage, democratization, freezes everything shared and optimizes only a new player's embedding. And the new embedding doesn't start from zero. A prototype matching network picks the most similar prototypes and initializes the new player's embedding as a weighted average of theirs.

DEV: Like a learned prior over the embedding space.

MAYA: That's how I think of it. Results at eight hundred positions, which the paper equates to about twenty games: Maia4All with prototype initialization gets fifty-three point two percent accuracy and perplexity about four point three. Maia-2 gets fifty-one point five percent, perplexity about four point five; original Maia, fifty-one point three. With about twenty-five hundred games, they get fifty-three point eight. Directly fine-tuning Maia-2 at low data improves by only about half a point.

DEV: So the gains are small again, about two points, but now from twenty games.

MAYA: Yes. And note the comparison: the KDD approach lost three points at a thousand games, and this one gains about two at twenty. The authors acknowledge that the method depends on having rich prototype players, which a new domain may not have.

DEV: Let's step back. What does all this mean for someone adding a two hundred fifty-six-dimensional identity vector to a policy network?

MAYA: First, a modest gain in next-action accuracy or log-likelihood is about what these papers would predict. In chess, a dedicated per-player network adds about four points over a population model, and compact vectors add two to five. Most of what a person does is explained by the position and their general skill. Identity explains the remainder.

DEV: So a small likelihood gain isn't evidence that identity is irrelevant.

MAYA: No. It may just mean the signal is small per decision and consistent across decisions. And that's what you want for style. So the better test of your embedding isn't only per-action likelihood. Run the stylometry test: hold out games, fit or infer the embedding from some of them, and check whether the remaining games pick out the right player. The KDD paper did exactly that with its per-player models.

DEV: I'd call that necessary but not sufficient. An embedding can identify someone from a few quirky, low-stakes habits, or from context like where they play, without capturing how they make the hard decisions.

MAYA: Agreed. Identification tells you there's stable individual signal. It doesn't tell you the signal is in the decisions you care about. That's why you pair it with the confound checks, and later in the series with looking at which states the players actually disagree on.

DEV: With a confound check.

MAYA: Two. First, do what the NeurIPS paper did with the opening cutoff: remove the most memorized, context-heavy parts and see how much identification survives. Second, do the e-four versus d-four split. Split one player's data by context, fit two vectors, and compare their distance to the distance between different players. If within-player context splits look as far apart as different people, your clusters will be clusters of context.

DEV: And if I see many players with little data?

MAYA: Two lessons. Full per-player fine-tuning overfits at small sample sizes; the KDD paper lost accuracy at a thousand games. What works with little data is freezing the shared model and fitting only a small vector, which is what both the routing-only fine-tuning and Maia4All do, and initializing it from similar players rather than from zero. For clustering, I'd also expect vectors for low-data players to be noisy and pulled toward wherever they were initialized. These papers don't test how stable clusters are, so you'd have to measure that yourself, for example with split-half agreement.

DEV: What don't these papers show?

MAYA: Three things. None show that clusters of these vectors are stable, interpretable styles; the preprint's steering experiments come closest. All of them assume a stationary style: one vector per player, averaged over years of improvement, tilt on losing streaks, and play in time trouble. And the stylometry paper's own data shows context dominating the embedding. And none of them separate style from skill. The strong-player results are much weaker, and identity and rating are entangled throughout. That separation is a topic for a later episode.

DEV: Which brings us to next time.

MAYA: Next time, agent embeddings in multi-agent reinforcement learning. Thanks for listening.

## Sources

- Reid McIlroy-Young, Russell Wang, Siddhartha Sen, Jon Kleinberg, Ashton Anderson. "Learning Models of Individual Behavior in Chess." Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2022). arXiv:2008.10086. https://arxiv.org/abs/2008.10086 (full text read at https://ar5iv.labs.arxiv.org/html/2008.10086)
- Reid McIlroy-Young, Russell Wang, Siddhartha Sen, Jon Kleinberg, Ashton Anderson. "Detecting Individual Decision-Making Style: Exploring Behavioral Stylometry in Chess." Advances in Neural Information Processing Systems 34 (NeurIPS 2021). arXiv:2208.01366. https://nips.cc/virtual/2021/poster/33030 (full text read at https://ar5iv.labs.arxiv.org/html/2208.01366)
- Nabil Omi, Lucas Caccia, Anurag Sarkar, Jordan T. Ash, Siddhartha Sen. "Generative Modeling of Individual Behavior at Scale." arXiv preprint arXiv:2502.14998, February 2025. https://arxiv.org/html/2502.14998v1
- Zhenwei Tang, Difan Jiao, Eric Xue, Reid McIlroy-Young, Jon Kleinberg, Siddhartha Sen, Ashton Anderson. "Learning to Imitate with Less: Efficient Individual Behavior Modeling in Chess" (Maia4All). Transactions on Machine Learning Research (TMLR), 2026. arXiv:2507.21488. https://arxiv.org/html/2507.21488v1 ; venue record: https://mlanthology.org/tmlr/2026/tang2026tmlr-learning
