# Episode 1: Maia: modeling the human move, not the best move

MAYA: Welcome to the first episode of our series on modeling how individual players decide. Today is the foundation: Maia, a chess model trained to predict the move a human will actually play, not the move that wins.

DEV: Before anything else I want the pitch. Chess engines are superhuman. Why would I want a model that plays worse on purpose?

MAYA: The paper frames it as an alignment question. It's by Reid McIlroy-Young, Siddhartha Sen, Jon Kleinberg and Ashton Anderson, published at KDD in twenty twenty, and the title is "Aligning Superhuman AI with Human Behavior: Chess as a Model System." Their argument is that if a system is going to teach people or work alongside them, matching human performance in aggregate isn't enough. Two systems can have the same accuracy and still make completely different decisions on the cases where they disagree. So they want to match humans one decision at a time. In chess terms, the question changes from "what move should be played" to "what move will a human at this skill level play."

DEV: And the obvious baseline is to weaken an engine. Limit search depth, and you get a bot that plays like a twelve hundred.

MAYA: That's exactly what they test first, and it's what online platforms actually do. They call it the attenuation problem.

DEV: Test setup first. What counts as a human move?

MAYA: Games from Lichess, the free open-source chess site, binned by rating in hundred-point bins, keeping only games where both players fall in the same bin. Nine test sets, eleven hundred through nineteen hundred, ten thousand games each. They drop bullet and hyperbullet, the first ten ply to skip memorized openings, and any move made with under thirty seconds left. That leaves roughly half a million positions per test set. The task is plain top-one classification: did you predict the move that was played?

DEV: And Stockfish?

MAYA: Depth-limited Stockfish matches human moves thirty-three to forty-one percent of the time. The interesting part is the shape of the curve. Every Stockfish version gets more accurate as the humans get stronger. Depth fifteen matches nineteen hundred players five points more often than it matches eleven hundred players. So even shallow Stockfish isn't playing like weak humans; it's just playing worse in its own way. Depths eleven, thirteen and fifteen are nearly identical at predicting humans even though they differ a lot in playing strength. In the authors' words, Stockfish gets stronger or weaker largely orthogonally to how humans get stronger or weaker.

DEV: That's a nice result. Weakening a model doesn't make it more human. What about Leela, the AlphaZero reimplementation? People said AlphaZero played in a human style.

MAYA: They took eight Leela versions of varying strength. The strongest top out at forty-six percent, better than any Stockfish, but the curves are basically flat across rating. One mid-strength version matches about forty percent of moves whether the humans are rated eleven hundred or nineteen hundred. Stopping training early doesn't target a skill level either.

DEV: OK, so what is Maia concretely?

MAYA: It reuses the Leela neural network architecture with three changes. First, it's trained on human games, not self-play. The policy head's target is the move the human actually made, with a cross-entropy loss. There's also a value head that predicts the game outcome, trained with mean squared error, and the two losses are weighted equally. Second, and they stress this, there's no tree search at test time. You give the network the position, it outputs a distribution over legal moves, and you take the argmax. Third, the input includes the previous twelve ply, six moves for each side, as well as the current board.

DEV: How big is it?

MAYA: Small by today's standards. Six residual blocks with sixty-four channels. They say a much bigger network, twenty-four blocks with three hundred twenty filters, gave a small boost at a big compute cost. They train one separate model per rating bin, nine models, each on twelve million games, with validation sets of a hundred and twenty thousand. They point out that twelve million games is enough for Leela to go from random play to superhuman, so this is a lot of data for one network.

DEV: And the results?

MAYA: Two headline findings. First, accuracy. Maia's worst number, the nineteen-hundred model predicting eleven-hundred players, is forty-six percent, equal to the best any Stockfish or Leela version achieved anywhere. Its best is just over fifty-two percent, and across the trained range every Maia model beats every Leela and Stockfish model. Second, and this was the point, the curves are unimodal. Each model peaks near its training rating and falls off on both sides. Not exactly at it, though: Maia eleven hundred peaks on the twelve hundred test set at fifty point eight percent, and the paper notes models usually peak one bin above where they were trained.

DEV: Let me push on the no-search decision. That's a strong claim. Search is where engines get their strength.

MAYA: They ran an ablation: base Maia against a version that does ten rollouts of Monte Carlo tree search. Skipping search was worth five to ten percentage points, and adding the move history was worth about three. They describe the raw policy as asking what the representation sees as the most natural move for a human. One caveat: the Maia-2 paper notes that later work got search to help with proper regularization, so "search hurts" is about naive search, not a law.

DEV: Fine. Now the thing I always worry about with behavior cloning: is it just memorizing? Lichess has an enormous number of games.

MAYA: That's where the setup of chess helps. The paper notes that decision instances are mostly unique: a chess position usually occurs once and never again. They don't give a fraction for how many repeat, so I won't make one up. But there's a telling detail in their second task. When they restricted the data to positions that occur more than ten times, they got about one point oh six million training boards, and the supplement says the middle game basically vanishes from that set. Repeated positions come almost entirely from openings and endgames. They don't measure exact overlap between training and test positions, so I won't claim the model never sees a test position. But exact-position memorization is unlikely to explain most of the performance, especially in middlegames. The model has to generalize heavily from related positions.

DEV: Which is the regime anyone modeling a real-time game is in. You never see the same state twice.

MAYA: Right. And it's why the population model matters. You learn shared structure from millions of people, and only then can you hope to say anything about one person.

DEV: Next: what is move-matching accuracy actually measuring? Fifty-two percent sounds low, but I don't know the ceiling.

MAYA: Nobody knows it exactly, and the papers are clear about that. The Maia-2 authors write that the ceiling is far below one hundred percent because human decisions are random and diverse; even the same player won't always make the same move in the same position. So top-one accuracy has an unknown ceiling well under one hundred percent, and that makes the absolute number hard to read.

DEV: And it's also not uniform over positions, I assume.

MAYA: They break it down two ways. By position complexity, the win-probability gap between the best and second-best moves according to Stockfish: when only one move is good, like an obvious recapture, every model is more accurate, but Maia's lead over Leela stays about constant, so it isn't just winning on easy moves. And by the quality of the move played: accuracy drops as moves get worse, but Maia is almost always ahead of Leela, including on blunders.

DEV: So it's better at predicting mistakes, too. But accuracy still mostly rewards getting the common, obvious moves right. It says nothing about whether the probabilities are calibrated, and nothing about whether the model's second and third choices are sensible.

MAYA: That's a fair criticism of the first paper. It reports top-one accuracy. Maia-2 adds perplexity, which fixes one part of it: perplexity is exponentiated log loss, so it scores the whole predictive distribution by how much probability lands on the move the human actually played, even when that move isn't the model's top pick. But it still isn't a calibration test. It doesn't tell you that moves given thirty percent happen thirty percent of the time. For that you'd want reliability curves or some explicit multiclass calibration analysis, and neither paper reports one for move predictions.

DEV: Another thing that bothers me. They show the nine Maia models are each tuned to a rating. Do they actually behave differently, or are they mostly the same model?

MAYA: They measured how often each pair of models predicts the same move. Maia models agree with each other between sixty-five and seventy-nine percent of the time, higher than any Maia model agrees with any Stockfish or Leela model. The authors describe Maia as occupying its own subspace of moves.

DEV: That's important for anyone doing per-player work. If nine models trained on separate rating bands agree up to seventy-nine percent of the time, the conditioning variable is only moving a minority of decisions.

MAYA: Careful, though. Maia conditions on rating populations, not on individuals. High agreement between an eleven-hundred model and a nineteen-hundred model doesn't tell you how much a specific person's identity moves their decisions; two people at the same rating could differ more than two rating bands do. What it does tell us is not to be surprised by a large shared base, which is roughly what our listener is seeing so far with per-queen embeddings in Killer Queen. Whether individual identity only shifts a minority of decisions is the next question, and the next episode has evidence that a lot of individual signal is there.

DEV: The paper also had a blunder task, right?

MAYA: Right. A blunder is a move that lowers the player's win probability by ten percentage points or more. They used games with Stockfish annotations, tested on October twenty nineteen, on a balanced test set of nine million blunders and nine million non-blunders. Two versions: board only, or board plus what a live observer could see, like both ratings, clock time left, and the engine score.

DEV: With a balanced test set, fifty percent is chance. Numbers?

MAYA: Random forest: fifty-six point four percent on board only, sixty-three with metadata. A residual CNN based on AlphaZero: sixty-seven point seven and seventy-one point seven, with the metadata fed in as extra board channels.

DEV: So about seventy-two percent on a balanced binary task. That's real but modest. Could you just use the move model's probabilities to predict blunders?

MAYA: They tried. The supplement says using the move prediction models for blunder prediction did much worse than the specialized models. That's worth remembering: a good policy model isn't automatically a good error model. There's also a collective version on those repeated positions, predicting whether more than ten percent of the people who faced a position blundered, where the best network reaches seventy-six point nine percent. But again, that set is mostly openings and endgames.

DEV: Let's move to Maia-2. What was wrong with nine separate models?

MAYA: The Maia-2 paper is by Zhenwei Tang, Difan Jiao, Reid McIlroy-Young, Jon Kleinberg, Siddhartha Sen and Ashton Anderson, at NeurIPS twenty twenty-four. Their main complaint is coherence. Separate models make independent predictions, so as you move up the rating ladder Maia might say players handle a position correctly, then badly at the next level, then correctly again. In their words, people don't improve along volatile paths, they steadily get better. If you want a teaching tool that shows how someone gets better, that volatility is a problem.

DEV: Do we know that? Or are they about to put a smoothness prior into the architecture and then congratulate it for being smooth?

MAYA: Mostly the latter, honestly. They present it as an intuition about how chess players improve, not as something measured from players' rating histories. They'll show Maia-2 is much smoother than Maia-1. They don't independently establish how smooth the right answer is.

DEV: Noted. So one model, with skill as an input. How does skill go in?

MAYA: As categorical embeddings, not a raw number. They argue behavior isn't linear in rating, so each skill level gets a learned vector. And there are two: one for the player to move and one for the opponent. Maia-1 ignored the opponent entirely and only used games between same-rated players.

DEV: And the architecture?

MAYA: A ResNet tower encodes the current board into a stack of feature maps. Then comes the new part, skill-aware attention with channel-wise patching. Instead of cutting the board into spatial patches like a vision transformer, each channel of the ResNet output is flattened and projected into a token. The idea is that channels are learned concepts. Then they run multi-head self-attention over those channel tokens, but the skill embeddings are concatenated into the queries. So skill decides which concepts the model attends to. They stack several of these blocks.

DEV: Why only the queries?

MAYA: Their reasoning is that queries control where attention goes, so a skill-conditioned query lets the model weight different board features for different players. That's a design argument. They did ablate removing skill-aware attention altogether, but I don't think they compare injecting skill in the keys or values instead.

DEV: What else changed?

MAYA: Three things. First, they dropped the move history and use only the current board, arguing chess is Markov and history effects are anecdotally small, though Maia-1 had found history worth about three points. Second, an auxiliary head predicts the legal moves and details of the human's move: which piece moved, what it captured, the squares, and whether it gives check. Third, the data. Lichess rapid games from January twenty thirteen through November twenty twenty-three, leaving out December twenty nineteen because that's the original Maia test month. Games between mismatched ratings are oversampled. After filtering that's one hundred sixty-nine million games and nine point one billion positions.

DEV: That's a much larger dataset. How do they separate architecture gains from data gains?

MAYA: Good question, and they handle it. They train a second Maia-2 with identical architecture but only the data Maia-1 had. Averaged over skill groups on the original Maia test set, Maia-2 reaches about fifty-three point two five percent top-one accuracy, against fifty-one point four for the best Maia-1 model, Maia fifteen hundred. That's the "almost two points" they emphasize. The data-matched version lands in between, and from that they estimate seventy-three percent of the gain is architecture and twenty-seven percent is extra data.

DEV: That sounds more causal than it is, though. Is the data-matched model really seeing the same games?

MAYA: Same source dataset, not the same training sample. Maia-1 threw away games between mismatched ratings, and a unified model can use them. The authors say themselves that the subset model can leverage a significantly larger portion of that data. So treat seventy-three twenty-seven as a rough attribution, not a controlled architecture-only comparison.

DEV: Two points. Is that a lot?

MAYA: Their argument is that Maia-1 over Leela was only about six points, so two more is substantial given the ceiling. Perplexity is a more convincing number to me. On their grounded test set, average perplexity drops from four point six seven for Maia nineteen hundred to four point oh seven for Maia-2. And Maia-2 does it with one model of twenty-three point three million parameters, against ninety-two million across the nine Maia-1 models.

DEV: And coherence? That was the whole motivation.

MAYA: They define a position as treated "monotonically" if the probability the model gives to the correct move rises steadily as you increase the skill input. And "correct" here means the objectively better move, not the move a human played. Their transitional version is a model that predicts a suboptimal move for lower skills and then switches to the optimal move from some skill level upward. Maia-1 is monotonic on about one percent of positions. Maia-2 on twenty-seven percent. They're explicit that coherence is encouraged by the architecture, not enforced as a constraint.

DEV: So coherence quietly mixes two goals. Predict what humans do, but also assume more skill should move the policy steadily toward optimal play.

MAYA: Exactly. For a teaching tool that's a reasonable assumption. For a pure model of human behavior, it's an extra assumption the data has to earn.

DEV: And the opponent embedding. Does it do anything?

MAYA: They measured how often the predicted move changes as you vary each input on the same positions. Changing your own skill against a fixed opponent changes the decision up to twenty-two percent of the time. Changing the opponent's skill changes it up to six percent. So the model learned that your own skill matters much more, but the opponent isn't irrelevant.

DEV: Any evidence of what the skill attention is actually doing?

MAYA: Linear probes. After the skill-aware attention, skill-dependent concepts like Stockfish's overall board evaluation become more decodable at higher skill input, while rule-level concepts, like whether you can capture the opponent's queen, barely respond.

DEV: Let me list what neither paper shows, because I think that's the setup for the rest of the series.

MAYA: Go ahead.

DEV: One, the only conditioning variable is rating, which is one-dimensional. Two people at fifteen hundred can play very differently, and none of this captures that. Two, everything is top-one accuracy or perplexity on held-out positions; there's no test of whether the model's mistakes are the same kind of mistakes a given person makes. Three, as we said, the coherence metrics assume skill should move predictions smoothly toward the best move, which is a modeling preference as much as a finding. Four, top players are lumped into one bucket.

MAYA: The Maia-2 authors list the last one themselves. And the first one is in the original Maia conclusion: they rely on the one-dimensional rating scale, and better models might start to separate players with the same rating. Maia-2's related work notes that Maia models have since been fine-tuned to predict individual players, and that a behavioral stylometry model can identify players from their moves. Those are our next episodes.

DEV: Before the takeaways, make it concrete for the queen model. Shared GRU, a small learned vector per queen. What would you change after reading these two papers?

MAYA: Four things. First, condition on skill explicitly, the way Maia-2 does. Our listener has TrueSkill-style ratings for players. If rating isn't an input, the per-queen vector has to absorb skill along with style, and the clusters will partly be a rating ladder. Feed in the queen's rating as a bucketed, learned embedding, like Maia-2's skill levels, and let the identity vector model what's left over.

DEV: And the opponent?

MAYA: That's the second. Maia-2's opponent embedding changed the predicted move up to six percent of the time. In Killer Queen the opposing queen is the most direct opponent, so give the model her rating, or her identity. Otherwise a queen who usually faces strong queens looks cautious when she's really just reacting.

DEV: Third?

MAYA: Evaluation. Report log loss, and add a reliability check per action type, since neither paper gives you calibration for free. And break the identity gain down by how much the situation matters, the way Maia broke accuracy down by the gap between the best and second-best move. The win-probability model gives you a natural analog: how much the predicted win probability depends on what the queen does next. If identity only helps on near-forced decisions, that's a different story from helping on the pivotal ones.

DEV: And fourth?

MAYA: The blunder result. A good policy model was a poor blunder detector. If the goal is to find a queen's costly habits, plan on a separate head or analysis for that, rather than assuming it falls out of the action probabilities.

DEV: What about Maia-2 dropping the move history?

MAYA: I wouldn't copy that. Chess positions are nearly Markov and Maia-1 still found history worth about three points. A Killer Queen state summary leaves out a lot, like where everyone is on screen, so the recurrence is doing real work. Keep it.

DEV: So the takeaway for a practitioner?

MAYA: Three things. First, if you want human behavior, train on human behavior; a weakened optimizer doesn't get you there. Second, the population model is the asset. It learns the shared structure that generalizes to unseen states, and conditioning, on rating or identity, adjusts it. How big that adjustment is for individuals is an open question that Maia alone can't answer. Third, read the metric carefully. Top-one accuracy has an unknown ceiling, so add likelihood measures, check calibration separately, and look at where in the state space the conditioning actually changes the decision.

DEV: Next time we go from "players at fifteen hundred" to "this specific player."

MAYA: See you then.

## Sources

- Reid McIlroy-Young, Siddhartha Sen, Jon Kleinberg, Ashton Anderson. "Aligning Superhuman AI with Human Behavior: Chess as a Model System." Proceedings of the 26th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '20), 2020. DOI 10.1145/3394486.3403219. arXiv:2006.01855. https://arxiv.org/abs/2006.01855 (full text read at https://arxiv.org/html/2006.01855v3)
- Zhenwei Tang, Difan Jiao, Reid McIlroy-Young, Jon Kleinberg, Siddhartha Sen, Ashton Anderson. "Maia-2: A Unified Model for Human-AI Alignment in Chess." Advances in Neural Information Processing Systems 37 (NeurIPS 2024). arXiv:2409.20553. https://arxiv.org/abs/2409.20553 (full text read at https://arxiv.org/html/2409.20553v2)
