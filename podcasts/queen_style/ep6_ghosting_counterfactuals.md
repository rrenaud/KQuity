# Episode 6: Ghosting and Counterfactual Players

MAYA: Last episode we ended on the style-versus-role problem in soccer: a player vector often tells you where someone stands on the pitch more than how they decide. Today we take the next step. Once you have a model that conditions on who is playing, you can swap that identity out and ask what someone else would have done in the same moment. The sports literature calls this ghosting.

DEV: That's the thing I actually want to do. If I have a policy conditioned on an identity embedding, the obvious party trick is to swap one player's embedding into another player's game and see what changes. So I want to know whether that's a measurement or a cartoon.

MAYA: It can be either, and the papers are pretty candid about which. Start with Hoang Le, Peter Carr, Yisong Yue and Patrick Lucey, "Data-Driven Ghosting using Deep Imitation Learning," from the MIT Sloan Sports Analytics Conference research paper competition in twenty seventeen. They credit the idea to the Toronto Raptors, who had hand-built software showing what a defender should have done instead of what he did. Le and colleagues learn the ghost from data instead.

DEV: What data?

MAYA: Tracking data from about one hundred games of a professional soccer league, cut into sequences where one team is defending. About seventeen thousand four hundred sequences, roughly three million frames at ten frames per second.

DEV: And the model predicts the defenders' positions?

MAYA: Yes. The action is literally the player's position at the next time step. Each of the ten outfield defensive roles gets an LSTM with two hidden layers of five hundred twelve units. The goalkeeper isn't modeled.

DEV: Roles, not players. How do they decide who is which role? Tracking data gives you twenty-two unordered dots.

MAYA: That's the first real technical problem. Without a fixed ordering the network would have to learn permutation invariance. So they learn ten Gaussian regions of spatial coverage from the data, which look like a four-four-two, and within each possession the Hungarian algorithm assigns each player to the role that best matches where he actually was. A nominal center back can occupy a midfield role for a sequence. The input for each role at each frame stacks per-role blocks of positions, velocities, and distances and angles to the ball, the goal and the modeled player, three hundred ninety-nine dimensions in all. And then the piece that matters for us: an extra input vector giving the team identity.

DEV: So a one-hot team ID, the same pattern as a queen embedding.

MAYA: Same idea, at team level. Training matters too. Teacher-forced regression drifts once the ghost feeds on its own predictions, so they train on rollouts: run the model on its own outputs for k steps, take the loss against the true positions, and grow k up to fifty frames. Then they train all ten roles jointly, so each ghost's prediction updates the state the others see.

DEV: Basically scheduled sampling, with teammates rolled out together.

MAYA: Right. They report an average deviation between ghost and real player of about four meters, versus twenty to thirty meters for naive approaches that ignore error propagation. It's a showcase paper, though, and that figure is stated in the text with no horizon breakdown, so treat it as an order of magnitude.

DEV: Fine. Where does the counterfactual come in?

MAYA: Two places. First, the league-average ghost. For the ten seconds before every open-play shot, they place the ghosts at the defenders' real positions in the first frame only and let them run, while the attackers and the ball replay exactly as they happened. Then an expected goals model scores the shot. Summed over the season, the league-average ghosts concede four hundred seventy-four expected goals, against four hundred ninety-four actual open-play goals.

DEV: Hold on. The attackers and the ball replay exactly as they happened.

MAYA: Yes.

DEV: So if the ghost defender closes a passing lane, the attacker still makes that pass, through the ghost.

MAYA: That's the core limitation, and the authors partly say it themselves. They note that expected goal value doesn't capture the chance that the ghost defense would have stopped the shot from happening at all. More fundamentally, the attackers can't react to the ghosts. It's an open-loop counterfactual: one side changes, the world doesn't.

DEV: And the second use?

MAYA: Team-specific ghosts. They keep the league-average model and change the team identity vector, which they describe as domain adaptation and compare to neural style transfer. Then they rerun all six thousand twenty open-play shots as if each of the twenty teams were defending. The total expected goal value for each team's style correlates with that team's actual goals conceded at sixty-one point eight percent.

DEV: Correlation across twenty teams. That's twenty points.

MAYA: Twenty points, no interval, and the teams are anonymized as A through T. Their showcase is a single Fulham attack on Swansea: the real defense and the league-average ghosts both end near seventy percent goal probability, and the Manchester City identity vector drops it to forty-one point seven. It's an illustration, and the authors do say shot events alone don't show how a defense is organized long before the shot.

DEV: Okay, the ICML paper. Same authors, different order?

MAYA: Le, Yue, Carr and Lucey, "Coordinated Multi-Agent Imitation Learning," ICML twenty seventeen. This is the methods paper behind the role assignment. The framing: you have demonstrations from several coordinating agents, but the coordination, who plays which role, is latent and can change during a sequence. So they learn the role assignment jointly with the policies.

DEV: How, concretely?

MAYA: They alternate. Fix the roles and train the policies on rollouts. Then fix the policies and re-fit a hidden Markov model over role sequences, with mixture-of-Gaussian emissions over position, by stochastic variational inference, plus an entropy penalty so assignments are unambiguous. A matching step turns roles into indices. The soccer data is forty-five games, about one point three million frames, with the same two-layer LSTM and a rollout horizon grown from one to ten steps.

DEV: Results?

MAYA: Imitation loss, in meters, is substantially lower with the learned coordination than without it, and a decentralized policy per role is about as good as a centralized one. The values are only in a figure, so I won't read numbers off a plot. And they say directly that imitation loss isn't a full measure of policy quality, so they lean partly on visual inspection.

DEV: That's honest. And it's the problem we'll have. A ghost that's close in meters isn't necessarily a ghost that makes the right decisions.

MAYA: Now let's go back a year and switch to basketball and statistics. Daniel Cervone, Alex D'Amour, Luke Bornn and Kirk Goldsberry, "A Multiresolution Stochastic Process Model for Predicting Basketball Possession Outcomes," in the Journal of the American Statistical Association, twenty sixteen. This introduced expected possession value, or EPV.

DEV: Expected points by the end of the possession, updated in real time.

MAYA: Right, from NBA tracking in the twenty thirteen to fourteen season. Two levels: microtransitions are continuous movement while one player holds the ball, and macrotransitions are discrete events, four pass options, a shot attempt, or a turnover. EPV is the expectation over futures under those models.

DEV: Where's the player-specific decision model?

MAYA: In the macrotransitions. Each of the four hundred sixty-one ballcarriers has a competing-risks hazard per event type, how quickly he tends to shoot, pass to each teammate, or turn it over, driven by situational covariates and a per-player Gaussian process surface over court location. Movement is per player too: Tony Parker attacks the basket from outside the perimeter, Dwight Howard only inside the paint.

DEV: Four hundred sixty-one players each with spatial surfaces. Most of them don't have the data for that.

MAYA: Hence a hierarchy: a conditional autoregressive prior where a player's neighbors come from a similarity graph built from where players spend time on the court, not from listed position. LeBron James and Steve Novak were both listed as small forwards, which tells you why.

DEV: Is the hierarchy validated?

MAYA: On ten percent held out, by out-of-sample log-likelihood. Adding spatial effects without shrinkage sometimes hurts; the full hierarchical model is best for every event type.

DEV: And the counterfactual player?

MAYA: That's EPV-Added. For each of a player's touches, compare the EPV at the end of the touch with the EPV you'd get if a hypothetical league-average player had received the ball in that exact situation. Build that player by averaging everyone's transition probabilities, swap them in for the real player's row of the transition matrix, and recompute. Sum the differences and divide by games played.

DEV: So it's ghosting for ballcarriers. Replace the player with an average player at the moment of the catch.

MAYA: Yes, and the authors' caveat is the clearest statement of the extrapolation problem I've seen. They write that the league-average baseline is completely hypothetical, and that they heavily extrapolate by imagining that nonexistent player in every situation an actual NBA player faced. They say whether that's valid is a judgment for a basketball expert. They suggest comparing two specific players with similar roles instead, because that minimizes extrapolation.

DEV: And the selection issue?

MAYA: Also there. They say high-EPVA players receive the ball in situations suited to their abilities. And the flip side: DeAndre Jordan didn't attempt a three all season, yet the model needs his shooting from everywhere on the court. That's pure prior.

DEV: So the player picks his situations, and the swap evaluates someone else in situations chosen for the original. That's not a neutral comparison.

MAYA: Right. It answers "what if someone else got this exact moment," not "what if someone else had been on the team," which would change which moments occur.

DEV: Does anyone simulate that second question?

MAYA: Partially. Nathan Sandholtz and Luke Bornn, "Markov Decision Processes with Dynamic Transition Probabilities: An Analysis of Shooting Strategies in Basketball," Annals of Applied Statistics, twenty twenty. Here they change a policy, not an identity, and simulate whole seasons.

DEV: Set it up.

MAYA: Twenty fifteen to sixteen NBA tracking data. The state is the ballcarrier, one of six court regions, and open or contested. The action is shoot or don't; if not, a transition model gives the next state. Policy and transitions depend on the shot clock, in eight three-second slices, and shot propensities get a hierarchical prior pooling across player groups and regions.

DEV: And lineups?

MAYA: That's a big simplifying assumption. Teams use more than five hundred lineups a season, so they assume transitions, rewards and policies don't depend on the lineup. Other players on the floor don't affect them. They merge lineup-specific chains into one team-average chain with a weighting scheme so that expected transition counts match.

DEV: So teammates are fixed by assumption. Okay, what do they alter?

MAYA: They simulate the Cleveland Cavaliers, three hundred seasons per policy, using the real starting states and shot-clock times, with posterior draws so parameter uncertainty propagates. Alteration one: cut contested mid-range shooting by twenty percent while more than ten seconds remain on the shot clock. No practical difference, because only seven point five percent of plays ended in a mid-range shot with that much time left. Alteration two: cut contested mid-range by seventy percent at all times and double three-point shooting. Expected points per shot go from about one point zero three eight to one point zero eight nine, and per play from about zero point nine two three to zero point nine seven three. Those figures are from the arXiv preprint. They also alter passing: when Kyrie Irving almost stops passing to LeBron James, both players' shot counts shift a lot but total production barely moves.

DEV: And the defense just sits there.

MAYA: They say so. The defense isn't an adversarial agent, it's baked into the transition probabilities, so they call the simulator an exploratory tool, not a way to find optimal policies. They discuss defensive response using one observational Raptors example and admit it's confounded. Their conclusion: outcomes under alternate policies are extrapolation, and small perturbations give more credible answers. A footnote adds that passing more to a player assumes he's actually open there, which the model doesn't control.

DEV: Small perturbations. That's a trust-region argument, basically.

MAYA: It is. Now the newest one, which I checked exists: ScoutGPT, from Miru Hong, Sang-Ki Ko and colleagues, "Modeling Matches as Language," on arXiv in March twenty twenty-six and listed as accepted at ECML PKDD twenty twenty-six. An earlier December twenty twenty-five preprint from an overlapping group used the same name.

DEV: That's the closest to our setup.

MAYA: Very close. A decoder-only transformer built on nanoGPT, trained on event data from Korea's K League, twenty twenty-one to twenty-three for training, twenty twenty-four for validation, twenty twenty-five for test. Each episode starts with a fifty-four-token context block of team IDs, roles, player IDs and match state, then ten tokens per event. The loss is next-token cross-entropy plus a head for scoring or conceding within fifteen seconds.

DEV: Player identity is a token in the context.

MAYA: Yes, and they don't train the model to predict player IDs. They also mask role tokens while training the embeddings, to stop the model from leaning on role. That's last episode's style-versus-role problem again. The earlier preprint states the counterfactual plainly: swap only the identity token and keep the rest of the sequence fixed.

DEV: What did they validate?

MAYA: Two things relevant to us. First, retrieval. Take a player's embedding from one season and look for the same player among embeddings from other seasons. Top-one accuracy is nine point two percent. Without role masking it's eight point four eight. And an embedding built from plain statistics gets eight point nine eight.

DEV: So the learned embedding beats a stats vector by about a fifth of a point at top one.

MAYA: About that, with no error bars, and the paper doesn't say how many candidates there were. Top ten is about thirty-one percent against about thirty point three. The honest reading is that the embedding carries roughly as much identity as a stats summary, not much more.

DEV: That fits what we're seeing. Identity helps, a bit. And the transfers?

MAYA: They take forty players who changed clubs for the twenty twenty-five season, the forty with the most minutes after the move, put them into their new team's context, and simulate with Monte Carlo sampling. The target is each player's summed episode VAEP after the transfer. The baseline is a naive projection: last season's VAEP scaled for playing time. Mean absolute error is one point two five for the simulation versus one point eight four for the naive projection.

DEV: Forty players, one baseline, one season.

MAYA: One league, no uncertainty, no significance test, and a baseline that ignores the new team entirely. Encouraging, not established. The paper also doesn't fully spell out the substitution and rollout details.

DEV: Let me try to pull it together. What does a counterfactual swap actually estimate?

MAYA: Three things go wrong, and every paper today hits at least one. First, selection. Players choose their situations. EPVA swaps someone into situations the original player chose, and the authors say so. If my queen only dives when the board is favorable, her action distribution under her own states looks great; someone else in those states is being judged on terrain they'd never have walked into.

DEV: Second, the world doesn't react.

MAYA: Ghosting replays attackers exactly. Sandholtz and Bornn freeze the defense and the lineup. ScoutGPT conditions on a fixed context. In every case you change one agent and hold everyone else to their recorded behavior, or to a model of everyone fit on data where the original player was present. Teammates who would adjust to a new player don't.

DEV: And in an autoregressive model you can partly fix that by rolling everyone forward, but then everyone else's policy is still trained on the factual distribution.

MAYA: Right. And third, extrapolation. If player B never visited a region of state space, the model's answer for B there is whatever the prior or the shared weights say. DeAndre Jordan's three-point shooting is the textbook case. With a learned embedding, it's whatever the network does for an embedding it never saw paired with that state.

DEV: So for my case, swapping queen B's embedding into queen A's game is fine as a probe of what the model learned about B. As a claim about what B would really have done, I'd only trust it in states where B has lots of data, and for small changes.

MAYA: That's where the papers converge. Cervone and colleagues suggest comparing similar players; Sandholtz and Bornn favor small perturbations. Practically: measure state-coverage overlap between the two players before trusting a swap, report it with the result, and prefer per-state action distributions over rolled-out outcomes, because a rollout stacks every frozen-world assumption.

DEV: And validation looks like ScoutGPT's transfer test, except with a baseline that isn't a straw man.

MAYA: Ideally, yes: some natural experiment where a player actually changes context, with a baseline that knows about the new context. Next episode we take the question underneath all this head on: when a player's actions differ, is that style, preference, or skill, and can you actually separate them?

DEV: Looking forward to it.

## Sources

- Hoang M. Le, Peter Carr, Yisong Yue, Patrick Lucey. "Data-Driven Ghosting using Deep Imitation Learning." MIT Sloan Sports Analytics Conference, Research Papers Competition, 2017. https://authors.library.caltech.edu/records/74xh3-ysx85
- Hoang M. Le, Yisong Yue, Peter Carr, Patrick Lucey. "Coordinated Multi-Agent Imitation Learning." Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70:1995–2003, 2017. https://arxiv.org/abs/1703.03121
- Daniel Cervone, Alexander D'Amour, Luke Bornn, Kirk Goldsberry. "A Multiresolution Stochastic Process Model for Predicting Basketball Possession Outcomes." Journal of the American Statistical Association 111(514), 2016. https://arxiv.org/abs/1408.0777
- Nathan Sandholtz, Luke Bornn. "Markov Decision Processes with Dynamic Transition Probabilities: An Analysis of Shooting Strategies in Basketball." Annals of Applied Statistics 14(3):1122–1145, 2020. doi:10.1214/20-AOAS1348. Preprint (numbers quoted from it): https://arxiv.org/abs/1812.05170
- Miru Hong, Minho Lee, Geonhee Jo, Hyeokje Cho, Hyunsung Kim, Pascal Bauer, Sang-Ki Ko. "Modeling Matches as Language: A Generative Transformer Approach for Counterfactual Player Valuation in Football." arXiv:2603.15212, 2026 (accepted at ECML PKDD 2026, Applied Data Science Track). https://arxiv.org/abs/2603.15212 (full text: https://arxiv.org/html/2603.15212)
- Miru Hong, Minho Lee, Geonhee Jo, Jae-Hee So, Pascal Bauer, Sang-Ki Ko. "ScoutGPT: Capturing Player Impact from Team Action Sequences Using GPT-Based Framework." arXiv:2512.17266, 2025. https://arxiv.org/html/2512.17266v1
