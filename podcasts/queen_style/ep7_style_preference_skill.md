# Episode 7: Style, preferences and skill: three different questions

MAYA: Welcome back. So far this series has mostly been about one object: a policy. Pi of a given s. What does this player do in this situation. Today I want to argue that when people say they want to understand a player's style, they are often asking three different questions at once, and the literature answers them with three different tools.

DEV: Okay, lay out the three.

MAYA: First, behavior. Pi sub i of a given s, the distribution over actions for player i in state s. That's what an imitation model or a per-player embedding learns. Second, preference. Why does the player do that? The formal version is a reward function, R sub i of s and a, and the tool for recovering it from behavior is inverse reinforcement learning. Third, skill, or decision quality. How much does a habitual choice cost? If you have a value function, you can write it as Q of s and the best action, minus Q of s and the action the player actually took. A regret per decision.

DEV: And the claim is that these come apart.

MAYA: They come apart all the time. Two players can have very different policies and be equally good. One player always plays aggressively, another always plays safe, and if the game is balanced so that both lines are worth about the same, their regret is near zero for both. A policy embedding will put them far apart. A skill rating will put them in the same place. Neither model is wrong. They're answering different questions.

DEV: So if I train an embedding per player and cluster it, what am I clustering?

MAYA: Behavior, and only behavior. If skill shows up in your clusters, it's because skilled and unskilled players act differently, not because the model was asked about skill. Let's start at the coarsest end: skill measured purely from outcomes.

DEV: TrueSkill.

MAYA: Right. Herbrich, Minka and Graepel at Microsoft Research Cambridge, published at NIPS, the conference now called NeurIPS, in two thousand six. The abstract frames it as a Bayesian generalisation of Elo. Each player has a Gaussian belief over their skill, a mean and a variance. In a given game, a player's performance is drawn from a Gaussian centered on their skill with a fixed performance variance. A team's performance is the sum of its members' performances. The order of team performances generates the match result, and a draw happens when two teams' performances are within a draw margin.

DEV: And inference?

MAYA: Approximate message passing on a factor graph, which gives each player an updated Gaussian whose variance shrinks as evidence accumulates. They evaluated on game outcomes from the Halo 2 beta, in four modes: free for all, four versus four "Small Teams", one versus one, and eight versus eight. On raw prediction error the two systems are close, for example about thirty two percent for Elo versus thirty one for TrueSkill in free for all. TrueSkill's clear wins come on the games each system judges to be the tightest matches.

DEV: Here's the part I care about. Where does it break?

MAYA: There's a nice honest sentence in the paper. On their match quality test, TrueSkill beats Elo for free for all and head to head, but fails in Small Teams. Their explanation is that most Small Teams games were capture the flag, which violates the additive team performance model.

DEV: That's interesting, because additivity is exactly the assumption that ignores roles.

MAYA: Exactly. In TrueSkill, a player is one scalar, and a team is a sum of scalars. No notion that the team needs a flag carrier and a defender. It compresses everything into "how much does having you raise the expected outcome", and says nothing about policy. Which makes ratings most useful here as a skill axis you hold fixed while you look at style.

DEV: But it only sees who was on which team and who won. How does it untangle a great player stuck with weak teammates?

MAYA: By accumulating across many games with different teammates. The sports version of that problem has its own classic answer, adjusted plus minus. I'll use Joe Sill's paper from the MIT Sloan Sports Analytics Conference in two thousand ten, "Improved NBA Adjusted Plus Minus Using Regularization and Out of Sample Testing".

DEV: Plus minus being points scored minus points allowed while you're on the floor.

MAYA: Right, and the problem with raw plus minus is it doesn't account for who you played with and against. Adjusted plus minus fixes that with a regression. Each data point is a game snippet with no substitutions, a stint. The target is the difference in offensive efficiency between home and road teams over that stint. The design vector has a plus one for each home player on the court, a minus one for each road player, and a constant for home court advantage. Rows are weighted by the number of possessions. The fitted coefficients are player ratings, roughly the effect on margin of replacing an average player.

DEV: And it's terribly collinear, because players on the same team share the floor.

MAYA: That's the usual complaint. Sill argues the more general problem is overfitting: one parameter per player, very noisy data. His fix is ridge regression, which has a Bayesian reading as an independent Gaussian prior on each player's rating. And he tunes everything by out of sample prediction, holding out the March and April games of the two thousand eight to nine season, roughly what a team knows at the trade deadline.

DEV: Numbers?

MAYA: The metric is root mean squared error of predicted game margin. Predicting the mean home margin gives twelve point five eight. Plain regression on one season gets twelve point seven six, worse than that trivial baseline. Ridge with three seasons gets eleven point four seven, an R squared of point one six nine, versus point zero eight eight for plain regression on the same three seasons. That's the "nearly doubles its accuracy" in the abstract. The best penalty corresponds to a prior standard deviation of around three points per game.

DEV: So the lesson for me is about evaluation, not about hockey or basketball.

MAYA: Two lessons. One, if you fit a per player parameter, you need a prior that shrinks low data players toward average, and you choose its strength by held out prediction. That transfers directly to a learned identity embedding. Two, and this is the limit: regularized plus minus still only sees outcomes. It separates you from your teammates, but it can't tell you whether you are valuable because of what you choose to do or because of how well you execute. Which brings us to the value function papers.

DEV: The hockey ones.

MAYA: Yes, from Oliver Schulte's group at Simon Fraser. First, Guiliang Liu and Oliver Schulte, "Deep Reinforcement Learning in Ice Hockey for Context-Aware Player Evaluation", IJCAI two thousand eighteen. The data is play by play from the twenty fifteen to sixteen NHL season, from the company SPORTLOGiQ. About three point three eight million events, eleven hundred forty games, over two thousand players.

DEV: What's the state?

MAYA: Each event gives about ten features: puck location and velocity, time remaining, score differential, manpower, angle to goal and so on, plus thirteen action types like shot, pass, block. The state is the history, handled by an LSTM that looks back to the start of the current possession, capped at ten steps.

DEV: And the target?

MAYA: Next goal. The reward is which team scores next: home, away, or neither before the game ends. The network has three outputs, and they train it with Sarsa, on policy temporal difference learning. So the Q value is the probability that a team scores the next goal, given this state and action, and given how NHL teams actually play from here.

DEV: Hold that thought. How do they get from Q to a player?

MAYA: The Goal Impact Metric, GIM. The impact of an action is the change in Q, the current state action value minus the previous one. They describe it as the difference between successive points on a Q value ticker. A player's GIM is the sum of the impacts of all the actions that player performed.

DEV: So it's a difference over time, not a comparison against the other actions available.

MAYA: Correct, and that matters for our framing. It's credit for moving the needle, not regret relative to the best alternative. There's no ground truth for player value, so they correlate season GIM with standard stats: point nine three zero with points, versus about point two four for raw plus minus. Correlation with the next season's salary was point six six six, the best among the metrics they compared.

DEV: Okay, now my thought. On policy Sarsa means the Q function estimates scoring probability under the average NHL continuation. If I make a pass that only works when the receiver is elite, the Q function scores it as if an average player receives it.

MAYA: That's the core critique, and it applies to any value model fit on population data, including yours. The paper says it's solving an on policy prediction problem, but it doesn't discuss this particular bias, so that's our inference, not their claim. Also, the state has no player identity at all. Who you are enters only when actions are summed into GIM.

DEV: So "decision quality" from a population value function really means "how good was this choice if an average player took over from here".

MAYA: Yes. Which is a defensible definition, but it's a specific one. Let me make it concrete. Say a player habitually takes a risky line. Under the population continuation, the follow up usually fails, so the Q value of that action is low and the player looks like they're making bad decisions. But this player is also the one executing the follow up, and they execute it well. Under their own continuation policy, the action is fine. The regret depends on whose Q you plug in.

DEV: Q under the population policy versus Q under pi sub i.

MAYA: Right. And there's the confound we promised in the episode description, choice versus ability. If a player never attempts some play, there are two stories. Preference: they could do it, but they value something else. Or ability: they know they can't execute it, so not attempting it is the correct choice for them. Behavior alone can't distinguish those. Both produce the same pi sub i.

DEV: Does inverse RL help with that? It's supposed to recover the why.

MAYA: That's the second paper. Yudong Luo, Oliver Schulte and Pascal Poupart, "Inverse Reinforcement Learning for Team Sports: Valuing Actions and Players", IJCAI twenty twenty. Their motivation is different from ours but related. Goals are so sparse that Q functions learned from goals are flat across contexts, and actions close to goals get most of the credit, so rankings are biased toward offensive players.

DEV: So they want a denser reward.

MAYA: Yes. They treat professional play as expert demonstrations and learn an implicit reward. Data is about four and a half million events from the twenty eighteen to nineteen NHL season. The state is much coarser than in the deep model: goal difference, manpower, period, team, and one of six rink regions.

DEV: Hockey is two teams. How do they run single agent IRL?

MAYA: Alternation. Estimate team B's policy from data, fold it into the environment, and team A faces an ordinary MDP. Learn A's reward with maximum entropy IRL, with the reward linear in state features. Then swap roles. They prove that for a fixed opponent policy, a team's value in this single agent MDP equals its value in the Markov game.

DEV: You said domain knowledge.

MAYA: Plain max ent IRL didn't learn that goals matter, because they're rare. So they pretrain the reward toward a rule reward, one for scoring, and add a maximum mean discrepancy regularizer pulling the learned reward toward it. They call it IRL dash DK. The learned reward is much denser: standard deviation point one two eight, versus point zero three eight for the goal reward. To check it, they solve the MDP under each reward and ask how well the resulting policies explain real trajectories. Negative log likelihood is one hundred eighty five for the goal only reward, fifty three point nine for plain IRL, forty nine point five for IRL dash DK.

DEV: And the player ranking?

MAYA: Here's the bit I like for our framing. Their action impact is Q of s and a minus V of s, under the policy that's optimal for the learned reward. In their words, how much an action improves over the average action. That's an advantage. A player's score is the sum of impacts over their actions. For forwards, correlation with points is point nine zero eight, versus point eight one eight for GIM on the same season. And the position mix changes: their top fifty includes thirty two defencemen, whereas GIM's top fifty is all but one forwards.

DEV: So it fixes the offensive bias. But does it tell me anything about an individual player's preferences?

MAYA: No, and this is the most important limitation for us. The reward is learned per team, home versus away, from all the data. One reward for everyone. Player identity enters only when you sum impacts. The authors list learning rewards for individual teams and players as future work. So it's IRL used to densify the value signal, not to recover R sub i.

DEV: So nobody here actually estimates a per player reward.

MAYA: Not in these papers. And even if you tried, I'd expect the choice versus ability confound to come right back. IRL assumes the demonstrator acts near optimally under their own reward, with shared dynamics. If a player avoids a play because their personal success rate on it is low, per player IRL would explain that as disliking the outcome, putting an ability fact into the reward. Separating them needs player specific dynamics, like execution success rates. That's my reasoning, not a result from these papers.

DEV: Let me try to turn this into a recipe. I have a policy model with an identity embedding, a win probability model, and ratings.

MAYA: Go.

DEV: Behavior is the embedding, and its clusters describe what players do. Skill from outcomes is the rating. Decision quality I'd compute as Q of s and the best action minus Q of s and the player's action, using the win probability model on the next states.

MAYA: Good, with two caveats. One, your win probability model is fit on everyone's games, so it encodes average continuation, the same issue as on policy Sarsa. A queen who takes an unusual line and then executes it well might score as a habitual mistake maker. Two, you need Q of s and actions not taken, which means rolling forward counterfactual actions, and that's the ghosting problem from the earlier episode, with all its extrapolation risk.

DEV: Is there a way to check whether the bias is real for a particular player?

MAYA: Compare the player's realized win probability after a flagged choice with what the population model predicted. If their flagged mistakes are systematically followed by better outcomes than expected, their continuation is better than average and the regret is partly an artifact. Conditioning the value model on identity or rating fixes that, but mixes skill back into the value function, so decide which question you're answering.

DEV: And the slightly sobering one: our identity embedding only helped modestly.

MAYA: Which fits this framing. The next action is mostly determined by the state, and style may live in rare, high leverage decisions that barely move average log likelihood. So also ask whether the clusters predict something else: rating, average regret, or neither. If clusters line up with rating, you've found skill wearing a style costume. If they're independent of rating and regret, that's the interesting case, genuine style. Two queens who play completely differently and win at the same rate.

DEV: Which is exactly the "different policy, equally good" case from the opening.

MAYA: Right. Pi says what. A reward, if you can ever identify it per player, says why. Regret against a value model says how much it costs, but only relative to whose continuation you assume. And outcome ratings like TrueSkill or regularized plus minus say how much you help, without saying how. Keep the four separate in your plots and you'll avoid most of the confusion in this literature.

DEV: Next time?

MAYA: Next time, the last piece. If we have policies for two players, how do we actually measure the distance between them, and what does that distance mean when the states they visit are different.

DEV: See you then.

## Sources

- Herbrich, R., Minka, T., & Graepel, T. (2007). TrueSkill™: A Bayesian Skill Rating System. In *Advances in Neural Information Processing Systems 19* (NIPS 2006), pp. 569–576. MIT Press. https://papers.nips.cc/paper_files/paper/2006/file/f44ee263952e65b3610b8ba51229d1f9-Paper.pdf
- Sill, J. (2010). Improved NBA Adjusted +/- Using Regularization and Out-of-Sample Testing. MIT Sloan Sports Analytics Conference, March 6, 2010. https://supermariogiacomazzo.github.io/STOR538_WEBSITE/Articles/Basketball/Basketball_Sill.pdf
- Liu, G., & Schulte, O. (2018). Deep Reinforcement Learning in Ice Hockey for Context-Aware Player Evaluation. In *Proceedings of the 27th International Joint Conference on Artificial Intelligence (IJCAI-18)*, pp. 3442–3448. arXiv:1805.11088. https://ar5iv.arxiv.org/html/1805.11088
- Luo, Y., Schulte, O., & Poupart, P. (2020). Inverse Reinforcement Learning for Team Sports: Valuing Actions and Players. In *Proceedings of the 29th International Joint Conference on Artificial Intelligence (IJCAI-20)*, pp. 3356–3363. doi:10.24963/ijcai.2020/464. https://www.ijcai.org/proceedings/2020/0464.pdf
