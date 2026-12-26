# Episode 3: Embedding agents from how they behave

MAYA: Welcome back. The last two episodes were about chess: Maia, and models of individual players. Today we move to multi-agent reinforcement learning, where people learn vectors for agents.

DEV: Which is where we are. Our policy network predicts a player's next action from the game state, and we've added a small learned vector per player, looked up by ID. It helps, but only a little. Before I build anything bigger, I want to know how others did it.

MAYA: There are two ways to get an agent's vector. One is a lookup table: every agent has a row in an embedding matrix, learned by backpropagating through the policy. That's what you have. The other is an amortized encoder: a network that reads a few of the agent's past trajectories and outputs the vector.

DEV: And the selling point of the encoder is new players.

MAYA: New players, rare players, and players who change over time. A lookup row for someone with three games is mostly noise, and a new player has no row at all. All three papers today are about the encoder approach, or something close to it.

DEV: Start us off.

MAYA: First paper: "Opponent Modeling in Deep Reinforcement Learning," by He He, Jordan Boyd-Graber, Kevin Kwok and Hal Daumé the Third, at ICML twenty sixteen. The model is called DRON, short for Deep Reinforcement Opponent Network. The goal is not to imitate the opponent but to beat it, with a Q-network whose action values depend on who it's playing.

DEV: So how does the opponent get into the network?

MAYA: Through two branches. One network embeds the state. The other, the opponent network, embeds a vector of opponent features. There are two ways to combine them. DRON-concat just concatenates the two hidden vectors and predicts Q-values from the result. DRON-MoE, the mixture of experts version, is the interesting one. Several expert heads each predict Q-values from the state alone, and a gating network looks only at the opponent representation and outputs softmax weights over the experts. The final Q-value is the weighted sum.

DEV: So the opponent decides which expert you listen to. Each expert is meant to be a counter-strategy for one kind of opponent.

MAYA: That's the stated intent. The expected return is an average over the opponent's possible actions, and the mixture weights play the role of that distribution.

DEV: Where do the opponent features come from? Is it a learned encoder over raw actions?

MAYA: No, and that's the first limitation to know about. They're hand-crafted summary statistics. In their grid soccer game the features are how often the opponent made each kind of move, its most recent move, and how often it took the ball away. In quiz bowl the features are how many questions the opponent has answered, its average buzz position, and its error rate. They suggest feeding raw actions to a recurrent network as future work.

DEV: Okay, so the representation is learned on top of engineered aggregates. What's the training signal?

MAYA: The Q-learning loss, so the opponent representation only learns what helps predict return. Optionally a multitask head also predicts the opponent's next action or type.

DEV: Does the extra supervision help?

MAYA: It helped DRON-concat but not DRON-MoE. The authors suggest the supervised label may not match the grouping the mixture learns from Q-values.

DEV: Give me the numbers.

MAYA: Soccer first. It's a six by nine grid, and the opponent is a rule-based agent that picks offensive or defensive mode at random each game. Averaged over the last ten epochs, test reward is about zero point six two for plain DQN, zero point six six for DRON-concat, and zero point six eight for DRON-MoE. Split by opponent type, a DQN trained only against offensive opponents gets about zero point nine against them, the plain DQN on the mix drops to zero point eight one, and both DRON variants get about zero point eight seven, close to the specialist.

DEV: And quiz bowl?

MAYA: That's the one with real humans. The buzz logs come from Protobowl, an online quiz bowl site. After filtering, about three thousand six hundred users and thirty-seven thousand seven hundred questions. At each word the agent decides whether to buzz. Average test reward: about zero point eight for a DQN that ignores opponents, zero point nine five for DQN treating opponents as part of the world, one point zero four for DRON-concat, and one point two nine for the mixture with three experts. The gains are biggest against cautious players who buzz late.

DEV: What I'd want to know is whether the experts actually line up with player types. Did they check that?

MAYA: Not directly. They don't report which opponents route to which expert. The evidence is indirect. On soccer, two, three or four experts made no significant difference. On quiz bowl three was best, and with type supervision four did well, which they note matches the four player types they defined by buzz position. Those types are cutoffs they chose, not something the model discovered.

DEV: So the lesson for me is mostly the gating idea. A small player vector that picks among a few policy heads is a built-in clustering.

MAYA: Yes, a soft cluster assignment. Whether the clusters mean anything, you'd have to check.

DEV: Next paper.

MAYA: "Learning Policy Representations in Multiagent Systems," by Aditya Grover, Maruan Al-Shedivat, Jayesh Gupta, Yura Burda and Harrison Edwards, at ICML twenty eighteen. The goal is an embedding of an agent's policy, learned without labels from a handful of episodes.

DEV: Walk me through the encoder.

MAYA: It's simple. The representation function is a multilayer perceptron that takes a single observation and action pair and outputs an intermediate vector. They average those vectors over all the steps in an episode to get the episode embedding. To condition a policy on it, they concatenate the embedding to the observation.

DEV: Averaging per-step vectors. So it ignores order completely.

MAYA: Completely. It's a bag of state-action pairs, and they list history-dependent policies, like LSTM policies, as future work.

DEV: Noted. What are the objectives?

MAYA: The first is imitation. For one agent, sample two different episodes. Embed one, and use that embedding to condition a shared policy network that must predict the actions in the other. Plain behavioral cloning with cross-entropy.

DEV: That cross-episode split is important. If you embedded the same episode you predict, the encoder could just memorize the episode.

MAYA: Right. It has to capture what carries over between episodes. The second objective is discriminative and they call it identification. It's a triplet loss in embedding space. A reference and a positive episode from the same agent, a negative from another agent, and the loss pulls the reference toward the positive and away from the negative. They use a squared-softmax form over the two distances. The hybrid objective is imitation plus lambda times identification, with lambda chosen by grid search from zero point zero one to zero point five.

DEV: How do they set up the evaluation? This is where these papers usually fall down.

MAYA: This part is good. They define an agent-interaction graph, where agents are nodes and sets of episodes between two agents are edges. Weak generalization means testing on new edges between agents seen in training. Strong generalization means testing on agents the encoder has never seen. In the first environment, RoboSumo, they train twenty-five agents with PPO. They're simulated four-legged wrestlers, and every pair plays ten episodes. For strong generalization, fifteen agents go to training, five to validation and five to test.

DEV: How do they check that the embeddings capture something?

MAYA: First, the intra-inter cluster ratio: average distance between episode embeddings of the same agent, divided by average distance between embeddings of different agents. Below one means there's signal identifying the agent, and lower is better. On RoboSumo the hybrid gets about zero point two two for weak and zero point two one for strong generalization. Imitation alone gets zero point two four and zero point two three. Identification alone gets zero point two five and zero point two seven.

DEV: Wait. The model trained to separate agents is worse at separating agents than the one trained to imitate them?

MAYA: Yes, and the authors call that out. On RoboSumo, imitation gave tighter per-agent clusters than the triplet loss.

DEV: What else did they test?

MAYA: Outcome prediction. They feed both agents' embeddings to a small classifier and predict win, loss or draw. For weak generalization the accuracy is about zero point seven three for the hybrid and zero point seven one for imitation. For strong generalization imitation does best at zero point six, and the other two get zero point five six. Then there's a reinforcement learning test. They train a new agent against five opponents with an extra input: a one-hundred-dimensional embedding of whoever it's facing. Against five held-out opponents, the agents that see embeddings win more often than a baseline with the same number of parameters, and the hybrid is best. And feeding a zero vector, or a different random opponent's embedding, makes performance worse.

DEV: That last ablation is the one I want. Give the model the wrong vector and see if it gets worse.

MAYA: The next paper reports exactly that in a table. First, the cooperative environment, a particle-world speaker and listener task, with twenty-eight speakers made different by masking bits of the channel. They embed the listeners. Here the triplet loss wins clustering: zero point five zero for weak generalization, against zero point five eight for imitation and zero point five four for the hybrid. But for strong generalization all three are between zero point eight two and zero point eight six.

DEV: So close to one. For unseen agents there's hardly any agent-specific signal.

MAYA: That's how I read it, though the authors note it stays below one despite a very sparse training graph. A speaker that sees the listener's embedding does somewhat better with test listeners: about minus seventeen point two average reward, against about minus nineteen.

DEV: What are the limitations, in your view?

MAYA: Three. First, the agents' diversity is artificial and known in advance: different training runs, or masked bits. Second, the clustering metric measures how identifiable an agent is, not whether agents who play alike end up close. There's no test against ground-truth strategy labels. Third, the encoder ignores order and the policies are memoryless.

DEV: Third paper.

MAYA: "Machine Theory of Mind," by Neil Rabinowitz, Frank Perbet, Francis Song, Chiyuan Zhang, Ali Eslami and Matthew Botvinick, also at ICML twenty eighteen. The model, ToMnet, is framed as meta-learning: learn a prior over agents, then infer a specific agent from a few observations.

DEV: Three nets, right?

MAYA: Three. The character net reads each of the agent's past episodes separately. In the main experiments that's a small convolutional residual network per time step, then an LSTM over the episode, then a linear layer to a small vector. The per-episode vectors are summed to give the character embedding. The mental state net reads the current episode up to the present, conditioned on the character embedding, and produces a mental state embedding. The prediction net takes both embeddings plus a query state and predicts the next action, which objects the agent will consume by the end of the episode, and the successor representation, meaning where it expects to spend time.

DEV: So it separates who you are from what you're doing right now. That fits our setup very closely. Our recurrent network is basically a mental state net, and the lookup table is a weak character net.

MAYA: Exactly. Their first experiment uses random agents: each agent has a fixed probability vector over five actions, drawn from a Dirichlet distribution. A ToMnet trained on a thousand such agents learns something close to Bayes-optimal inference.

DEV: So it's learning the prior over the population, not just a per-agent table.

MAYA: Yes, that's what amortization buys you. With zero past episodes you get a sensible population-level prediction, and each observation moves it toward the individual.

DEV: The deep RL agents are the part I care about.

MAYA: They trained three species: blind agents with only an LSTM and no view of the maze, sighted agents with a five by five view and no memory, and sighted agents with an LSTM. Each species comes in four versions with different preferred objects, times ten random seeds, so a hundred and twenty training agents. The test set is a hundred and twenty more agents from ten new seeds, so every reported result is on agents the ToMnet never saw. It gets four past episodes per agent.

DEV: And the ablation?

MAYA: It's in their appendix table, and I'd copy it directly. For next-action prediction on test agents, the loss with no character net and no mental net is about one point one two. Character net only, zero point eight six. Both nets, zero point seven three. Then they shuffle the character embeddings across agents within a minibatch. With both nets, the loss goes up to about one point six nine, much worse than having no character net at all.

DEV: So the model depends heavily on the identity vector, and a wrong one hurts more than having none. That's a test I can run tomorrow. Shuffle the queen vectors and see how much worse the loss gets.

MAYA: Run it, but think about why their gap is so big. The ToMnet's population was built to differ: three architectures, four preferred objects. Human players at a similar level who know the same strategies will be much more alike. A modest gain from identity might be mostly a fact about your population, not a flaw in your model. The shuffle test, together with a check on held-out players, tells you which.

DEV: Fair. How did the embeddings look?

MAYA: Here's the warning for anyone who wants to cluster. With an eight-dimensional character embedding, they say they couldn't make out any structure. They added a variational information bottleneck: the character net outputs a Gaussian, there's a KL penalty toward a unit Gaussian prior, and they increase the penalty weight from zero to zero point zero one during training. After that the space became organized. Two dimensions encoded species, two encoded preferred object, and the other four collapsed to the prior. And it found something they hadn't designed. The memoryless sighted agents split into two clusters, and the difference between them was that one group followed walls with the right hand and the other with the left.

DEV: That's the result I want for our queens. The model finds a style split that nobody labeled.

MAYA: But notice what it took. Without the bottleneck they couldn't see structure. A good predictor doesn't give you a clusterable space by itself, which argues for a KL penalty or other compression before you run k-means on queen vectors.

DEV: Limitations?

MAYA: Everything is in eleven by eleven gridworlds, the observer sees the whole state, and the populations are synthetic with known factors, which is the only reason they can check clusters against ground truth. With humans you have no answer key.

DEV: Let me pull this together for our case. Lookup table versus encoder: what do these papers say?

MAYA: None of them compares a lookup table against an encoder on the same data, so I have no number for that. What they show is that encoders work on agents never seen in training. If many of your queens have few games, an encoder over recent games could beat the lookup table by sharing strength across players. That's directly testable.

DEV: Contrastive objectives?

MAYA: Mixed. The triplet loss won clustering in the cooperative task and lost on RoboSumo. In DRON, opponent supervision helped one architecture and not the other. The imitation loss you already have does most of the work. An identification term is cheap to try, not a fix.

DEV: And how do I know if the embedding captures strategy and not just identity?

MAYA: Combine their tests. Predict actions in a held-out game from an embedding computed on other games. Shuffle the embeddings and measure the loss increase. Compute the within over between distance ratio for held-out players. Check whether the clusters predict something you didn't train on. And add a bottleneck before you cluster.

DEV: And one warning for our setting.

MAYA: All three papers use fixed agents, made different on purpose. Real queens learn, adapt to teammates and opponents, and have off days, so a vector that moves between games may be the player changing, not noise. We'll return to that when we separate style from skill.

DEV: Next time?

MAYA: Next time we leave reinforcement learning and look at imitation learning with latent styles, where the style variable is inferred from demonstrations without any identity labels at all.

DEV: See you then.

## Sources

- He He, Jordan Boyd-Graber, Kevin Kwok, Hal Daumé III. "Opponent Modeling in Deep Reinforcement Learning." Proceedings of the 33rd International Conference on Machine Learning (ICML 2016), JMLR W&CP vol. 48. arXiv:1609.05559. https://arxiv.org/abs/1609.05559 (full text: https://arxiv.org/pdf/1609.05559)
- Aditya Grover, Maruan Al-Shedivat, Jayesh K. Gupta, Yura Burda, Harrison Edwards. "Learning Policy Representations in Multiagent Systems." Proceedings of the 35th International Conference on Machine Learning (ICML 2018), PMLR 80. arXiv:1806.06464. https://arxiv.org/abs/1806.06464 (full text: https://arxiv.org/pdf/1806.06464)
- Neil C. Rabinowitz, Frank Perbet, H. Francis Song, Chiyuan Zhang, S. M. Ali Eslami, Matthew Botvinick. "Machine Theory of Mind." Proceedings of the 35th International Conference on Machine Learning (ICML 2018), PMLR 80, pp. 4218–4227. https://proceedings.mlr.press/v80/rabinowitz18a.html (arXiv:1802.07740, full text: https://arxiv.org/pdf/1802.07740)
