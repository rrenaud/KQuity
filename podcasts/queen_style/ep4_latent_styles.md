# Episode 4: Discovering hidden styles in demonstrations

MAYA: Welcome back. Last time we looked at learned agent embeddings, where a network reads a few of an agent's past episodes and produces a vector describing it. Today we take away the agent's name. Suppose you have a pile of demonstrations, you know they came from several different policies, and nobody has told you which demonstration came from which. Can a model find those styles on its own?

DEV: That is the opposite of what I'm doing. I have player identity on every game. Why should I care about unsupervised discovery?

MAYA: Two reasons. First, identity tells you who acted, not how they were playing that day; a per-player embedding averages over every mood, matchup and plan. Second, these papers hit the problems you'll hit clustering your embeddings: is a cluster a style or a situation, and do the axes mean anything?

DEV: Fine. Where do we start?

MAYA: Three papers, all from NeurIPS 2017, back when it was still called NIPS. InfoGAIL, by Yunzhu Li, Jiaming Song and Stefano Ermon. Robust Imitation of Diverse Behaviors, by Ziyu Wang, Josh Merel, Scott Reed, Greg Wayne, Nando de Freitas and Nicolas Heess at DeepMind. And a close cousin of InfoGAIL by Karol Hausman, Yevgen Chebotar, Stefan Schaal, Gaurav Sukhatme and Joseph Lim, on multi-modal imitation from unstructured demonstrations. They all build on GAIL, so let's do GAIL in one breath.

DEV: Go.

MAYA: Generative adversarial imitation learning. You have a policy that acts in a simulator, and a discriminator that takes a single state and action and tries to tell whether it came from the expert or from the policy. The discriminator's output becomes a reward, and the policy is trained with reinforcement learning, specifically trust region policy optimization, to fool it. There's no hand-written reward; the discriminator stands in for one.

DEV: And the important word there is simulator. GAIL needs rollouts.

MAYA: Right, remember that. Now, InfoGAIL's problem. The paper says human demonstrations vary because of latent factors: different experts, different skill levels, different habits, and even the same person choosing differently in the same situation. If you run plain GAIL on that mixture, it tries to learn one average policy.

DEV: And the average of passing on the left and passing on the right is driving into the car in front of you.

MAYA: They actually saw something like that. In their pass experiment, plain GAIL passed the other car on the right and then suddenly swung left afterward, trying to cover both modes. The authors blame the discriminator. Because it only scores individual state-action pairs, the policy only has to match most pairs, not reproduce any whole expert trajectory.

DEV: So what does InfoGAIL add?

MAYA: A latent code c, fed into the policy alongside the state, so the policy is pi of a given s and c. In the main experiments c is discrete, a one-hot vector, with a prior that's assumed known, usually uniform. At the start of each rollout you sample a code and hold it fixed for the whole episode. On its own that does nothing; the paper points out that GAIL with a code input can just ignore it. In fact that's exactly their GAIL baseline, the same network with a code that isn't regularized.

DEV: So they need a term that punishes ignoring the code.

MAYA: A mutual information term between the code and the generated behavior, borrowed from InfoGAN. You can't compute that directly, so they use the standard variational lower bound: train a posterior network Q that looks at the policy's behavior and tries to guess which code produced it. The policy is rewarded when Q can recover the code. So the policy is pushed two ways: look like the expert to the discriminator, and act so the code is recoverable from what it does.

DEV: Does Q see the whole trajectory?

MAYA: No, and that's an important detail. The objective is written with the whole trajectory, but for cost reasons they use Q of c given a single state and action. So Q has to guess the code from one state-action pair.

DEV: Which means the code only has to be identifiable one timestep at a time. Hold that thought. What's the environment?

MAYA: Holding it. It's the TORCS driving simulator, from raw pixels run through an ImageNet-pretrained ResNet-50, plus a small vector of velocity, recent actions and damage. The policy outputs steering, acceleration and braking. Training uses a Wasserstein GAN loss, a replay buffer, behavior-cloning initialization and a hand-made reward bonus. There's also a toy 2D task with three circle-shaped modes, where InfoGAIL separates the circles and GAIL blends them.

DEV: And the driving result?

MAYA: Two tasks. Turn, where the human takes a corner on either the inside or the outside lane, and pass, where they overtake on the left or the right. Each has eighty expert trajectories of a hundred frames, and the code has two values. After training, one code takes the inside lane and the other the outside. In pass, the two codes pass on the right and on the left.

DEV: How do they measure whether it found the right split?

MAYA: They take expert state-action pairs, run them through Q, and score that against the true mode labels. On pass, InfoGAIL gets eighty-one point nine percent. Chance is fifty, k-means gets fifty-five point four and PCA sixty-one point seven. For turn they only say it separates almost all pairs; there's no number.

DEV: Is eighty-two good?

MAYA: Same table: an SVM gets eighty-five point eight and a CNN ninety point eight. The text I read doesn't say how those were trained, but they look like supervised reference points. So unsupervised InfoGAIL beats unsupervised clustering clearly and sits below the classifiers.

DEV: Now the methodology complaints. Eighty trajectories, two modes, and they chose the number of codes to match the number of modes they knew were in the data.

MAYA: Yes. The code cardinality and prior are inputs. And the two modes are about as clean as styles get: left or right, inside or outside. The paper doesn't show what happens if you give it five codes and two real modes, or a dataset where you don't know the answer.

DEV: And the headline driving number?

MAYA: Their second table has the full method out-driving the human on average rollout distance, about twelve twenty-seven against twelve oh four. But that's an ablation on a separate dataset where, the paper says, no latent code was used, with a reward bonus for driving faster. It measures their optimization tricks, not style discovery.

DEV: Good catch. Anything on identifiability?

MAYA: One line in a figure caption that's worth taping to your monitor. In the 2D figure the colors are ordered to match the expert for visualization purposes, "but are not identifiable." The code index has no meaning. Code zero in one run could be code one in the next. That's the permutation problem, and it's the mildest form of non-identifiability.

DEV: What's the worse form?

MAYA: The objective is happy with any partition of behavior that the discriminator accepts and that Q can decode from one state-action pair. Nothing in the math says that partition has to be the one a human would call style. Now pick up the thought you were holding. Q sees one state and action. The easiest way to make the code recoverable is to make it show up in the state, for example by having code one always be in the left lane. In driving, the left lane really is the style, so it works out. In a game, the easiest decodable split might be, "code one is the policy you use when you're ahead."

DEV: So in my data, a discovered mode could just be a situation, like "queen when her team is winning" versus "queen when her team is losing."

MAYA: Exactly the worry, and the objective alone can't rule it out. The code is held fixed per rollout, but each driving trajectory is basically one maneuver, so the paper never tests a code that must persist through changing situations.

DEV: Okay. Second paper.

MAYA: Wang and colleagues. Their framing: supervised imitation, behavior cloning, can model diverse behaviors without dropping modes, but it's brittle once the agent drifts off the demonstrations. GAIL is robust but mode-seeking and tends to collapse onto a few behaviors. So they combine them, and the piece that matters for you is the first stage, which is a variational autoencoder over whole trajectories.

DEV: Concretely.

MAYA: The encoder is a bidirectional LSTM that reads the states of one demonstration. One detail: per their figure, it reads states, not actions. They average the outputs of its second layer over time, apply a linear layer to get a Gaussian mean and standard deviation, and sample z. The latent is thirty dimensions for the arm and humanoid, twenty for the walker. There are two decoders. The action decoder is an MLP that takes the current state and z and outputs a Gaussian over actions; that's behavior cloning conditioned on a trajectory embedding. The state decoder is a WaveNet-style model that predicts the next state from the previous state and z, autoregressive over the components of the state vector, with a mixture-of-Gaussians output. The loss is action log-likelihood plus state log-likelihood plus a KL term to a prior on z.

DEV: Why bother decoding states?

MAYA: They say the autoregressive state model takes load off the encoder, since correlations between state components get modeled directly instead of being stuffed into z.

DEV: And the GAIL stage?

MAYA: The discriminator is conditioned on z. Sample a demonstration, encode it, roll out the policy with that z, and the discriminator judges the rollout against that demonstration. Their argument is that if z removes most of the ambiguity, each conditional distribution is nearly single-mode, so mode-seeking stops hurting. The VAE policy is frozen and TRPO trains a residual correction on top of it.

DEV: Data?

MAYA: Three simulated bodies, and here's the catch: no demonstrations come from humans. For a robot arm, fifteen hundred trajectories from fifty reaching policies trained with RL. For a 2D walker, twelve hundred trajectories from sixty policies trained to hit target speeds between minus one and three meters per second. For a humanoid, two hundred fifty trajectories from controllers imitating motion-capture gaits like cat, chicken and drunk walking.

DEV: So the ground-truth styles are different networks by construction.

MAYA: Yes, much cleaner than human play. On the arm, conditioning on blends of two trajectory embeddings moves the endpoint smoothly between the two targets. On the humanoid, blending embeddings mid-episode often switches gaits, though not always. On the walker, plain GAIL meshes behaviors together, the VAE alone imitates only some trajectories, and the adversarial stage reduces the speed mismatch between imitation and demonstration.

DEV: Numbers?

MAYA: Mostly charts without exact values in the text, so I won't quote any. The most relevant finding is the t-SNE of the walker embeddings. They say it shows "a clear clustering according to speed," and, as a second observation, that nearby trajectories tend to have similar movement styles even at different speeds.

DEV: So the first thing the latent learned was the task, the target speed, and style showed up as a weaker local structure.

MAYA: That's how I read it. An unsupervised embedding organizes first around whatever varies most, usually the goal or context; the paper calls it recovering "the nature of the task context." If your queens' games vary more by map or by score than by personality, an unsupervised per-game latent will organize around map and score first.

DEV: Third paper, quickly.

MAYA: Hausman and colleagues. Same core idea: a latent intention fed to the policy, a network that predicts the intention from a state-action pair, and that prediction's log-probability added to the reward. They derive it from maximum-entropy IRL and show it matches the InfoGAN-style bound.

DEV: What's different?

MAYA: Their framing is tasks, not styles: reaching different targets, or a walker that runs forward, runs backward or jumps. Demonstrations are shuffled state-action pairs with no temporal information, and results are plots, not tables. With the intention cost, the walker gets one intention per skill; without it, every intention value collapses to jumping.

DEV: Anything on choosing the number of modes?

MAYA: Two useful bits. They tried a continuous intention so the model wouldn't need a category count. With two targets it found both, but with four targets it collapsed to two modes. And the conclusion lists discovering the number of tasks as future work. The most style-like experiment is a single-target Reacher, where two intention values reach the same target by different paths. But they subsampled the expert data to make that work, and since the expert reached the goal in one consistent way, those alternative paths were invented by the intention cost, not discovered in the data.

DEV: That's a warning sign. The mutual information term will create distinguishable behavior if the data doesn't have any.

MAYA: In a generative setting, yes. That's the result to keep in mind before you read meaning into clusters.

DEV: Let me bring this back to my setup. I don't have a simulator, I have logs. I can't run GAIL.

MAYA: Right, so the adversarial half doesn't transfer. What does transfer is the Wang VAE without the GAIL stage: an encoder over a trajectory, a latent, and a policy decoder trained by likelihood. That's behavior cloning with an inferred, amortized style code, and you can train it entirely offline. What follows is my own suggestion, not something these papers tested.

DEV: Go on.

MAYA: Your current model has a per-queen embedding, z queen, looked up by identity. Add a per-game code, z game, inferred by an encoder from that queen's behavior in that game, and give it a prior centered on her identity embedding instead of a single shared Gaussian. Then identity is the mean of her style, and z game is how far she was from it that day. The KL term charges the model for deviations, so it only uses z game when that game really differs.

DEV: Isn't that leakage? If the encoder sees the whole game, including the actions I'm predicting, the code can just memorize the answers.

MAYA: Yes, and it's the main thing to control. Wang's encoder reads states only, but your states include the consequences of her actions, so that still leaks. Infer z game from part of a game, or from her other recent games, and score on actions the encoder didn't see. And watch the opposite failure: a strong GRU decoder may ignore z game entirely. That's a general VAE problem, not something these papers report.

DEV: And the situation-versus-style problem?

MAYA: Make style earn its keep beyond the state. Your GRU already sees the game state, which is the main defense, since a code that only re-encodes the situation adds nothing once the situation is an input. Then diagnose it: regress the inferred per-game codes on game context, like map, score margin, and opponent strength, and see how much variance that explains. Separately, measure how much of the code's variance is explained by player identity. If identity explains a large share and context explains little, you've found something that looks like style. If context explains most of it, your "styles" are situations.

DEV: That also tells me something about my modest result. If identity helps only a little, maybe most of the variation is within-player, from game to game.

MAYA: That's one hypothesis the per-game code can test. The other is that the state already carries most of what identity would tell you. An aggressive queen leaves traces in kill counts and position, so the state partly encodes who she is. These papers don't settle which it is; they give you tools to measure it.

DEV: What about the identifiability point, for my identity embeddings?

MAYA: It applies directly. Any transformation of the embedding that the network can undo gives the same likelihood, so individual axes mean nothing by themselves. Interpret neighborhoods, not coordinates, and check that queen-to-queen neighbors hold up across training seeds before naming any clusters.

DEV: Summary for someone who skipped to the end?

MAYA: InfoGAIL split human driving into left and right passes with about eighty-two percent agreement with true labels, when the number of modes was known and the modes were clean. Wang's trajectory VAE learned a smooth, interpolable embedding, but organized mostly by task, with style secondary. Hausman's intention trick separated distinct skills and can invent variety the data lacks. None tests messy human data with an unknown number of styles, or separates style from situation. That part is yours.

DEV: Next time?

MAYA: Sports analytics: how people measure player similarity when the data are tracking coordinates instead of actions.

## Sources

- Yunzhu Li, Jiaming Song, Stefano Ermon. "InfoGAIL: Interpretable Imitation Learning from Visual Demonstrations." Advances in Neural Information Processing Systems 30 (NIPS 2017). arXiv:1703.08840. https://arxiv.org/abs/1703.08840 (full text read from https://arxiv.org/pdf/1703.08840)
- Ziyu Wang, Josh Merel, Scott Reed, Greg Wayne, Nando de Freitas, Nicolas Heess. "Robust Imitation of Diverse Behaviors." Advances in Neural Information Processing Systems 30 (NIPS 2017). arXiv:1707.02747. https://arxiv.org/abs/1707.02747 (full text read from https://arxiv.org/pdf/1707.02747; venue confirmed at https://papers.nips.cc/paper/7116-robust-imitation-of-diverse-behaviors)
- Karol Hausman, Yevgen Chebotar, Stefan Schaal, Gaurav Sukhatme, Joseph J. Lim. "Multi-Modal Imitation Learning from Unstructured Demonstrations using Generative Adversarial Nets." Advances in Neural Information Processing Systems 30 (NIPS 2017). arXiv:1705.10479. https://arxiv.org/abs/1705.10479 (full text read from https://arxiv.org/pdf/1705.10479)
