# Episode 5: Who plays like whom: style versus role in sports

MAYA: Welcome back. After chess and machine learning methods, today is our first sports episode, and the question every scout asks: who plays like whom? We'll look at two papers from Jesse Davis's group at KU Leuven, one on valuing soccer actions and one on summarizing a player's style as a vector, and then a short look at a basketball system for decision style.

DEV: Let me state my worry up front. If I count what a player does, I'm mostly counting where their coach put them. A striker shoots a lot because they're a striker. How do sports people get from "what this person does" to "how this person decides"?

MAYA: Mostly they don't, at least not in today's papers, and that's useful to see. Start with the data, which both soccer papers share.

DEV: Event data, not tracking data?

MAYA: Event data. Vendors like Opta, Wyscout and StatsBomb log every on-the-ball event with a time and a location. The KDD twenty nineteen paper, "Actions Speak Louder than Goals" by Tom Decroos, Lotte Bransen, Jan Van Haaren and Jesse Davis, starts by complaining that every vendor has its own terminology and optional fields.

DEV: So they define a schema.

MAYA: Yes, called SPADL, the Soccer Player Action Description Language. A game becomes a sequence of on-the-ball actions, and every action has exactly nine attributes, always present: start time, end time, start location, end location, player, team, action type, body part, and result. There are twenty-one action types, like pass, cross, dribble, throw-in, tackle, shot and keeper save, and results are mostly success or fail.

DEV: That's just tidy data. Why does it matter for style?

MAYA: Because a fixed action vocabulary is the action space of the policy you'd want to model. Their second contribution, VAEP, is the state-value half of that picture.

DEV: Okay, VAEP. Concretely.

MAYA: It stands for Valuing Actions by Estimating Probabilities. Take the game state after action i, which in principle is the whole sequence of actions so far. Train two classifiers. One predicts the probability that the team in possession scores within the next k actions; the other, the probability that it concedes within the next k actions. They use k equals ten, chosen from domain knowledge and preliminary experiments. The value of an action is the change it causes: the increase in scoring probability, plus the decrease in conceding probability. So a value of plus zero point zero five means the action is expected to contribute five hundredths of a goal.

DEV: And the state representation? "The whole sequence so far" isn't a feature vector.

MAYA: They approximate the state by the last three actions: type, result, body part, start and end coordinates, and game time for each, plus derived features like distance and angle to goal, and whether possession changed. Then game context: goals for each side and the goal difference, because a team that's one-nil up plays more defensively than one that's one-nil down.

DEV: Model?

MAYA: CatBoost, gradient boosted trees. The data is eleven thousand five hundred sixty-five Wyscout league games from seven European top divisions, twenty twelve to thirteen through twenty seventeen to eighteen, trained on earlier seasons and evaluated on the next one.

DEV: Numbers?

MAYA: Labels are rare. Only one and a half percent of game states lead to a goal by the team in possession within ten actions, and half a percent to a goal conceded. For scoring, the full feature set gets an AUC of about zero point seven seven, and for conceding about zero point seven three. Location plus action type alone gets about zero point seven four and zero point six nine, so the context features help. CatBoost beat logistic regression, random forests and XGBoost, with XGBoost a close second.

DEV: Those AUCs are not amazing.

MAYA: They're predicting a goal in the next ten actions from three actions of context, with no positions for the other twenty-one players. The paper itself notes it only values on-the-ball actions, while defending is mostly positioning.

DEV: Where's the style part?

MAYA: Two places. First, they compute a player rating as the sum of the player's action values scaled to ninety minutes, and you can break that sum down by action type. Their example is Barcelona replacing Neymar in twenty seventeen. They compare Neymar, Ousmane Dembélé and Philippe Coutinho on per-ninety value from passes, dribbles, crosses and shots. Neymar is the superior dribbler; the other two are better passers. They call that a stylistic breakdown.

DEV: But that's not style, that's skill times volume. Dribble value per ninety is how often you dribble multiplied by how good your dribbles are.

MAYA: Right, and the paper half admits it. In the Ronaldo replacement example they say Marcus Rashford is closer to Ronaldo in style, while Eden Hazard is the better player regardless of style. So they know there are two axes, but the per-action-type value profile mixes them.

DEV: And it'll also mostly separate positions. Strikers shoot.

MAYA: Yes. And a second thing they flag in limitations makes it sharper. It's easier to produce valuable actions in a weaker league, so young players in the French, Dutch and Belgian leagues rate higher than those in England and Spain, and easier on a top club with strong teammates. That context isn't in the state, so it gets attributed to the player.

DEV: That's an omitted-variable problem in the state. Anything the state model doesn't see, but that correlates with the player, gets credited to the player.

MAYA: Exactly. Now the paper that's explicitly about style: "Player Vectors: Characterizing Soccer Players' Playing Style from Match Event Streams," by Tom Decroos and Jesse Davis, at ECML PKDD twenty nineteen, published in the Springer proceedings.

DEV: How do they define style? That's the part I care about.

MAYA: Definition one in the paper: a player's playing style can be characterized by his preferred areas on the field to occupy and which actions he tends to perform in each of these locations. And just before that they state a hypothesis: a playing style arises from the interplay between the player's skills and the tactics employed by the team.

DEV: So by definition it includes the coach's instructions.

MAYA: By definition. Hold on to that. The data is nine thousand one hundred fifty-five matches from the five big European leagues, in SPADL. They only use offensive actions in open play, which leaves four types: passes, dribbles, crosses and shots.

DEV: Why drop defensive actions?

MAYA: Defense is mostly positioning, which event data can't see. And set pieces are dropped for a reason I love: throw-ins are usually taken by a particular position, and free kicks by specialists, so these actions can act as quasi primary keys in the retrieval task. They'd make identification easy without telling you anything about style.

DEV: That's a leakage argument, and a good one. Okay, the method.

MAYA: Four steps. For each player and action type, overlay a fifty by fifty grid on the pitch and count actions starting in each cell. Normalize the counts to a per-ninety-minutes rate. Smooth with a Gaussian blur. For passes they also make a heatmap of end locations and concatenate. Then for each action type, stack every player's flattened heatmap as a column of a matrix and run non-negative matrix factorization. They pick the number of components per type as the smallest that explains seventy percent of variance, which gives four shot components, four cross, five dribble and five pass. Concatenate, and every player is an eighteen-dimensional vector. Similarity is Manhattan distance.

DEV: And the components are interpretable?

MAYA: That's the selling point. Because NMF is non-negative, each component is a spatial region, like close shot, right backline cross, left back to flank pass, center dribble. A player's weight on a component is roughly how often per ninety they do that action in that region. Their examples read like a positions chart. Robert Lewandowski loads on close shot, center dribble and center pass, a central striker. Jesús Navas loads on right-flank components, a right winger.

DEV: Right, so the first-order thing this vector encodes is position.

MAYA: The paper is fairly candid. It calls those players archetypes: a striker, a winger, a midfielder, a defender.

DEV: How do they evaluate? There's no ground truth for style.

MAYA: Re-identification, which they call player retrieval. Their second assumption is that style doesn't change drastically over a short period. So build labeled vectors from one season, build vectors from anonymized data of the next season, and rank the labeled players by distance to each anonymous one. Training is twenty fifteen to sixteen, test is twenty sixteen to seventeen. They restrict to players who played at least nine hundred minutes for the same team in both seasons, which leaves seven hundred forty-one players.

DEV: Results?

MAYA: With Manhattan distance, top-one is thirty-eight point two percent, top-three forty-nine point eight, top-five fifty-four point nine, top-ten sixty-four point four, and a mean reciprocal rank of zero point four six nine. Euclidean is worse: thirty-three percent top-one, mean reciprocal rank zero point four two nine. That comparison is how they choose Manhattan, and they say they use retrieval as a proxy to tune things like the grid size and the compression method.

DEV: Okay, now I get to be the skeptic. Same team, both seasons. That holds constant the coach's system, the teammates, the player's slot in the formation, the home stadium, and the opponents in the league. A model that only knew "left-sided center back on this particular team" could do a lot of that retrieval.

MAYA: That's the core critique, and the paper doesn't test it. The only comparison reported is Manhattan versus Euclidean. There's no baseline that sees just position and team, so we can't say how much of thirty-eight percent is personal decision-making and how much is role in a system. The filter is sensible for their stability assumption, since a transfer or a new role would change the vector, but it means the evaluation rewards exactly the things you'd want to factor out.

DEV: And their own case studies show it.

MAYA: They do. Two development examples. Cristiano Ronaldo's vector tracks the shift from winger to central striker. And Jordan Henderson's shots and crosses disappear after, as they cite, Jürgen Klopp moved Henderson into a more defensive midfield role. That second one is a coach's instruction showing up in the vector. Under their definition that's fine, since style includes tactics. Under ours, it's the clearest possible example of the vector tracking role.

DEV: What about the scouting examples?

MAYA: They checked three media claims among fourteen hundred eighty players. Paulo Dybala is the second most similar player to Lionel Messi, and Idrissa Gueye second most similar to N'Golo Kanté. Aymeric Laporte, touted as Sergio Ramos's replacement, is only twenty-ninth to Ramos, which they say shows the method is better at offensive style than defensive.

DEV: Three anecdotes, chosen after the fact.

MAYA: Yes. They're illustrations, not an evaluation, and the paper presents them as qualitative use cases.

DEV: Let me say the theme in my words and you tell me if it's right. A player vector is basically the joint frequency of location and action type, per ninety minutes. That's the player's state visitation distribution times their action distribution, mashed together. Where you are is mostly role, team system and what opponents let you do. So the vector is dominated by the distribution of states you end up in, not by what you choose once you're there.

MAYA: That's right. Frequency profiles estimate something like p of state and action for a player. Style in the decision sense is pi of action given state. Two players who make identical decisions in every situation will still get different vectors if one is played on the left and one on the right. And two players with very different decision rules can get similar vectors if their teams put them in similar places.

DEV: So the fix is to condition on state. Compare what a player did to what the population does in the same state.

MAYA: Which VAEP's machinery makes possible in principle, because it already has a state representation and a learned function on it. You could fit a population policy over the twenty-one SPADL action types given the three-action state, then measure a player's deviation in log-likelihood, or fit a per-player embedding and see how much it improves held-out prediction. I should be clear that neither of these two papers does that; I'm describing the step the field's framing suggests.

DEV: And the cost.

MAYA: You inherit every weakness of your state model. Here the state is three on-ball actions plus the score; it doesn't see where the other twenty-one players are, which is what drives a pass-or-dribble decision. If a player's teammates make more runs, the extra passes get attributed to that player's style. Conditioning only removes confounders that are actually in the state.

DEV: Which, for what it's worth, is also why a modest gain from adding a per-queen embedding to a decent state model isn't necessarily bad news. If the state already explains most of the action, the residual is what's left to call style.

MAYA: Agreed, and it's a more honest number than a re-identification rate on raw frequencies.

DEV: Let me translate the soccer warnings to queens. What's the Killer Queen version of "your state model doesn't see the other twenty-one players"?

MAYA: The state is mostly counts: berries, eggs, warriors, snail position, maiden control. It doesn't say where anyone is on screen. So any decision driven by position, like whether the enemy queen is close, isn't explained by the state, and a queen who's often near the enemy queen will look aggressive by temperament. That's a blind spot to name before calling something style. The other confound is teammates. Killer Queen teams are fairly stable, so a queen's vector can soak up her team's strategy, like a team that relies on the snail. Two cheap checks follow. First, build the naive player vector, just each queen's action frequencies, and cluster it next to the state-conditioned version. Where the two disagree is exactly the role-and-situation effect this episode is about. Second, for queens who played on more than one team, see whether their vector moves with the team.

DEV: Let's do re-identification properly then. When is it a good evaluation?

MAYA: It's a good sanity check that a representation carries stable, individual information. The pitfalls: primary keys, anything stable and distinctive but not a decision, like set-piece duties. Shared context across the split: same team, coach and role. It rewards distinctiveness, not meaning; an unusual role is easy to retrieve even if the decisions inside it are ordinary. Split across time, as they did, so game-specific context can't leak. And report a baseline that knows only role and team.

DEV: The conditional version would be: given a held-out set of states and actions, which player's policy assigns them the highest likelihood?

MAYA: Yes. That's re-identification by likelihood under pi of action given state and player, which compares players on the same states and so removes the visitation part. It still has the confounder problem from the state model, but at least role isn't scoring the test for you.

DEV: Okay, basketball. What did you find?

MAYA: A sourcing caveat first. The paper exists: "Visual Analytics of Ball Handlers' Decisions in Basketball Games," by Yihong Wu, Ziao Liu, Liqi Cheng, Moqi He, Dazhen Deng, Xiao Xie, Hui Zhang and Yingcai Wu, at IEEE PacificVis twenty twenty-five. The system is called HoopScouter. But the full text is paywalled and I could only read the abstract and the bibliographic record, so I'll stick to what the abstract says.

DEV: Fair. What does it say?

MAYA: The decision is the ball handler's choice to pass, shoot or dribble, which the abstract says depends on the player's style, the opponents' defense and the time remaining. The system has a representation learning method that characterizes ball handlers' decision-making styles, a sketch panel with integrated time information for exploring a player's decisions in similar game scenarios, and facet views to identify strengths and weaknesses and understand when and why players make certain decisions. It's validated with two case studies and feedback from domain experts.

DEV: So decisions in similar scenarios. That's conditioning on state.

MAYA: Yes, that's why it belongs here. What I can't tell you is the architecture, the inputs, whether it uses tracking data, or how the learned style representation was evaluated, because the abstract doesn't say. And validation by case studies and expert feedback is typical for visual analytics papers, but it's not a quantitative test that the embedding captures decisions rather than role.

DEV: So for an ML person, the takeaway?

MAYA: Three things. One: frequency profiles like player vectors are interpretable and cheap, and they're useful for scouting by role, but they mostly measure the distribution of states a player lands in, which is set by role, team system and opponents. Two: style as decisions means pi of action given state, and you pay for it with a state model whose blind spots become fake style. Three: if you evaluate by re-identification, remove primary keys, split across time, report a role-and-team baseline, and prefer likelihood under the conditional policy over nearest neighbors on raw counts.

DEV: Next time?

MAYA: Next we stay with sports and go counterfactual: ghosting, and models that ask what a typical player, or a specific one, would have done in the same situation.

DEV: See you then.

## Sources

- Tom Decroos, Lotte Bransen, Jan Van Haaren, Jesse Davis. "Actions Speak Louder than Goals: Valuing Player Actions in Soccer." Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '19), Anchorage, 2019. DOI 10.1145/3292500.3330758. arXiv:1802.07127. https://arxiv.org/abs/1802.07127 (full text read at https://arxiv.org/pdf/1802.07127v2)
- Tom Decroos, Jesse Davis. "Player Vectors: Characterizing Soccer Players' Playing Style from Match Event Streams." Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2019), Lecture Notes in Computer Science, Springer, 2020, pp. 569–584. DOI 10.1007/978-3-030-46133-1_34. Full text read at https://lirias.kuleuven.be/retrieve/543014 (metadata checked at https://api.crossref.org/works/10.1007/978-3-030-46133-1_34)
- Yihong Wu, Ziao Liu, Liqi Cheng, Moqi He, Dazhen Deng, Xiao Xie, Hui Zhang, Yingcai Wu. "Visual Analytics of Ball Handlers' Decisions in Basketball Games." 2025 IEEE 18th Pacific Visualization Conference (PacificVis), 2025, pp. 279–289. DOI 10.1109/PacificVis64226.2025.00034. Abstract and metadata only (full text paywalled, not read): https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/PacificVis64226.2025.00034?fields=title,abstract,openAccessPdf,externalIds,url and https://api.crossref.org/works/10.1109/pacificvis64226.2025.00034
