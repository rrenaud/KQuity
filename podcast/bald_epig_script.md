# KQuity Podcast — "When to Say Zero: Ensembles, BALD, and EPIG"

Hosts: **Sam** (the explainer) and **Jo** (the skeptic).
Source note: "Var(x) comes from a bagged ensemble. You already do bootstrap bagging for the quality classifier, and the same trick works here. Use mutual information between the prediction and the model (BALD), not raw entropy. Entropy is highest at p=0.5 for coin-flip reasons, while mutual information picks out only disagreement between models. That makes the 'say 0' option precise: abstain when the expected predictive information gain (EPIG; Bickford Smith et al., 2023) is below the cost of a label."

---

**SAM:** Welcome back to the KQuity podcast, where we talk about predicting Killer Queen games, and about the models that do the predicting. I'm Sam.

**JO:** And I'm Jo. Today's episode starts from a short note, about five sentences, and nearly every one of them is doing real work. So we'll go through it slowly.

**SAM:** Here's the setup. There's a quantity in the design called Var of x: how uncertain the model is at some input x. That could be a game state, or a whole game. The question is where that number comes from, and what you do with it.

**JO:** And the note's first answer is: it comes from a bagged ensemble.

**SAM:** Right. And this is something the project already does. The game quality classifier, the one that decides whether a game was competitive enough to train on, is a five-bag ensemble. Each model trains on an eighty percent bootstrap sample with its own seed, and you average the predictions.

**JO:** The project notes call bagging "free." Strictly better than any single model, at no extra cost.

**SAM:** And here's the bonus. You were averaging those five models to get a better point estimate. But you also get the spread between them for nothing. If all five models say gold wins with probability 0.7, that's one situation. If they say 0.4, 0.9, 0.5, 0.95, and 0.75, the average is still about 0.7, but the models clearly don't agree.

**JO:** So the variance across the bags is the uncertainty number.

**SAM:** That's the starting point. But the note immediately says: don't stop at a plain uncertainty score. Specifically, don't use raw entropy.

**JO:** Okay, pause there. Entropy is the textbook uncertainty measure. Why not use it?

**SAM:** Because entropy can't tell apart two very different reasons for being unsure. Take a Killer Queen game that is honestly fifty-fifty. Even teams, equal berries, the snail sitting in the middle. Every model in the ensemble looks at it and says 0.5. They all agree.

**JO:** And the entropy of 0.5 is one full bit, the maximum.

**SAM:** The maximum. But there's nothing to learn there. A label won't help, because the game really is a coin flip. That's the "coin-flip reasons" in the note. Statisticians call it aleatoric uncertainty: noise in the world itself.

**JO:** Versus the other case.

**SAM:** Versus the case where half the models say 0.1 and half say 0.9. The average is 0.5, so the entropy is also one bit, same as before. But now the uncertainty lives in the models. They learned different things from their different bootstrap samples, and they really disagree. That's epistemic uncertainty, and it's the kind more data can fix.

**JO:** So entropy gives the same score to "the game is a toss-up" and "the model has no idea," and only the second one is worth paying for.

**SAM:** Exactly. That's where BALD comes in. BALD stands for Bayesian Active Learning by Disagreement. It scores the mutual information between the prediction and the model's parameters. With an ensemble the calculation is simple. You take the entropy of the averaged prediction, then subtract the average of each model's own entropy.

**JO:** Run the two examples through that.

**SAM:** In the honest coin flip, the averaged prediction has one bit of entropy, and each model on its own also has one bit. One minus one: zero. BALD says there's nothing to learn here.

**JO:** And the disagreement case?

**SAM:** The averaged prediction still has one bit. But a model that says 0.1 or 0.9 is fairly confident. Its own entropy is about 0.47 bits. One minus 0.47 is about 0.53 bits of mutual information. BALD lights up.

**JO:** So BALD picks out only the disagreement. That's the phrase in the note.

**SAM:** That's the phrase. And it connects back to variance. When the models are close together, the mutual information is roughly the variance of their predictions, divided by p times one minus p, divided by two.

**JO:** Hang on. So near p equals 0.5, variance and BALD more or less match, but near zero or one…

**SAM:** …the same raw variance counts for much more. A spread of a few points around 0.97 is a bigger disagreement, in information terms, than the same spread around 0.5. So if Var of x is the plan, BALD is the properly scaled version of it.

**JO:** Fine, I'm convinced on BALD. But the note doesn't stop there. It brings in something called EPIG.

**SAM:** Yes, and this is the practical part. EPIG is expected predictive information gain, from Bickford Smith and colleagues, in 2023. BALD asks how much a label would teach me about the model's parameters. EPIG asks a narrower question: how much would a label here improve my predictions on the inputs I actually care about?

**JO:** Why does that difference matter?

**SAM:** Because parameters aren't the goal. Think about the data. There are strange games out there: weird cabinets, sessions where someone's goofing around, situations the model has hardly ever seen. The ensemble may disagree wildly on those, so BALD scores them high. But if they never show up in the games you care about, like the quality-filtered set or the late-tournament holdout, learning about them doesn't improve any prediction you'll make.

**JO:** So BALD can chase outliers, and EPIG asks whether learning this transfers to the target distribution.

**SAM:** Right. In practice you pick a sample of target inputs, say states from tournament games. For a candidate x, you ask how much observing its label would reduce uncertainty about the labels of those target inputs, and you average over them. With an ensemble, you can compute it directly from the joint predictions of the members.

**JO:** Now the punchline. The "say zero" option.

**SAM:** In the design, there's a choice: for a given input, you can do nothing. Say zero, abstain, don't spend the label. Until now that was a judgment call. The note makes it a rule: abstain when EPIG is below the cost of a label.

**JO:** And that's what "precise" means here. You have a number for what a label is worth and a number for what it costs, and you compare them.

**SAM:** Exactly. If a label is worth more information than it costs, ask for it. Otherwise, say zero.

**JO:** Let me play the skeptic for a minute. I see three catches.

**SAM:** Go ahead.

**JO:** One: units. EPIG is in bits, and cost is in minutes of someone's time, or dollars, or whatever. To compare them you need an exchange rate. How much is a bit worth to you?

**SAM:** Fair. That exchange rate is a real modeling decision, and it should be written down. But it's one number you set once, not a fresh judgment call on every game. That's still progress.

**JO:** Two: a five-bag ensemble is a fairly rough posterior. Bootstrap ensembles of gradient-boosted trees tend to agree more than a true Bayesian posterior would, because every bag is trained on mostly the same games.

**SAM:** Also true. Bagging tends to underestimate epistemic uncertainty. So the absolute BALD and EPIG values are probably too low, and that affects the threshold directly. The ranking, which inputs are most worth labeling, holds up better than the absolute numbers. The practical move is to check the threshold against held-out data: are the inputs you labeled actually improving tournament log-loss?

**JO:** And three, which the project itself warns about: seed variance. The notes say that with this data, any improvement under about a percentage point needs confirmation across several seeds.

**SAM:** And that applies here too. Run the ensemble with a few different seed sets and check that the abstain decisions don't flip around. If whether you say zero depends on the seed, you're sitting right at the threshold, and the honest answer is that it doesn't much matter.

**JO:** Okay. Let's sum up for anyone who skipped ahead.

**SAM:** First: get your uncertainty from the bagged ensemble you're already training. The spread across bags is free.

**JO:** Second: score it with BALD, mutual information, not entropy. Entropy peaks at fifty-fifty for coin-flip reasons. BALD measures only disagreement between models.

**SAM:** Third: if what you care about is predictions on a particular target set, like tournament games, use EPIG. It measures how much a label would improve those predictions, not the model's parameters in general.

**JO:** And fourth: say zero when EPIG is below what a label costs. Choose the exchange rate on purpose, and check it across seeds.

**SAM:** That's the episode. Thanks for listening to KQuity.

**JO:** See you on the next one.
