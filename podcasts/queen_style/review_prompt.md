I'm attaching an episode script from an 8-episode podcast series I'm producing for myself. Please review it critically: check its facts, judge the technical substance, add insight it's missing, and propose concrete revisions. Be blunt. I'd rather hear "this section is wrong" than get polite praise.

## Context

**The series.** It surveys research on modeling *individual* players' decision-making: predicting what a specific player will do in a given situation, π(a | s, player), and comparing players by those policies. The topics are:

1. Maia and Maia-2 (human move prediction in chess)
2. Per-player chess models and behavioral stylometry
3. Agent embeddings in multi-agent RL (Grover et al. 2018, Machine Theory of Mind, DRON)
4. Latent-style imitation learning (InfoGAIL, Wang et al. 2017, Hausman et al. 2017)
5. Sports player similarity, and style vs. role (Player Vectors, VAEP, HoopScouter)
6. Ghosting and counterfactual players (Le et al., expected possession value (EPV), Sandholtz & Bornn, ScoutGPT)
7. Style vs. preferences vs. skill (inverse RL for hockey, the hockey Goal Impact Metric (GIM), TrueSkill, adjusted plus-minus)
8. Comparing players by divergence between their policies

**Format.** Each episode is a two-host dialogue written for text-to-speech:
- MAYA explains the papers.
- DEV is a skeptical ML engineer.
- Lines look like `MAYA: ...` / `DEV: ...`, in plain spoken English, with no stage directions.
- Each episode runs about 2,800–3,500 words.
- A Sources list sits at the end.

**My problem, which the series is meant to inform.**
- **Data:** event logs from Killer Queen, a 5v5 arcade game. Each team has a queen, the main fighter, plus 4 workers who gather berries, ride a snail, or become warriors.
- **State:** mostly team-level counts (berries, eggs, warriors, snail position, maiden control, map) plus some game-history features. It does not include player positions on screen.
- **Base model:** a GRU over each game's sequence of states. It predicts win probability, the next event, and each player's next "intent", a coarse action class such as kill a worker, tag a speed or warrior gate, kill the queen, or die.
- **Queen embeddings:** I'm adding a small learned vector per queen (16-d, a few hundred queens with at least 50 games each), fine-tuning the GRU, and plan to cluster queens into styles.
- **Identity labels:** these come from logins and community annotations. Player ratings are also available.
- **Early result:** identity improves held-out log loss on queen intents only modestly. The research is at an early stage.

## What I want from you

1. **Fact-check.** List every claim about a paper that you believe is wrong, overstated or misattributed: numbers, authors, venues, years, methods, conclusions. For each one:
   - Say what the paper actually says.
   - Give a link to the source.
   - Mark whether you checked the paper itself or are working from memory. Please be honest about this; I'd rather get "unsure" than a confident guess.
   - Also flag correct facts that are presented in a misleading way, e.g. a rough attribution stated as causal, or a population-level result applied to individuals.
2. **Technical critique.** Point out places where the reasoning is weak or loose. Examples: mixing up metrics (accuracy, log loss, perplexity, calibration), conclusions the evidence doesn't support, methodological caveats the hosts missed, or DEV letting MAYA off too easily.
3. **Missing literature.** Name important papers or ideas the episode should mention or that contradict it, with one sentence each on why they matter. Only include work you're confident exists, and link it.
4. **Implications for my problem.** What should this episode's material change in my model design, experiments or evaluation? Prioritize ideas that are concrete and testable. Also tell me where the script's existing Killer Queen suggestions are wrong or naive.
5. **Revisions.** For your most important points, write replacement or inserted dialogue in the same `MAYA:` / `DEV:` format, and quote the exact line each one replaces. Keep the length roughly the same overall: if you add material, suggest what to cut.
6. **Listening quality.** Briefly note anything that's confusing when heard rather than read: dense numbers, jargon left undefined, exchanges that drag, or a weak opening or ending.

## How to structure your answer

- Start with your top 5 issues, ranked by severity (critical / important / minor).
- Then give the detailed sections in the order above.
- Skip anything you have nothing to say about.
- Don't rewrite the whole script.

[Attach: the episode script. Optionally also attach design_notes.md, which lists the experiment ideas drawn from all episodes, and ask for critique of it as well.]
