rebuilt model's training data: 19,120 famine states from 2,626 of 199,822 games (0.56% of 3,390,567 states, before symmetry augmentation)

### holdouts: 2,072 games, 874,008 states

| states | n states | n games | legacy logloss | previous logloss | fixed logloss | fixed_ver logloss | rebuilt logloss | brier (rebuilt) | acc (rebuilt) |
|---|---|---|---|---|---|---|---|---|---|
| berries_avail == 0 (famine) | 14,174 | 98 | 0.5209 | 0.5154 | 0.5247 | 0.5185 | 0.5206 | 0.1746 | 0.7481 |
| 1-5 berries left | 16,586 | 183 | 0.5081 | 0.5169 | 0.5106 | 0.5093 | 0.5121 | 0.1716 | 0.7339 |
| all states | 874,008 | 2,072 | 0.5643 | 0.5656 | 0.5643 | 0.5641 | 0.5641 | 0.1934 | 0.6915 |

- famine states, rebuilt - previous: +0.0052 log loss [-0.0158, +0.0279] (95% CI over games)
- famine states, fixed - legacy: +0.0038 log loss [-0.0118, +0.0191] (95% CI over games)
- famine states, fixed_ver - fixed: -0.0062 log loss [-0.0129, +0.0013] (95% CI over games)

### tail: 94,009 games, 10,946,498 states

| states | n states | n games | legacy logloss | previous logloss | fixed logloss | fixed_ver logloss | rebuilt logloss | brier (rebuilt) | acc (rebuilt) |
|---|---|---|---|---|---|---|---|---|---|
| berries_avail == 0 (famine) | 4,794 | 145 | 0.6305 | 0.6182 | 0.6057 | 0.6077 | 0.5939 | 0.2050 | 0.6596 |
| 1-5 berries left | 8,904 | 326 | 0.6008 | 0.6018 | 0.5844 | 0.5841 | 0.5702 | 0.1950 | 0.6844 |
| all states | 10,946,498 | 94,009 | 0.5722 | 0.5724 | 0.5721 | 0.5722 | 0.5724 | 0.1962 | 0.6913 |

- famine states, rebuilt - previous: -0.0243 log loss [-0.0514, +0.0036] (95% CI over games)
- famine states, fixed - legacy: -0.0248 log loss [-0.0486, -0.0035] (95% CI over games)
- famine states, fixed_ver - fixed: +0.0020 log loss [-0.0130, +0.0165] (95% CI over games)

### tourn2026: 141 games, 59,246 states

| states | n states | n games | legacy logloss | previous logloss | fixed logloss | fixed_ver logloss | rebuilt logloss | brier (rebuilt) | acc (rebuilt) |
|---|---|---|---|---|---|---|---|---|---|
| berries_avail == 0 (famine) | 1,054 | 7 | 0.4836 | 0.4700 | 0.4602 | 0.4409 | 0.4580 | 0.1472 | 0.7732 |
| 1-5 berries left | 1,134 | 10 | 0.3389 | 0.3481 | 0.3379 | 0.3303 | 0.3312 | 0.0942 | 0.8915 |
| all states | 59,246 | 141 | 0.5817 | 0.5833 | 0.5812 | 0.5806 | 0.5805 | 0.2001 | 0.6753 |

- famine states, rebuilt - previous: -0.0120 log loss [-0.0760, +0.0351] (95% CI over games)
- famine states, fixed - legacy: -0.0235 log loss [-0.0783, +0.0167] (95% CI over games)
- famine states, fixed_ver - fixed: -0.0192 log loss [-0.0481, +0.0059] (95% CI over games)

### tourn_old: 693 games, 322,406 states

| states | n states | n games | legacy logloss | previous logloss | fixed logloss | fixed_ver logloss | rebuilt logloss | brier (rebuilt) | acc (rebuilt) |
|---|---|---|---|---|---|---|---|---|---|
| berries_avail == 0 (famine) | 6,070 | 38 | 0.4725 | 0.4575 | 0.4768 | 0.4659 | 0.4545 | 0.1472 | 0.7954 |
| 1-5 berries left | 5,602 | 62 | 0.5623 | 0.5761 | 0.5511 | 0.5493 | 0.5426 | 0.1874 | 0.6674 |
| all states | 322,406 | 693 | 0.5668 | 0.5680 | 0.5662 | 0.5660 | 0.5657 | 0.1940 | 0.6913 |

- famine states, rebuilt - previous: -0.0031 log loss [-0.0317, +0.0260] (95% CI over games)
- famine states, fixed - legacy: +0.0043 log loss [-0.0240, +0.0278] (95% CI over games)
- famine states, fixed_ver - fixed: -0.0109 log loss [-0.0191, -0.0035] (95% CI over games)

### wide2026: 1,238 games, 492,356 states

| states | n states | n games | legacy logloss | previous logloss | fixed logloss | fixed_ver logloss | rebuilt logloss | brier (rebuilt) | acc (rebuilt) |
|---|---|---|---|---|---|---|---|---|---|
| berries_avail == 0 (famine) | 7,050 | 53 | 0.5681 | 0.5720 | 0.5756 | 0.5753 | 0.5868 | 0.2023 | 0.7035 |
| 1-5 berries left | 9,850 | 111 | 0.4967 | 0.5026 | 0.5074 | 0.5071 | 0.5155 | 0.1715 | 0.7535 |
| all states | 492,356 | 1,238 | 0.5606 | 0.5619 | 0.5610 | 0.5609 | 0.5610 | 0.1922 | 0.6936 |

- famine states, rebuilt - previous: +0.0148 log loss [-0.0181, +0.0487] (95% CI over games)
- famine states, fixed - legacy: +0.0075 log loss [-0.0108, +0.0265] (95% CI over games)
- famine states, fixed_ver - fixed: -0.0003 log loss [-0.0122, +0.0118] (95% CI over games)

### Does the model use the feature at famine states?

Famine states re-scored with berries_avail set to 35/70 instead of 0 (mean absolute change in P(win)):

- tail: n=4,794; previous 0.0078 (max 0.129); rebuilt 0.0603 (max 0.319)
- tourn2026: n=1,054; previous 0.0062 (max 0.117); rebuilt 0.0316 (max 0.184)
- tourn_old: n=6,070; previous 0.0104 (max 0.135); rebuilt 0.0416 (max 0.310)
- wide2026: n=7,050; previous 0.0079 (max 0.124); rebuilt 0.0480 (max 0.279)
