#!/usr/bin/env python3
"""Cut results_generalization.json by eval set and by pregame player skill.

Skill of a game = mean pregame mu over its 10 seats (KQTrueSkill production rater,
cache/pregame_ratings.parquet from player_ratings/kqtrueskill_pregame.py). Only rated games
(full or partial logins, tournaments) have it. All held-out eval games with a rating are pooled
and split into skill quartiles. Loss is per state, summed over games then divided.

    python temporal_quality/skill_breakdown.py   # -> results_generalization.md
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, 'results_generalization.json')))
runs, ev_ids = res['runs'], res['eval_game_ids']
pr = pd.read_parquet(os.path.join(HERE, 'cache/pregame_ratings.parquet')).set_index('game_id')
mu_cols = [c for c in pr.columns if c.endswith('_mu')]
anon_cols = [c for c in pr.columns if c.endswith('_anon')]
skill = pr[mu_cols].mean(axis=1)
known = 10 - pr[anon_cols].sum(axis=1)

# per-game table: (eval set, game) -> loss sum / n for each arm
arms = sorted({r['arm'] for r in runs.values()}, key=lambda a: (a != 'current_preferred', a))
rows = []
for es, ids in ev_ids.items():
    for i, g in enumerate(ids):
        rows.append((es, g, i))
G = pd.DataFrame(rows, columns=['set', 'game_id', 'i'])
G['skill'] = skill.reindex(G.game_id).to_numpy()
G['known'] = known.reindex(G.game_id).to_numpy()
rated = G[G.skill.notna() & (G.known >= 6)].copy()
rated['q'] = pd.qcut(rated.skill, 4, labels=['Q1 lowest', 'Q2', 'Q3', 'Q4 highest'])


def loss(run, sub):
    s = n = 0.0
    for es, part in sub.groupby('set'):
        e = run['eval'][es]
        s += np.take(e['game_ll_sum'], part.i).sum(); n += np.take(e['game_ll_n'], part.i).sum()
    return s / n


def table(cols):
    """cols: name -> DataFrame subset of G. Returns mean over seeds (milli-nats vs current) and se."""
    out = {}
    cur = runs['current_preferred']
    base = {c: loss(cur, sub) for c, sub in cols.items()}
    for a in arms:
        rs = [r for r in runs.values() if r['arm'] == a]
        row = {}
        for c, sub in cols.items():
            v = [1000 * (loss(r, sub) - base[c]) for r in rs]
            row[c] = (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, len(v))
        out[a] = row
    return out, base


def md(title, out, base, cols):
    lines = [f'### {title}', '', '| arm | ' + ' | '.join(cols) + ' |', '|---|' + '---:|' * len(cols)]
    lines.append('| current_preferred (absolute) | ' + ' | '.join(f'{base[c]:.5f}' for c in cols) + ' |')
    for a, row in out.items():
        if a == 'current_preferred':
            continue
        lines.append(f'| {a} | ' + ' | '.join(f'{row[c][0]:+.2f} ± {row[c][1]:.2f}' for c in cols) + ' |')
    return '\n'.join(lines) + '\n'


sets = {es: G[G.set == es] for es in ['late_tourn', 'tourn', 'competitive', 'casual']}
o1, b1 = table(sets)
qs = {str(q): rated[rated.q == q] for q in rated.q.cat.categories}
o2, b2 = table(qs)
tq = rated[rated.set.isin(['tourn', 'late_tourn'])]
nq = rated[~rated.set.isin(['tourn', 'late_tourn'])]
o3, b3 = table({'rated tournament': tq, 'rated non-tournament': nq})

counts = (f'Eval games: ' + ', '.join(f'{k} {len(v):,}' for k, v in sets.items()) +
          f'. Rated (>=6 known seats): {len(rated):,}; skill quartile edges (mean mu): '
          + ', '.join(f'{x:.3f}' for x in rated.skill.quantile([.25, .5, .75])) + '.')
text = ('# Generalization: held-out days, skill, instance weighting\n\n'
        'Delta log loss vs `current_preferred_model.mdl`, milli-nats, mean ± se over seeds. Negative = better.\n'
        'Note: the current model was trained without the held-out-day split, so it may have seen eval-day games '
        '(late_tourn excepted); that favors it.\n\n' + counts + '\n\n'
        + md('By eval set', o1, b1, list(sets)) + '\n'
        + md('By pregame skill quartile (all rated held-out games)', o2, b2, list(qs)) + '\n'
        + md('Rated games, tournament vs not', o3, b3, ['rated tournament', 'rated non-tournament']))
open(os.path.join(HERE, 'results_generalization.md'), 'w').write(text)
print(text)
