#!/usr/bin/env python3
"""Which feature groups cover for each other: run.py's pair_<a>+<b> arms (two groups left out together) -> pairs.json.

extra = cost of losing both - cost of losing a - cost of losing b, paired by seed and game on the fresh tournament games.
Above zero: each group was hiding part of the other's value. Same intervals as analyze.py; `clear` = Benjamini-Hochberg 5%.
"""
import json, math
from pathlib import Path
import numpy as np
from analyze import HERE, G as GAMES, boot_se, TQ95
from run import PAIR, G
P, R = HERE / 'runs_pairs', HERE / 'runs'; cl = GAMES['tourn']['cl']; load = lambda d, a, s: 1e3 * np.load(d / f'{a}_s{s}.npz')['tourn'].astype(float)

def est(D):
    m = D.mean(1); g = boot_se(D.mean(0), cl); n = len(m); return dict(d=float(m.mean()), h=float(np.hypot(1.96 * g, TQ95.get(n, 2.) * m.std(ddof=1) / n ** .5)) if n > 1 else float(1.96 * g), seeds=n)

rows = []
for i, a in enumerate(PAIR):
    for b in PAIR[i + 1:]:
        ss = [s for s in range(3) if (P / f'pair_{a}+{b}_s{s}.json').exists()]
        if not ss: print('missing', a, b); continue
        Z = {k: np.array([load(d, k, s) for s in ss]) for d, k in ((R, 'ref'), (R, 'loo_' + a), (R, 'loo_' + b), (P, f'pair_{a}+{b}'))}; r, la, lb, both = Z.values()
        q = dict(a=a, b=b, both=est(both - r), la=est(la - r), lb=est(lb - r), extra=est(both - la - lb + r), a_given_b=est(both - lb), b_given_a=est(both - la)); q['p'] = math.erfc(abs(q['extra']['d']) / (q['extra']['h'] / 1.96) / 2 ** .5); rows.append(q)
o = np.argsort([q['p'] for q in rows]); ok = [i for i, j in enumerate(o) if rows[j]['p'] <= .05 * (i + 1) / len(rows)]; keep = set(o[:max(ok) + 1]) if ok else set()
for j, q in enumerate(rows): q['clear'] = j in keep
mil = np.array([load(R, 'loo_military', s).mean() - load(P, 'pair_wings_all+speed_all', s).mean() for s in range(3) if (P / f'pair_wings_all+speed_all_s{s}.json').exists()]); print('same columns as loo_military, difference:', mil)
for q in sorted(rows, key=lambda q: -q['extra']['d']): print(f"{q['a']:>15s} {q['b']:<15s} S{q['both']['seeds']} both {q['both']['d']:6.2f} = {q['la']['d']:6.2f} + {q['lb']['d']:6.2f} + extra {q['extra']['d']:6.2f} ±{q['extra']['h']:.2f} {'*' if q['clear'] else ''}")
json.dump(dict(groups=PAIR, rows=rows), open(HERE / 'pairs.json', 'w'), indent=1)
