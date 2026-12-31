#!/usr/bin/env python3
"""Causality check of the online inputs of train_gru_fast.py: scramble every game after a cutoff time
(per-seat stat numerators / denominators and outcomes), rebuild, and require that every game before the cutoff gets
the same inputs (to 1e-8: past_rates' cumulative sums run over all players' rows sorted by player, so later rows of
other players change the rounding, ~1e-10; counts exactly): player_strength.past_rates, online_ridge's running-standardized stat columns, and its
logit and per-seat mean / sd / updates seen (with the chosen hyperparameters from pregame_online_f<k>.npz). Also checks
the holdout: scrambling the held-out games changes no other game's inputs.

usage: python state_seq/test_online_inputs.py [--fold 0]   (CPU, ~1 min, ~12 GB)
"""
import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import online_ridge as O  # noqa: E402
import player_strength as PS  # noqa: E402


def scrambled(D, sel, seed):
    D2 = copy.copy(D); rng = np.random.default_rng(seed)
    D2.num, D2.den = {}, {}
    for r in ('q', 'w'):
        ns = len(D.slots[r]); rows = np.repeat(sel, ns)
        D2.num[r] = D.num[r].copy(); D2.den[r] = D.den[r].copy()
        D2.num[r][rows] = rng.gamma(1.0, 2.0, D2.num[r][rows].shape)
        D2.den[r][rows] = rng.gamma(1.0, 2.0, D2.den[r][rows].shape)
    y = D.y.copy(); y[sel] = rng.integers(0, 2, sel.sum())
    return D2, y


def main():
    k = int(sys.argv[sys.argv.index('--fold') + 1]) if '--fold' in sys.argv else 0
    hp = tuple(np.load(os.path.join(HERE, 'cache_scale', 'queens', 'all', f'pregame_online_f{k}.npz'))['hp'])
    D = O.load_data()
    hide = D.gid % 5 == k
    base = O.prepare(k, D=D); r0 = O.run(base, *hp, keep=True)
    R0 = PS.past_rates(D, 5.0, hide)
    ok = True
    for name, sel, keep in (('after the median time', D.era > np.median(D.era), lambda: D.era <= np.median(D.era)),
                            ('held-out games', hide, lambda: ~hide)):
        if not sel.any():   # --fold 5 (train_gru_fast --folds full): nothing is held out
            print(f'scramble {name}: none (nothing held out)'); continue
        before = keep()
        D2, y2 = scrambled(D, sel, 1)
        S2 = O.prepare(k, D=D2, y=y2); r2 = O.run(S2, *hp, keep=True)
        R2 = PS.past_rates(D2, 5.0, hide)
        diff = {'past_rates ' + r: np.abs(R0[r][before] - R2[r][before]).max() for r in ('q', 'w')}
        diff['stat columns'] = np.abs(base['X'][before] - S2['X'][before]).max()
        diff.update({'online ridge ' + c: np.abs(r0[c][before] - r2[c][before]).max() for c in ('logit', 'u', 'sd')})
        checks = {c: v < 1e-8 for c, v in diff.items()}
        checks['online ridge n_seen (exact)'] = np.array_equal(r0['n_seen'][before], r2['n_seen'][before])
        changed = float(np.abs(r0['logit'][sel] - r2['logit'][sel]).max())
        print(f'scramble {name} ({sel.sum()} games): ' + ', '.join(
            f'{c} {"same" if v else "CHANGED"}' + (f' (max {diff[c]:.1e})' if c in diff else '') for c, v in checks.items())
              + f'; max change of the scrambled games\' own logits {changed:.3f} (0 expected for held-out games: a game\'s own stats and outcome never enter its own inputs)')
        ok &= all(checks.values())
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
