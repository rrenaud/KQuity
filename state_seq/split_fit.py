#!/usr/bin/env python3
"""Run queen_style.py or player_style.py training on a subset of the game parts, for disjoint-data stability checks.

Games are split into FOLDS = 5 parts by game_id % 5. Normally fold k trains on the other four parts. Here, with
--parts 0,1, fold k trains only on parts {0, 1} (minus their early-stopping games, (game_id // 5) % 10 == 0, which
stay within the same parts) and tests on part k as usual. The pretrained GRU is still runs/<init-tag>/ne+in+end_f<k>.pt
(trained on all parts except k), so two fits on disjoint parts share that trunk but not the data their embeddings
and fine-tuning see.

usage: python state_seq/split_fit.py --parts 0,1 queen_style --tag queens_half01 --folds 4 ...
       python state_seq/split_fit.py --parts 0,1 player_style --tag players_half01 --folds 4 ...
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queen_style as QS  # noqa: E402


def main():
    argv = sys.argv[1:]
    assert argv[0] == '--parts', __doc__
    parts = [int(x) for x in argv[1].split(',')]
    mod, rest = argv[2], argv[3:]

    def fold(self, k):
        gid = self.gid.astype(np.int64)
        test = gid % QS.FOLDS == k
        assert k not in parts
        inp = np.isin(gid % QS.FOLDS, parts) & ~test
        es = inp & ((gid // QS.FOLDS) % 10 == 0)
        return np.flatnonzero(inp & ~es), np.flatnonzero(es), np.flatnonzero(test)

    QS.Pool.fold = fold
    print(f'split_fit: training parts {parts} (game_id % {QS.FOLDS})', flush=True)
    if mod == 'queen_style':
        QS.main(rest)
    elif mod == 'player_style':
        import player_style as PS
        PS.main(rest)
    else:
        raise SystemExit(f'unknown module {mod}')


if __name__ == '__main__':
    main()
