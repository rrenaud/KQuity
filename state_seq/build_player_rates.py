#!/usr/bin/env python3
"""Per game and seat of the queen cache, each known player's shrunk stat rates from their earlier visible games only
(player_strength.past_rates), for train_gru_fast.py --rates.

Fold K's games (game_id % 5 == K) are held out: their stats never count toward anyone's rates. The population rate and
the prior size are running values over the earlier visible games, so no value depends on a later game.

Writes <cache>/all/player_rates_online_fK.npz: q (G, 2, 43) and w (G, 8, 58) float32 (seats in slot order: blue first;
the last column is log1p(earlier games in the role); unknown seats 0), known_q (G, 2), known_w (G, 8) bool (a
logged-in player), names_q, names_w, gid, fold.

usage: python state_seq/build_player_rates.py [--fold K]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import online_ridge as O  # noqa: E402
import player_strength as PS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fold', type=int, default=0)
    k = ap.parse_args().fold
    D = O.load_data()
    R = PS.past_rates(D, 5.0, D.gid % 5 == k)
    np.savez(os.path.join(O.CACHE, 'all', f'player_rates_online_f{k}.npz'), q=R['q'].astype(np.float32),
             w=R['w'].astype(np.float32), known_q=D.P[:, PS.QSLOT] >= 0, known_w=D.P[:, PS.WSLOT] >= 0,
             names_q=np.array(D.names['q'] + ['q exp']), names_w=np.array(D.names['w'] + ['w exp']), gid=D.gid, fold=k)
    print({r: R[r].shape for r in R})


if __name__ == '__main__':
    main()
