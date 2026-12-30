"""The causal split: train on games before CUT, test on games from it on (the numbers page's own cutoff)."""
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CUT = float(np.datetime64('2026-01-16T10:00:00', 's').astype('int64'))   # 2 AM Pacific: between two nights of play
_S = {}


def start(gid):
    """Start time (unix seconds) of each game."""
    if not _S:
        g = np.load(os.path.join(HERE, 'cache_scale', 'sessions', 'games.npz')); o = np.argsort(g['game_id'])
        _S['id'], _S['t'] = g['game_id'][o], g['start'][o]
    i = np.searchsorted(_S['id'], gid); assert (_S['id'][i] == gid).all()
    return _S['t'][i]
