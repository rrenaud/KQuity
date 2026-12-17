"""Materialize the game pools for the active-learning test once, so runs only train and score.

Groups (disjoint by game id):
    qf      random quality-filtered games: base training sets and most of the candidate pool
    rej     logged-in games the quality filter rejected: the low-quality part of the pool
    target  late_tournament_games: the distribution EPIG aims at
    eval    late_tournament_games_2026 wide holdout: scored, never used for selection

Writes WORK/al_cache.npz with states, labels, per-game offsets, ids and groups.
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from event_codec import materialize_entries  # noqa: E402
from packed_games import read_game_ids, read_packed_games  # noqa: E402

DATA = os.path.join(os.path.dirname(REPO), 'KQ_hivemind_data')
WORK = os.path.join(REPO, 'leaf_embedding', 'work')


def load(path, ids=None):
    ent = [(g, b) for g, b in read_packed_games(path) if ids is None or g in ids]
    s, y, g, _ = materialize_entries(ent)
    return s, y, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-qf', type=int, default=40000)
    ap.add_argument('--n-rej', type=int, default=8000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(WORK, exist_ok=True)

    tgt = os.path.join(DATA, 'late_tournament_games/encoded/all_games.kqg')
    ev = os.path.join(DATA, 'late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg')
    qf = os.path.join(DATA, 'quality_filtered/encoded/all_games.kqg')
    li = os.path.join(DATA, 'logged_in_games/encoded/all_games.kqg')
    tgt_ids = set(read_game_ids(tgt).tolist())
    ev_ids = set(read_game_ids(ev).tolist()) - tgt_ids
    hold = tgt_ids | ev_ids
    qf_all = read_game_ids(qf)
    qf_set = set(qf_all.tolist())
    qf_ids = set(rng.choice([g for g in qf_all.tolist() if g not in hold], a.n_qf, replace=False).tolist())
    rej_all = [g for g in read_game_ids(li).tolist() if g not in qf_set and g not in hold]
    rej_ids = set(rng.choice(rej_all, min(a.n_rej, len(rej_all)), replace=False).tolist())

    parts = []
    for name, path, ids in [('qf', qf, qf_ids), ('rej', li, rej_ids), ('target', tgt, None), ('eval', ev, ev_ids)]:
        s, y, g = load(path, ids)
        parts.append((name, s, y, g))
        print(name, len(np.unique(g)), 'games', len(s), 'states', flush=True)

    S = np.concatenate([p[1] for p in parts]).astype(np.float32)
    Y = np.concatenate([p[2] for p in parts]).astype(np.int8)
    G = np.concatenate([p[3] for p in parts])
    grp_of_state = np.concatenate([np.full(len(p[1]), i, np.int8) for i, p in enumerate(parts)])
    starts = np.flatnonzero(np.r_[True, (G[1:] != G[:-1]) | (grp_of_state[1:] != grp_of_state[:-1])])
    offsets = np.r_[starts, len(G)]
    np.savez(os.path.join(WORK, 'al_cache.npz'), states=S, labels=Y, offsets=offsets,
             game_ids=G[starts], groups=grp_of_state[starts], group_names=np.array([p[0] for p in parts]))
    print('saved', len(starts), 'games', len(S), 'states')


if __name__ == '__main__':
    main()
