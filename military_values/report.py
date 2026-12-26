#!/usr/bin/env python3
"""Tables for the military piece values dashboard, one JSON file per table.

Reads the per-kill records that compute.py caches (military_values/_cache/kills*.npz) and writes
{rows, meta} JSON files, meta carrying this script's and its helpers' source. Value is the win
probability, in percentage points (pp), that a team loses when its piece dies, averaged over travel
tournament games (weekend events with >= 16 teams).

  rule_card      the card value of each piece, rounded from the measured values, and on Twilight
  warrior_count  pp lost when a warrior dies, by how many warriors its team had
  queen_lives    pp lost when a queen dies, by which life it was

Usage:
  python -m military_values.report [--out military_values/_cache/report]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from military_values.analysis import LABEL, MAPS, PIECES, load_kills, travel_game_ids, value_table

HERE = os.path.dirname(os.path.abspath(__file__))

# The rule card, rounded by hand from the measured values (pp). Twilight is the one map that breaks
# the pattern: the queen is worth less there and every other piece about half a point more.
CARD = {'queen': 15, 'speed_warrior': 8, 'vanilla_warrior': 5, 'speed_drone': 4, 'drone': 1}
TWILIGHT_QUEEN = 12
TWILIGHT_OTHERS = 0.5


def r(x, nd=2):
    return round(float(x), nd)


def rule_card(travel):
    measured = value_table(travel, n_boot=1).wp_lost_pp
    twilight = value_table(travel[travel['map'] == MAPS.index('twilight')], n_boot=1).wp_lost_pp
    return [{'piece': LABEL[p], 'card': CARD[p],
             'card_twilight': TWILIGHT_QUEEN if p == 'queen' else CARD[p] + TWILIGHT_OTHERS,
             'measured': r(measured[p]), 'measured_twilight': r(twilight[p])} for p in PIECES]


def warrior_count(travel):
    w = travel[travel.victim.isin([1, 2])].copy()
    w['key'] = w.piece.astype(str) + '|' + w.victim_warriors.astype(str)
    rows = []
    for key, t in value_table(w, by='key', n_boot=1).iterrows():
        piece, n = key.split('|')
        rows.append({'piece': LABEL[piece], 'warriors': int(n), 'pp_lost': r(t.wp_lost_pp)})
    return sorted(rows, key=lambda x: (x['piece'], x['warriors']))


def queen_lives(travel):
    q = travel[travel.victim == 0]
    rows = []
    for lives_left, t in value_table(q, by='victim_eggs', n_boot=1, ref='queen').iterrows():
        rows.append({'life': {2: 'First', 1: 'Second', 0: 'Last'}[int(lives_left)],
                     'lives_left': int(lives_left), 'pp_lost': r(t.wp_lost_pp)})
    return sorted(rows, key=lambda x: -x['lives_left'])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(HERE, '_cache', 'report'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    travel = load_kills('kills_unfiltered').merge(travel_game_ids(min_teams=16), on='game_id')
    tables = {'rule_card': rule_card(travel), 'warrior_count': warrior_count(travel),
              'queen_lives': queen_lives(travel)}
    code = [{'label': name, 'value': open(os.path.join(HERE, name)).read(), 'type': 'code', 'lang': 'python'}
            for name in ('report.py', 'analysis.py', 'compute.py')]
    meta = code + [{'label': 'Input', 'value': 'military_values/_cache/kills_unfiltered.npz (compute.py), '
                                               'KQ_hivemind_data game.csv and tournament_clustering.json'}]
    for name, rows in tables.items():
        with open(os.path.join(args.out, f'{name}.json'), 'w') as f:
            json.dump({'rows': rows, 'meta': meta + [{'label': 'Table', 'value': name}]}, f)
        print(name, rows)


if __name__ == '__main__':
    main()
