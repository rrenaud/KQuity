"""Build the inputs for martingale_calibration.py (the marimo notebook).

Trains a stand-in KQuity win-probability model with kq-rs and writes per-state
predictions for each evaluation set as ``WORK/<name>_{pred,game_ids,labels,timestamps}.npy``.

Sets (all disjoint from the training games):
    unseen   quality-filtered games ranked just below the training cut
    tail     the lowest-scoring games of the quality-filtered pool
    tourn    late_tournament_games holdout
    tourn26  late_tournament_games_2026 wide holdout
    hmmatch  games in kq_stream_highlights' HiveMind event cache that are in the
             quality-filtered pool but not in training (scored by both models)

With ``--model`` an existing model (e.g. current_preferred_model.mdl) is used
instead of training a stand-in. Its training set is unknown, so then only the
two tournament holdouts are guaranteed unseen.

Inputs (defaults assume sibling checkouts next to this repo):
    --hivemind-data  rrenaud/KQ_hivemind_data, with these files checked out:
                     quality_filtered/encoded/all_games.kqg
                     late_tournament_games/encoded/all_games.kqg
                     late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg
    --highlights     rrenaud/kq_stream_highlights, with cache/game_events checked out

Example:
    (cd kq-rs && cargo build --release --workspace)
    python martingale_analysis/prepare_inputs.py
    marimo edit martingale_analysis/martingale_calibration.py
"""

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from packed_games import read_game_ids, read_packed_games, write_packed_games  # noqa: E402


def subset(src: str, ids: set[int], dst: str) -> int:
    """Write the games of src whose id is in ids to dst, keeping src's order."""
    entries = [(g, b) for g, b in read_packed_games(src) if g in ids]
    write_packed_games(entries, dst)
    return len(entries)


def hivemind_game_ids(highlights: str) -> set[int]:
    ids = set()
    for f in glob.glob(os.path.join(highlights, 'cache/game_events/*.jsonl')):
        with open(f) as fh:
            first = fh.readline()
        if first:
            ids.add(int(json.loads(first)['game_id']))
    return ids


def run(cmd: list[str]) -> None:
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hivemind-data', default=os.path.join(os.path.dirname(REPO), 'KQ_hivemind_data'))
    ap.add_argument('--highlights', default=os.path.join(os.path.dirname(REPO), 'kq_stream_highlights'))
    ap.add_argument('--work', default=os.environ.get('KQ_MARTINGALE_WORK', os.path.join(REPO, 'martingale_analysis', 'work')))
    ap.add_argument('--kq', default=os.path.join(REPO, 'kq-rs', 'target', 'release', 'kq'))
    ap.add_argument('--model', help='score with this model instead of training a stand-in')
    ap.add_argument('--train-games', type=int, default=60000,
                    help='top quality-filtered games to train on (60k with --drop 0.5 fits in 15 GB RAM)')
    ap.add_argument('--drop', type=float, default=0.5)
    ap.add_argument('--eval-games', type=int, default=10000, help='size of the unseen and tail sets')
    a = ap.parse_args()

    qf = os.path.join(a.hivemind_data, 'quality_filtered/encoded/all_games.kqg')
    tourn = os.path.join(a.hivemind_data, 'late_tournament_games/encoded/all_games.kqg')
    tourn26 = os.path.join(a.hivemind_data, 'late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg')
    for f in (qf, tourn, tourn26):
        if not os.path.exists(f):
            sys.exit(f'missing {f}: check it out from KQ_hivemind_data (see --help)')
    os.makedirs(a.work, exist_ok=True)

    holdout = set(read_game_ids(tourn).tolist()) | set(read_game_ids(tourn26).tolist())
    pool = [g for g in read_game_ids(qf).tolist() if g not in holdout]  # sorted by quality, best first
    train = set(pool[:a.train_games])
    rest = pool[a.train_games:]
    hm_ids = hivemind_game_ids(a.highlights)
    if not hm_ids:
        sys.exit(f'no HiveMind event cache under {a.highlights}/cache/game_events')

    sets = {
        'unseen': set(rest[:a.eval_games]),
        'tail': set(rest[-a.eval_games:]),
        'hmmatch': {g for g in rest if g in hm_ids},
    }
    files = {'tourn': tourn, 'tourn26': tourn26}
    for name, ids in sets.items():
        files[name] = os.path.join(a.work, f'{name}.kqg')
        print(f'{name}: {subset(qf, ids, files[name]):,} games', flush=True)

    model = a.model
    if model is None:
        model = os.path.join(a.work, 'standin.mdl')
        train_kqg = os.path.join(a.work, 'train.kqg')
        print(f'train: {subset(qf, train, train_kqg):,} games', flush=True)
        run([a.kq, 'train', '--bin', train_kqg, '--holdout', tourn, '--drop', str(a.drop),
             '--symmetry-augment', '--leaves', '100', '--trees', '100',
             '--out', model, '--metrics-json', os.path.join(a.work, 'standin_metrics.json')])
        os.remove(train_kqg)

    for name, f in files.items():
        run([a.kq, 'predict', '--model', model, '--bin', f, '--out', os.path.join(a.work, name)])
    n = {name: len(np.unique(np.load(os.path.join(a.work, f'{name}_game_ids.npy')))) for name in files}
    print('scored games:', n)


if __name__ == '__main__':
    main()
