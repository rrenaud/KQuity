#!/usr/bin/env python3
"""Warmup-aware quality classifier: the self-distilled bagged ensemble with warmups taken out of its positives.

Tournament warmups (everyone grabs a gate and goes for the queen; ~55 s, 3 queen kills, no berries) pass
the current quality filter: they are logged in and look competitive. A warmup classifier trained on
HiveMind's match records (KQTrueSkill scripts/warmup_classifier.py; copied to warmup/warmup_model.lgb)
flags them: at its 0.1%-false-alarm cut it calls 1.1% of logged-in games and 0.9% of the quality-filtered
set warmups.

Pipelines (each: a single model on unfiltered vs logged-in games, then self-distillation as in
train_quality_classifier.run_self_distill: >=9-login positives minus the single model's bottom 10%, plus
its top 2,000 8-login games, then an ensemble of bagged models):

  baseline        as today: FEATURE_COLUMNS.
  drop warmups    positives the warmup model flags (p > its 0.1%-false-alarm cut) are left out.
  + gate kinds    drop warmups, and warrior/speed-gate tag counts as two extra features.
  + as negatives  + gate kinds, and the flagged logged-in games join the negatives.

Each is cut at 99% (and 95%) recall on the late tournament games, as today. Reported per pipeline, mean
+/- std over --seeds runs: unfiltered eval games passing (lower is better), logged-in games passing, and
the golden labels from HiveMind's match records (warmup/labels.csv): warmups (the first game of a match
with more games than its score) passing, and real tournament games (matches that add up) passing.
Golden-labeled games are kept out of training.

Result: halves warmup leakage, but too few warmups for a rebuild to be worth it; not shipped (see the
report's verdict, warmup_aware_report.md).

Feature tables are cached in quality_cache/*_wa.parquet. Games KQuity's parser can't take (bonus maps,
no gamestart or victory) are left out before features are computed.

Usage (from repo root):
    python -m game_quality_classifier.warmup_aware [--seeds 3] [--bags 5] [--jobs 4]
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import os
import pathlib
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from .game_quality_features import FEATURE_COLUMNS, compute_quality_features
from .train_quality_classifier import (CACHE_DIR, DEFAULT_SIZE, LOGGED_IN_PATH, REPO_ROOT, TOURNAMENT_PATH,
                                       UNFILTERED_EVAL_PATH, UNFILTERED_PATH, train_and_evaluate)

HERE = pathlib.Path(__file__).parent
WARMUP_DIR = HERE / 'warmup'
STANDARD_MAPS = {'map_day', 'map_night', 'map_dusk', 'map_twilight'}
GATE_COLS = ['wings_tags', 'speed_tags']
REPORT = HERE / 'warmup_aware_report.md'
# KQTrueSkill scripts/warmup_classifier.py's recipe, used to retrain the warmup model on half the golden labels
WARMUP_PARAMS = {'objective': 'binary', 'learning_rate': 0.03, 'num_leaves': 15, 'min_child_samples': 20,
                 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 1.0, 'verbose': -1}
WARMUP_ROUNDS = 300

VERDICT = [
    '## Verdict: not shipped', '',
    'Negative result for practical purposes. The method works: using warmup-flagged logged-in games as negatives '
    'halves the warmups getting through the filter, out of sample, with no measurable cost elsewhere. But there are '
    'too few warmups for it to matter. About 0.9% of the current quality-filtered set (275k games) is flagged by '
    'the warmup model, and only 0.18% (496 games) lacks a warrior-gate tag. Halving that removes about 1,000 games, '
    'under 0.5% of the set. KQTrueSkill already drops warmups from its ratings with rule-based checks, and dropping '
    'them there moved rating log loss by about -0.0001. A rebuild (retrain, rescore 1.1M games, regenerate what '
    'reads the quality set) is not worth that. quality_filtered/ stays on the current model.', '',
    'Revisit if a downstream model turns out to be sensitive to short queen-rush games: the "+ as negatives" '
    'pipeline below is the one to use. The gate-kind features add nothing clear, and dropping warmups from the '
    'positives alone is not enough.', '']


def gate_kinds(ev: pd.DataFrame) -> pd.DataFrame:
    """Warrior- and speed-gate tags per game: blessMaiden at a maiden_wings / maiden_speed gate."""
    info = json.loads((pathlib.Path(REPO_ROOT) / 'map_structure_info.json').read_text())
    kind = {m: {(x, y): k for k, x, y in v['maiden_info']} for m, v in info.items()}
    maps = ev[ev.event_type == 'mapstart'].drop_duplicates('game_id').set_index('game_id')['values']
    maps = maps.str.strip('{}').str.split(',').str[0]
    b = ev[ev.event_type == 'blessMaiden'].copy()
    xy = b['values'].str.strip('{}').str.split(',')
    pos = list(zip(xy.str[0].astype(int), xy.str[1].astype(int)))
    b['kind'] = [kind.get(maps.get(g, ''), {}).get(p, '') for g, p in zip(b.game_id, pos)]
    t = b.groupby('game_id').kind.agg(wings_tags=lambda s: (s == 'maiden_wings').sum(),
                                      speed_tags=lambda s: (s == 'maiden_speed').sum())
    return t.reindex(maps.index, fill_value=0)


def parseable(ev: pd.DataFrame) -> pd.DataFrame:
    """Only games on a standard map with a gamestart and a victory (what preprocess can normalize)."""
    ev = ev.sort_values(['game_id', 'id'])
    ms = ev[ev.event_type == 'mapstart'].groupby('game_id')['values'].first().str.strip('{}').str.split(',').str[0]
    has = ev.groupby('game_id').event_type.agg(lambda t: {'gamestart', 'victory'} <= set(t))
    keep = set(ms[ms.isin(STANDARD_MAPS)].index) & set(has[has].index)
    return ev[ev.game_id.isin(keep) & (ev.event_type != 'disconnectHivemind')]


def features_of(ev: pd.DataFrame) -> pd.DataFrame:
    ev = parseable(ev)
    if ev.empty:
        return pd.DataFrame()
    with tempfile.NamedTemporaryFile(suffix='.csv.gz') as tmp:
        ev.to_csv(tmp.name, index=False, compression={'method': 'gzip', 'compresslevel': 1})
        with contextlib.redirect_stdout(io.StringIO()):
            f = compute_quality_features(tmp.name)
    if f.empty:
        return f
    f = f.merge(gate_kinds(ev), left_on='game_id', right_index=True, how='left')
    f[GATE_COLS] = f[GATE_COLS].fillna(0)
    return f


def _file_features(args: tuple[str, frozenset | None]) -> pd.DataFrame:
    path, want = args
    os.chdir(REPO_ROOT)  # map_structure reads its JSON from the working directory
    ev = pd.read_csv(path, dtype={'values': str})
    if want is not None:
        ev = ev[ev.game_id.isin(want)]
    return features_of(ev)


def load(name: str, pattern: str, jobs: int, want: frozenset | None = None) -> pd.DataFrame:
    path = os.path.join(CACHE_DIR, f'{name}_wa.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    files = sorted(glob.glob(pattern))
    with ProcessPoolExecutor(jobs) as ex:
        parts = list(ex.map(_file_features, [(f, want) for f in files]))
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True).drop_duplicates('game_id')
    pathlib.Path(CACHE_DIR).mkdir(exist_ok=True)
    df.to_parquet(path, index=False)
    print(f'{name}: {len(df):,} games from {len(files)} files', file=sys.stderr)
    return df


def ensemble(df_unf: pd.DataFrame, df_pos: pd.DataFrame, evals: dict[str, pd.DataFrame], tournament: pd.DataFrame,
             features: list[str], seed: int, bags: int) -> dict[str, np.ndarray]:
    """Average of `bags` bagged models (bag 0.8), as run_self_distill; scores for each eval set."""
    out: dict[str, list[np.ndarray]] = {k: [] for k in [*evals, 'tournament']}
    for b in range(bags):
        with contextlib.redirect_stdout(io.StringIO()):
            r = train_and_evaluate(df_unf, df_pos, evals['unfiltered eval'], evals['logged-in'], tournament,
                                   features, verbose=False, random_state=1000 * seed + b, bag_fraction=0.8)
        m = r['model']
        for k, d in evals.items():
            out[k].append(m.predict(d[features].values))
        out['tournament'].append(m.predict(tournament[features].values))
    return {k: np.mean(v, axis=0) for k, v in out.items()}


def single(df_unf: pd.DataFrame, df_pos: pd.DataFrame, evals: dict[str, pd.DataFrame], tournament: pd.DataFrame,
           features: list[str], seed: int) -> lgb.Booster:
    with contextlib.redirect_stdout(io.StringIO()):
        r = train_and_evaluate(df_unf, df_pos, evals['unfiltered eval'], evals['logged-in'], tournament,
                               features, verbose=False, random_state=seed)
    return r['model']


def distilled_positives(model: lgb.Booster, logged: pd.DataFrame, logins: dict[int, int], features: list[str]) -> pd.DataFrame:
    """run_self_distill's positive set: >=9-login games minus the model's bottom 10%, plus its top 2,000 8-login games."""
    n = logged.game_id.map(logins).fillna(0)
    base = logged[n >= 9]
    s = model.predict(base[features].values)
    base = base[s >= np.percentile(s, 10)]
    l8 = logged[n == 8]
    l8 = l8.iloc[np.argsort(-model.predict(l8[features].values))[:2000]]
    return pd.concat([base, l8], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--bags', type=int, default=5)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--golden-features', help='parquet of features (+ wings_tags, speed_tags) for the golden games, '
                    'e.g. KQTrueSkill results/cache/warmup_classifier/features.parquet; default: scan every shard')
    a = ap.parse_args()
    os.chdir(REPO_ROOT)

    labels = pd.read_csv(WARMUP_DIR / 'labels.csv')
    unf = load('unfiltered', UNFILTERED_PATH, a.jobs)
    unf_eval = load('unfiltered_eval', UNFILTERED_EVAL_PATH, a.jobs)
    logged = load('logged_in', LOGGED_IN_PATH, a.jobs)
    tournament = load('tournament', TOURNAMENT_PATH, a.jobs)
    if a.golden_features:
        golden = pd.read_parquet(a.golden_features)
    else:
        golden = load('golden', os.path.join(REPO_ROOT, 'unfiltered_partitioned/gameevents_*.csv.gz'), a.jobs,
                      frozenset(labels.game_id))
    golden = golden.merge(labels[['game_id', 'label', 'tournament']], on='game_id')

    meta = json.loads((WARMUP_DIR / 'warmup_model.json').read_text())
    warm = lgb.Booster(model_file=str(WARMUP_DIR / 'warmup_model.lgb'))
    wfeat, cut = meta['features'], meta['cut_0.1pct_false_alarms']

    held = set(tournament.game_id) | set(golden.game_id)  # never trained on
    unf_clean = unf[~unf.game_id.isin(held)].iloc[:DEFAULT_SIZE]
    log_clean = logged[~logged.game_id.isin(held)].reset_index(drop=True)
    flag_rate = float((warm.predict(log_clean[wfeat]) > cut).mean())

    # Cross-fitting: the shipped warmup model was trained on the golden warmups, so judging a filter built from
    # its flags on those same games flatters it. Split the golden tournaments in two; for each half, train a
    # warmup model on the other half (same recipe as KQTrueSkill scripts/warmup_classifier.py), flag the same
    # share of logged-in games as the shipped model does, build the filters and score only the held-out half.
    tours = golden.groupby('tournament').label.sum().sort_values(ascending=False, kind='stable')
    fold_of = {t: i % 2 for i, t in enumerate(tours.index)}
    golden['fold'] = golden.tournament.map(fold_of)

    def warmup_flags(train: pd.DataFrame) -> pd.Series:
        y = train.label.to_numpy()
        m = lgb.train({**WARMUP_PARAMS, 'scale_pos_weight': (y == 0).sum() / max(1, y.sum())},
                      lgb.Dataset(train[wfeat], y), WARMUP_ROUNDS)
        p = m.predict(log_clean[wfeat])
        return pd.Series(p > np.quantile(p, 1 - flag_rate), index=log_clean.index)

    from compute_ratings import load_usergame
    usergame = load_usergame(os.path.join(REPO_ROOT, 'unfiltered_partitioned/usergame.csv'))
    logins = {g: len(p) for g, p in usergame.items()}

    pipelines = {
        'baseline': (FEATURE_COLUMNS, False, False),
        'drop warmups': (FEATURE_COLUMNS, True, False),
        '+ gate kinds': (FEATURE_COLUMNS + GATE_COLS, True, False),
        '+ as negatives': (FEATURE_COLUMNS + GATE_COLS, True, True),
    }
    flags = {k: warmup_flags(golden[golden.fold != k]) for k in (0, 1)}
    rows: dict[str, dict[str, list[float]]] = {}
    for name, (feats, drop, as_neg) in pipelines.items():
        r = rows.setdefault(name, {})
        for seed in range(a.seeds):
            acc: dict[str, list[float]] = {}
            for k in (0, 1):
                flagged = flags[k]
                pos = log_clean[~flagged] if drop else log_clean
                neg = pd.concat([unf_clean, log_clean[flagged]], ignore_index=True) if as_neg else unf_clean
                g = golden[golden.fold == k]
                evals = {'unfiltered eval': unf_eval, 'logged-in': logged,
                         'golden warmups': g[g.label == 1], 'golden real': g[g.label == 0]}
                m = single(neg, pos.iloc[:DEFAULT_SIZE], evals, tournament, feats, seed)
                best = distilled_positives(m, pos, logins, feats)
                sc = ensemble(neg, best, evals, tournament, feats, seed, a.bags)
                acc.setdefault('positives', []).append(len(best))
                for pct in (99, 95):
                    th = np.percentile(sc['tournament'], 100 - pct)
                    for e in evals:  # golden: pooled over the two halves; the rest: mean of the two runs
                        acc.setdefault(f'{e} @{pct}', []).extend(
                            list(sc[e] >= th) if e.startswith('golden') else [float((sc[e] >= th).mean())])
            for key, v in acc.items():
                r.setdefault(key, []).append(float(np.mean(v)))
            print(f'{name} seed {seed}: ' + ', '.join(f'{k} {v[-1]:.4f}' for k, v in r.items() if '@99' in k),
                  file=sys.stderr, flush=True)

    def cell(v: list[float], pct: bool = True) -> str:
        v = np.array(v)
        return f'{100 * v.mean():.2f}% ± {100 * v.std():.2f}' if pct else f'{v.mean():,.0f}'

    L = ['# Warmup-aware quality classifier', '',
         '[Verdict](#verdict-not-shipped) · [Setup](#setup) · [Results](#results) · [Reading it](#reading-it)', '',
         *VERDICT, '## Setup', '',
         f'Generated by `python -m game_quality_classifier.warmup_aware --seeds {a.seeds} --bags {a.bags}`. '
         'Each pipeline: a single model (unfiltered vs logged-in), self-distilled positives (>=9 logins minus its '
         'bottom 10%, plus its top 2,000 8-login games), then an ensemble of bagged models (bag 0.8), cut at 99% and '
         '95% recall on the late tournament games. Mean ± std over seeds.', '',
         f'- Unfiltered train {len(unf_clean):,}, unfiltered eval {len(unf_eval):,}, logged-in {len(log_clean):,}, '
         f'late tournament {len(tournament):,}.',
         f'- The shipped warmup model at its 0.1%-false-alarm cut ({cut:.3f}) flags {100 * flag_rate:.2f}% of '
         f'logged-in training games ({round(flag_rate * len(log_clean)):,}), '
         f'{100 * (warm.predict(unf_eval[wfeat]) > cut).mean():.1f}% of unfiltered eval games and '
         f'{int((warm.predict(tournament[wfeat]) > cut).sum())} late tournament games.',
         f'- Golden labels (HiveMind match records, kept out of training): {int((golden.label == 1).sum())} warmups, '
         f'{int((golden.label == 0).sum()):,} real tournament games, split by tournament into two halves '
         f'({int(golden[golden.fold == 0].label.sum())} and {int(golden[golden.fold == 1].label.sum())} warmups). '
         'Each half is scored by filters built from a warmup model trained on the other half, flagging the same '
         'share of logged-in games, so the golden columns are out of sample. The other columns average the two runs.',
         '', '## Results', '']
    for pct in (99, 95):
        L += [f'At {pct}% late-tournament recall:', '',
              '| Pipeline | Positives | Unfiltered eval passing (lower is better) | Logged-in passing | '
              'Golden warmups passing (lower is better) | Golden real games passing |', '|---|---|---|---|---|---|']
        for name, r in rows.items():
            L.append(f'| {name} | {cell(r["positives"], False)} | {cell(r[f"unfiltered eval @{pct}"])} | '
                     f'{cell(r[f"logged-in @{pct}"])} | {cell(r[f"golden warmups @{pct}"])} | '
                     f'{cell(r[f"golden real @{pct}"])} |')
        L.append('')
    L += ['## Reading it', '',
          'Golden warmups are the first game of a tournament match with more games than its score (HiveMind '
          'match records). At 99% late-tournament recall, the current recipe (baseline) passes about 72% of them. '
          'Leaving the flagged logged-in games out of the positives helps only a little at 99% (about 60%), more '
          'at 95%. Adding the warrior/speed-gate tag counts on top makes no clear difference. Using the flagged '
          'games as negatives halves the leak (about 36% at 99%, 24% at 95%). The unfiltered pass rate, the '
          'logged-in pass rate and the pass rate of real tournament games stay within about half a point of '
          'baseline, which is within one to two seed standard deviations. So the warmup-aware filter does not '
          'get looser elsewhere to catch warmups.', '',
          'Caveats: 128 golden warmups, so a golden-warmup rate is +/- about 4pp from sampling alone. The '
          'unfiltered eval games include casual warmup-like play that the warmup model flags heavily (8.7%), so '
          'the unfiltered column cannot show warmups specifically. Differences under ~1pp need the seed spread to '
          'be trusted (see CLAUDE.md).', '']
    REPORT.write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
