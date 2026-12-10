#!/usr/bin/env python3
"""Do the tournament-tuned selections cost general performance? And does instance weighting help?

Split: 10% of (cabinet, local day) pairs are held out from ALL training (hash of the pair),
plus the late-tournament holdout and its cabinet-days as before. Eval sets come from the held-out days:

  late_tourn   the usual 693 late-tournament games (always held out)
  tourn        every other tournament game on held-out days (all bracket rounds)
  competitive  held-out games passing the quality threshold (any player)
  casual       a 10K-game sample of held-out games failing the threshold

Per-game log loss is saved, so results can be cut by pregame player skill afterwards.

Arms are selections (top N by a score) or weightings (top N0 weight 1, then
w = exp(-(rank - N0) / D) down to rank N_max). Training: kq materialize (drop 0.9, symmetry),
LightGBM 100 leaves x 100 trees, weights via Dataset.subset + set_weight.

    python temporal_quality/generalization.py --seeds 0 1 2
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, 'scene_ablation')]
import lightgbm as lgb
import numpy as np
import pandas as pd
from event_codec import read_packed_games, write_packed_games
from selection_experiment import selection_scores, kq_materialize, progress
from leave_one_out import per_game_logloss, train, load_results, save_results

THR = 0.45566
# name: (score, N0, D or None, N_max)
ARMS = {
    'own_180k': ('own', 180_000, None, 180_000),
    'qf_old_180k': ('qf_old', 180_000, None, 180_000),
    'qf_old_200k': ('qf_old', 200_000, None, 200_000),  # current_preferred recipe
    'own_60k': ('own', 60_000, None, 60_000),
    'ctxtow_60k': ('b05tow1', 60_000, None, 60_000),
    'ctx_120k': ('b05', 120_000, None, 120_000),
    'w_own_60k_D60k': ('own', 60_000, 60_000, 300_000),
    'w_own_60k_D150k': ('own', 60_000, 150_000, 300_000),
    'w_ctxtow_60k_D60k': ('b05tow1', 60_000, 60_000, 300_000),
    'w_ctxtow_60k_D150k': ('b05tow1', 60_000, 150_000, 300_000),
    'w_ctx_120k_D120k': ('b05', 120_000, 120_000, 300_000),
    # optional 5th/6th fields: tau_days (weight *= exp(-age/tau)), max_age_days (hard recency cut);
    # age = days before --cutoff (time split only)
    'qf_old_1y': ('qf_old', 200_000, None, 200_000, None, 365),
    'ctxtow_300k': ('b05tow1', 300_000, None, 300_000),
    'ctx_60k': ('b05', 60_000, None, 60_000),
    'qfnew_200k': ('qfnew', 200_000, None, 200_000),  # needs --score-csv qfnew=...
    'li_200k': ('li', 200_000, None, 200_000),  # rating_labels.py classifiers, via --score-csv
    'skill_200k': ('skill', 200_000, None, 200_000),
    'qrelax_200k': ('qrelax', 200_000, None, 200_000),
    # qfz: old-QF rank order for games in the old QF set, then the rest by own z
    'w_qfz_120k_D60k': ('qfz', 120_000, 60_000, 300_000),
    'w_qfz_176k_D150k': ('qfz', 176_000, 150_000, 400_000),
    'ctx_180k': ('b05', 180_000, None, 180_000),
    'ctxtow_180k': ('b05tow1', 180_000, None, 180_000),
    'w_ctxtow_60k_D150k_t6m': ('b05tow1', 60_000, 150_000, 300_000, 182, None),
    'w_ctxtow_60k_D150k_t12m': ('b05tow1', 60_000, 150_000, 300_000, 365, None),
}


def parse_arm(a):
    """Arm name suffixes: '_tf' appends an is_tournament feature column (53 features);
    '_plus_tourn' adds every train-eligible tournament game (weight 1) to the selection."""
    feat = a.endswith('_tf')
    a = a[:-3] if feat else a
    plus = a.endswith('_plus_tourn')
    a = a[:-len('_plus_tourn')] if plus else a
    return a, feat, plus


def with_tourn_col(X, g, is_tourn):
    return np.hstack([X, np.fromiter((is_tourn.get(int(x), False) for x in g), np.float32, len(g))[:, None]
                      .astype(X.dtype)])


def held_out_day(cab, day, frac=0.10):
    h = hashlib.md5(f'{cab}|{day}'.encode()).digest()
    return int.from_bytes(h[:4], 'little') / 2**32 < frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--arms', nargs='*', default=list(ARMS))
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--split', choices=['days', 'time'], default='days',
                    help='days: hold out 10%% of cabinet-days; time: train before --cutoff, eval on/after it')
    ap.add_argument('--cutoff', default='2025-07-01')
    ap.add_argument('--extra-eval', nargs='*', default=[], metavar='NAME=BIN',
                    help='extra eval sets from packed games files (.kqg/.bin) (their games are also excluded from training)')
    ap.add_argument('--score-csv', nargs='*', default=[], metavar='NAME=CSV',
                    help='extra selection scores (game_id,quality_score CSV); arms may then use NAME as their score')
    ap.add_argument('--no-holdout-exclusion', action='store_true',
                    help='time split only: train on the old late-tournament holdout and its cabinet-days too '
                         '(the cutoff already separates train from eval)')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()
    tag = 'gen' if args.split == 'days' else f'time{args.cutoff.replace("-", "")}'
    if args.no_holdout_exclusion:
        if args.split != 'time':
            raise SystemExit('--no-holdout-exclusion needs --split time')
        tag += '_nohold'
    args.output = args.output or os.path.join(HERE, f'results_{"generalization" if tag == "gen" else tag}.json')

    df = pd.read_parquet(os.path.join(HERE, 'cache/games_feat.parquet'))
    hold = set(df.game_id[df.holdout])
    hold_cd = set(map(tuple, df.loc[df.holdout, ['cabinet_id', 'day']].to_numpy()))
    cd = list(zip(df.cabinet_id, df.day))
    bad = np.fromiter((t in hold_cd for t in cd), bool, len(df))
    if args.split == 'days':
        eval_day = np.fromiter((held_out_day(c, d) for c, d in cd), bool, len(df))
    else:
        eval_day = (df.day.astype(str) >= args.cutoff).to_numpy()
    entries = dict(read_packed_games(os.path.join(HERE, 'cache/unfiltered_all.kqg')))
    enc = df.game_id.isin(entries.keys()).to_numpy()
    extra = {}
    for spec in args.extra_eval:
        name, path = spec.split('=', 1)
        extra[name] = np.array(sorted(g for g, _ in read_packed_games(os.path.join(ROOT, path))), dtype=np.int64)
    extra_ids = set().union(*map(set, extra.values())) if extra else set()
    if args.no_holdout_exclusion:
        elig = enc & ~eval_day & ~df.game_id.isin(extra_ids).to_numpy()
    else:
        elig = enc & ~df.holdout.to_numpy() & ~bad & ~eval_day & ~df.game_id.isin(extra_ids).to_numpy()
    print(f'train-eligible {elig.sum():,}; held-out-day games {(eval_day & enc & ~df.holdout.to_numpy()).sum():,}')

    # ---- eval sets
    rng = np.random.default_rng(0)
    ev = eval_day & enc & ~df.holdout.to_numpy() & ~bad
    gid = df.game_id.to_numpy()
    casual = np.flatnonzero(ev & ~df['pass'].to_numpy())
    eval_sets = {
        'late_tourn': (np.array(sorted(hold & set(entries)), dtype=np.int64) if args.split == 'days' else
                       gid[df.holdout.to_numpy() & eval_day & enc]),
        'tourn': gid[ev & df.tourn.to_numpy()],
        'competitive': gid[rng.choice(np.flatnonzero(ev & df['pass'].to_numpy()), size=10_000, replace=False)],
        'casual': gid[rng.choice(casual, size=min(10_000, len(casual)), replace=False)],
    }
    eval_sets.update(extra)
    eval_sets = {k: v for k, v in eval_sets.items() if len(v)}
    evdata = {}
    for name, ids in eval_sets.items():
        p = os.path.join(HERE, f'cache/eval_{tag}_{name}.kqg')
        write_packed_games(((int(g), entries[int(g)]) for g in ids), p)
        X, y, g = kq_materialize(p, 0.0, 0, f'eval_{name}')
        evdata[name] = (np.asarray(X), y.astype(np.float64), g)
        print(f'  eval {name}: {len(ids):,} games, {len(y):,} states')

    # ---- arms: game ids + weights
    base = selection_scores(df, 5.0, hold)
    for spec in args.score_csv:
        name, path = spec.split('=', 1)
        sc = pd.read_csv(os.path.join(ROOT, path)).drop_duplicates('game_id').set_index('game_id')['quality_score']
        base[name] = sc.reindex(df.game_id).fillna(-np.inf).to_numpy()
    base['qfz'] = np.where(np.isnan(df.qf_rank.to_numpy()), df.z.to_numpy() - 1e7, -df.qf_rank.to_numpy())
    arms = {}
    age = (pd.Timestamp(args.cutoff) - pd.to_datetime(df.day)).dt.days.to_numpy()
    is_tourn = dict(zip(df.game_id.to_numpy().tolist(), df.tourn.to_numpy().tolist()))
    for a in args.arms:
        base_arm, _, plus = parse_arm(a)
        sc_name, n0, D, nmax, tau, max_age = (ARMS[base_arm] + (None, None))[:6]
        if (tau or max_age) and args.split != 'time':
            raise SystemExit(f'{a}: recency arms need --split time')
        ok = elig & (age <= max_age) if max_age else elig
        sc = np.where(ok, base[sc_name], -np.inf)
        idx = np.argsort(-sc, kind='stable')[:nmax]
        idx = idx[np.isfinite(sc[idx])]
        r = np.arange(len(idx))
        w = np.ones(len(idx)) if D is None else np.where(r < n0, 1.0, np.exp(-(r - n0) / D))
        if tau:
            w = w * np.exp(-age[idx] / tau)
        if plus:
            add = np.setdiff1d(np.flatnonzero(ok & df.tourn.to_numpy()), idx)
            idx, w = np.concatenate([idx, add]), np.concatenate([w, np.ones(len(add))])
        arms[a] = (gid[idx], w)
        print(f'  {a:>20}: {len(idx):,} games, effective {w.sum():,.0f}')
    union = np.unique(np.concatenate([g for g, _ in arms.values()]))
    pool_bin = os.path.join(HERE, f'cache/pool_{tag}.kqg')
    write_packed_games(((int(g), entries[int(g)]) for g in union), pool_bin)
    del entries
    pos = {int(g): i for i, g in enumerate(union)}
    gw = {}
    for a, (g, w) in arms.items():
        v = np.zeros(len(union)); v[[pos[int(x)] for x in g]] = w; gw[a] = v
    print(f'  union {len(union):,} games')

    res = load_results(args.output) or {'runs': {}, 'eval_game_ids': {}}
    runs = res['runs']
    total = len(args.seeds) * len(arms); step = sum(f'{a}|{s}' in runs for s in args.seeds for a in arms)

    evdata_tf = {}

    def evaluate(model):
        out = {}
        for name, (X, y, g) in evdata.items():
            if model.num_feature() == X.shape[1] + 1:
                if name not in evdata_tf:
                    evdata_tf[name] = with_tourn_col(X, g, is_tourn)
                X = evdata_tf[name]
            u, s, c = per_game_logloss(model.predict(X, num_threads=args.threads), y, g)
            res['eval_game_ids'].setdefault(name, [int(x) for x in u])
            out[name] = {'log_loss': float(s.sum() / c.sum()), 'game_ll_sum': [round(float(v), 4) for v in s],
                         'game_ll_n': [int(v) for v in c]}
        return out

    if 'current_preferred' not in runs:
        runs['current_preferred'] = {'arm': 'current_preferred', 'seed': None,
                                     'eval': evaluate(lgb.Booster(model_file=os.path.join(ROOT, 'current_preferred_model.mdl')))}
        save_results(args.output, res)
    for seed in args.seeds:
        todo = [a for a in arms if f'{a}|{seed}' not in runs]
        if not todo:
            continue
        X, y, g = kq_materialize(pool_bin, 0.9, seed, tag, sym=False)
        row_game = np.fromiter((pos[int(x)] for x in g), np.int64, len(g))
        fulls = {}
        for tf in sorted({parse_arm(a)[1] for a in todo}):
            fulls[tf] = lgb.Dataset(with_tourn_col(X, g, is_tourn) if tf else X, y.astype(np.float32),
                                    free_raw_data=True, params={'verbose': -1, 'num_threads': args.threads})
            fulls[tf].construct()
        del X
        for a in todo:
            t0 = time.time()
            wr = gw[a][row_game]
            rows = np.flatnonzero(wr > 0).astype(np.int32)
            ds = fulls[parse_arm(a)[1]].subset(rows)
            if not np.all(wr[rows] == 1):
                ds.construct()  # LightGBM 4.7: set_weight on an unconstructed subset is silently dropped
                ds.set_weight(wr[rows])
            model = train(ds, 100, 100, args.threads)
            os.makedirs(os.path.join(HERE, 'models'), exist_ok=True)
            model.save_model(os.path.join(HERE, f'models/{tag}_{a}_s{seed}.mdl'))
            runs[f'{a}|{seed}'] = {'arm': a, 'seed': seed, 'rows': int(len(rows)), 'eval': evaluate(model)}
            save_results(args.output, res)
            step += 1
            msg = ' '.join(f'{k} {v["log_loss"]:.5f}' for k, v in runs[f'{a}|{seed}']['eval'].items())
            progress(step, total, f's{seed} {a}')
            print(f'  s{seed} {a:>20} ({time.time() - t0:.0f}s): {msg}', flush=True)
        del y, g, fulls, row_game


if __name__ == '__main__':
    main()
