#!/usr/bin/env python3
"""Quality classifiers whose positive labels come from logins and/or Weng-Lin pregame ratings.

Same 69 quality features and LightGBM recipe as `kq train-quality` (127 leaves, min_child_samples 75,
lr 0.05, early stopping on a 20% split, 5 bootstrap bags), but labels are chosen here, only from games
before --cutoff, so the 2026 holdout stays clean:

  li      positives: >= 7 logins (the current classifier's top-login positives)
  skill   positives: >= 8 rated seats and mean seat mu above the median of such games
  qrelax  positives: >= 7 logins, OR both queens rated with mu above the median rated-queen mu

Negatives for every variant: a random sample of pre-cutoff games (excluding positives and the old
late-tournament holdout). Writes cache/rating_labels/<name>_scores.csv (game_id,quality_score) for
generalization.py --score-csv.

Inputs: cache/all_quality_{features,game_ids}.npy (kq quality-features over unfiltered_partitioned),
cache/pregame_ratings.parquet, cache/games_feat.parquet.

    python temporal_quality/rating_labels.py
"""
import argparse, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEATS = [f'{t}_{p}' for t in ('blue', 'gold') for p in ('queen', 'drone1', 'drone2', 'drone3', 'drone4')]


def positives(df, r, cutoff):
    pre = df[df.day.astype(str) < cutoff]
    rr = r[r.game_id.isin(pre.game_id)].copy()
    mu = rr[[s + '_mu' for s in SEATS]].to_numpy(float)
    anon = rr[[s + '_anon' for s in SEATS]].to_numpy().astype(bool)
    rr['n_rated'] = (~anon).sum(1)
    rr['mean_mu'] = np.nanmean(np.where(anon, np.nan, mu), 1)
    li = set(pre.game_id[pre.logins >= 7])
    s8 = rr[rr.n_rated >= 8]
    skill = set(s8.game_id[s8.mean_mu > s8.mean_mu.median()])
    q_ok = (rr.blue_queen_anon == 0) & (rr.gold_queen_anon == 0)
    qmed = np.median(np.concatenate([rr.blue_queen_mu[rr.blue_queen_anon == 0], rr.gold_queen_mu[rr.gold_queen_anon == 0]]))
    strong_q = set(rr.game_id[q_ok & (rr.blue_queen_mu > qmed) & (rr.gold_queen_mu > qmed)])
    return {'li': li, 'skill': skill, 'qrelax': li | strong_q}, {'queen_mu_median': float(qmed),
                                                                    'strong_queen_games': len(strong_q),
                                                                    'strong_queen_not_li': len(strong_q - li)}


def train_bags(X, y, seed, bags=5):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)); nva = int(np.ceil(0.2 * len(y)))
    va, tr = idx[:nva], idx[nva:]
    p = {'objective': 'binary', 'metric': 'auc', 'num_leaves': 127, 'min_child_samples': 75,
         'learning_rate': 0.05, 'verbose': -1, 'num_threads': 16}
    models = []
    for b in range(bags):
        bi = tr[np.random.default_rng(seed + b + 1_000_000).integers(0, len(tr), int(0.8 * len(tr)))]
        dtr = lgb.Dataset(X[bi], y[bi]); dva = lgb.Dataset(X[va], y[va], reference=dtr)
        models.append(lgb.train({**p, 'seed': seed + b}, dtr, 500, valid_sets=[dva],
                                callbacks=[lgb.early_stopping(20, verbose=False)]))
    pred = lambda Z: np.mean([m.predict(Z, num_iteration=m.best_iteration) for m in models], 0)
    return pred, float(roc_auc_score(y[va], pred(X[va])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cutoff', default='2026-01-16')
    ap.add_argument('--size', type=int, default=16_000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--variants', nargs='*', default=['li', 'skill', 'qrelax'])
    args = ap.parse_args()
    out = os.path.join(HERE, 'cache/rating_labels'); os.makedirs(out, exist_ok=True)

    X = np.load(os.path.join(HERE, 'cache/all_quality_features.npy'))
    gids = np.load(os.path.join(HERE, 'cache/all_quality_game_ids.npy'))
    df = pd.read_parquet(os.path.join(HERE, 'cache/games_feat.parquet'), columns=['game_id', 'day', 'logins', 'holdout', 'tourn', 'quality_score'])
    r = pd.read_parquet(os.path.join(HERE, 'cache/pregame_ratings.parquet'))
    pos_sets, info = positives(df, r, args.cutoff)
    pos_of = {g: i for i, g in enumerate(gids)}
    pre = set(df.game_id[(df.day.astype(str) < args.cutoff) & ~df.holdout])
    hold = set(df.game_id[df.holdout])
    print(json.dumps(info))
    old = df.set_index('game_id').quality_score.reindex(gids).to_numpy()
    summary = {}
    for name in args.variants:
        rng = np.random.default_rng(args.seed)
        P = np.array(sorted(g for g in pos_sets[name] - hold if g in pos_of))
        P = rng.choice(P, min(args.size, len(P)), replace=False)
        N = np.array(sorted(g for g in pre - pos_sets[name] if g in pos_of))
        N = rng.choice(N, args.size, replace=False)
        ids = np.concatenate([P, N]); y = np.r_[np.ones(len(P)), np.zeros(len(N))]
        pred, auc = train_bags(X[[pos_of[g] for g in ids]], y, args.seed)
        s = pred(X)
        pd.DataFrame({'game_id': gids, 'quality_score': s}).to_csv(os.path.join(out, f'{name}_scores.csv'), index=False)
        rho = pd.Series(s).corr(pd.Series(old), method='spearman')
        summary[name] = {'positives_available': len(pos_sets[name]), 'positives_used': len(P), 'val_auc': auc,
                         'spearman_vs_cached_classifier': float(rho)}
        print(name, json.dumps(summary[name]), flush=True)
    json.dump({'info': info, 'variants': summary}, open(os.path.join(out, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
