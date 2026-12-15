#!/usr/bin/env python3
"""Time-split data-scaling study: CatBoost-54 vs LightGBM-52/54 on future games.

See README.md in this directory. Subcommands (run in separate processes to keep
peak RSS low; `all` runs the whole pipeline in order):

  split        Freeze the time split (game.csv start_time, UTC) of the QF games:
               train pool < 2026-05-01 (minus late_tournament_games ids),
               val 2026-05-01..2026-06-30, test >= 2026-07-01, and the test
               tournament subset (tournament_match_id not null). Writes id lists
               to scaling_timesplit/ids/.
  materialize  54-feature states (cols 0..51 = the base 52 features, 52..53 =
               berry difficulty) to CACHE: val/test with all states, train pool
               once per seed with drop_state_probability 0.9 (seed = seed), so
               each game's train states are identical across subset sizes.
  train        Train one model (--model lgb52|lgb54|lgb54es|cb54, --size, --seed, --hp).
               Subsets are nested: the first `size` games of a per-seed
               permutation of the train pool. Train and val are sym-augmented.
  predict      Raw scores on the sym-augmented test set for every trained model,
               the current preferred model and the Ren-pruned students.
  analyze      Metrics + game-level paired bootstrap -> results.json, plot, tables.
  tables       Print the README markdown tables from results.json.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import numpy.typing as npt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

DATA = os.environ.get('KQ_DATA', '/home/user/KQ_hivemind_data')
QF = os.path.join(DATA, 'quality_filtered/encoded/all_games.kqg')
LATE_TOUR = os.path.join(DATA, 'late_tournament_games/encoded/all_games.kqg')
GAME_CSV = os.path.join(DATA, 'unfiltered_partitioned/game.csv')
PREFERRED = os.path.join(REPO, 'current_preferred_model.mdl')
SCRATCH = os.environ.get('KQ_SCALING_CACHE', '/tmp/claude-0/s/487055421255/scratchpad/scaling_timesplit')
CACHE = os.path.join(SCRATCH, 'data')
MODELS = os.path.join(SCRATCH, 'models')
PREDS = os.path.join(SCRATCH, 'preds')
REN_FIT = os.path.join(os.environ.get('KQ_COMPRESSION_CACHE', '/tmp/claude-0/s/487055421255/scratchpad/cache'),
                       'data_seed0_g6000_s1000000.npz')
IDS = os.path.join(HERE, 'ids')
RUNS = os.path.join(HERE, 'runs')  # per-model training records (small JSON)

VAL_START, TEST_START = '2026-05-01', '2026-07-01'
DROP = 0.9
FULL = 0  # size code for "whole train pool"
SIZES = [10_000, 30_000, 100_000, FULL]
# LightGBM teacher recipe (combined_scaling_experiment.py SCALING_SCHEDULE, row
# with the largest max_games <= size); the full pool uses the preferred model's
# own 100 leaves / 100 trees (it was trained at 200K with 100/100, not 150/150).
LGB_CAPACITY = {10_000: (50, 50), 30_000: (50, 50), 100_000: (100, 100), FULL: (100, 100)}
CB_LR = 0.1
CB_MAX_ITERS = 4000
CB_OD_WAIT = 100
# Control: LightGBM 54 tuned like CatBoost (lr 0.1, early stopping on val, num_leaves
# picked from ES_LEAVES on val at 100K seed 0). Separates "CatBoost vs LightGBM" from
# "early-stopped capacity vs the fixed teacher capacity schedule".
ES_LEAVES = (31, 127)
HP = {'cb54': ('depth', 'd', (6, 8)), 'lgb54es': ('num_leaves', 'l', ES_LEAVES)}


def size_label(size: int) -> str:
    return 'full' if size == FULL else f'{size // 1000}k'


def run_name(model: str, size: int, seed: int) -> str:
    return f'{model}_{size_label(size)}_s{seed}'


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- split

def split() -> None:
    import pandas as pd
    from packed_games import read_game_ids
    os.makedirs(IDS, exist_ok=True)
    qf = read_game_ids(QF)
    late = read_game_ids(LATE_TOUR)
    gm = pd.read_csv(GAME_CSV, usecols=['id', 'start_time', 'tournament_match_id'])
    gm = gm[gm['id'].isin(qf)]
    assert len(gm) == len(qf), (len(gm), len(qf))
    st = pd.to_datetime(gm['start_time'], utc=True, format='mixed')
    v0, t0 = pd.Timestamp(VAL_START, tz='UTC'), pd.Timestamp(TEST_START, tz='UTC')
    pre = gm['id'][st < v0].to_numpy()
    train = np.sort(pre[~np.isin(pre, late)])
    val = np.sort(gm['id'][(st >= v0) & (st < t0)].to_numpy())
    test = np.sort(gm['id'][st >= t0].to_numpy())
    tour = np.sort(gm['id'][(st >= t0) & gm['tournament_match_id'].notna()].to_numpy())
    info = dict(qf_games=int(len(qf)), pre_val=int(len(pre)), late_tournament_excluded=int(np.isin(pre, late).sum()),
                late_tournament_ids_outside_pre=int((~np.isin(late, pre)).sum()),
                train_pool=int(len(train)), val=int(len(val)), test=int(len(test)), test_tournament=int(len(tour)),
                train_max_id=int(train.max()), val_id_range=[int(val.min()), int(val.max())],
                test_id_range=[int(test.min()), int(test.max())],
                train_start_range=[str(st[gm['id'].isin(train)].min()), str(st[gm['id'].isin(train)].max())],
                test_start_range=[str(st[st >= t0].min()), str(st[st >= t0].max())])
    for nm, a in (('train_pool', train), ('val', val), ('test', test), ('test_tournament', tour)):
        np.savetxt(os.path.join(IDS, f'{nm}_ids.txt'), a, fmt='%d')
    with open(os.path.join(IDS, 'split_info.json'), 'w') as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps(info, indent=1))


def load_ids(nm: str) -> npt.NDArray[np.int64]:
    return np.loadtxt(os.path.join(IDS, f'{nm}_ids.txt'), dtype=np.int64)


def subset_games(seed: int, size: int) -> npt.NDArray[np.int64]:
    pool = load_ids('train_pool')
    perm = np.random.default_rng(1000 + seed).permutation(pool)
    return perm if size == FULL else perm[:size]


# ---------------------------------------------------------------- materialize

def materialize(which: list[str], seeds: list[int]) -> None:
    from event_codec import materialize_entries, read_packed_games
    os.makedirs(CACHE, exist_ok=True)
    jobs = [(w, None) for w in which if w in ('val', 'test')]
    if 'train' in which:
        jobs += [('train', s) for s in seeds]
    for nm, seed in jobs:
        tag = nm if seed is None else f'train_s{seed}'
        if os.path.exists(os.path.join(CACHE, f'{tag}_X.npy')):
            print(f'{tag}: cached')
            continue
        keep = set(load_ids('train_pool' if nm == 'train' else nm).tolist())
        t0 = time.time()
        entries = [(g, d) for g, d in read_packed_games(QF) if g in keep]
        drop = DROP if nm == 'train' else 0.0
        X, y, g, _ = materialize_entries(entries, drop_state_probability=drop,
                                         seed=seed if seed is not None else 42, berry_difficulty=True)
        del entries
        np.save(os.path.join(CACHE, f'{tag}_X.npy'), X)
        np.save(os.path.join(CACHE, f'{tag}_y.npy'), y)
        np.save(os.path.join(CACHE, f'{tag}_g.npy'), g)
        print(f'{tag}: {len(np.unique(g)):,} games ({len(keep):,} requested), {len(y):,} states, '
              f'{X.nbytes / 1e9:.2f} GB ({time.time() - t0:.0f}s)')
        del X, y, g
        gc.collect()


def load_set(tag: str, games: npt.NDArray[np.int64] | None = None, sym: bool = True,
             nfeat: int = 54) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int8], npt.NDArray[np.int64]]:
    """Load cached states (optionally restricted to `games`), sym-augmented."""
    from symmetry import swap_teams
    X = np.load(os.path.join(CACHE, f'{tag}_X.npy'), mmap_mode='r')
    y = np.load(os.path.join(CACHE, f'{tag}_y.npy'))
    g = np.load(os.path.join(CACHE, f'{tag}_g.npy'))
    if games is not None:
        sel = np.isin(g, games)
        X, y, g = X[sel], y[sel], g[sel]
    else:
        X = np.asarray(X)
    if sym:
        n = len(y)
        out = np.empty((2 * n, X.shape[1]), np.float32)
        out[:n] = X
        out[n:], sy = swap_teams(X, y)
        y = np.concatenate([y, sy])
        g = np.concatenate([g, g])
        X = out
    if nfeat != X.shape[1]:
        X = np.ascontiguousarray(X[:, :nfeat])
    return X, y, g


# ---------------------------------------------------------------- train

def logloss(y, p) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def train(model: str, size: int, seed: int, hp: int | None) -> dict:
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)
    nfeat = 52 if model == 'lgb52' else 54
    rn = run_name(model, size, seed) + (f'_{HP[model][1]}{hp}' if model in HP else '')
    rec_path = os.path.join(RUNS, rn + '.json')
    if os.path.exists(rec_path):
        print(f'{rn}: done')
        with open(rec_path) as fh:
            return json.load(fh)
    t0 = time.time()
    games = subset_games(seed, size)
    X, y, g = load_set(f'train_s{seed}', games, sym=True, nfeat=nfeat)
    n_games, n_states = len(np.unique(g)), len(y)
    del g
    print(f'{rn}: {n_games:,} games, {n_states:,} sym-aug states ({time.time() - t0:.0f}s load)')
    rec = dict(run=rn, model=model, size=size, size_label=size_label(size), seed=seed, n_games=int(n_games),
               n_states=int(n_states))
    if model == 'lgb54es':
        import lightgbm as lgb
        param = {'num_leaves': hp, 'objective': 'binary', 'metric': 'binary_logloss', 'boosting': 'gbdt',
                 'learning_rate': CB_LR, 'verbose': -1, 'num_threads': 4, 'seed': seed}
        ds = lgb.Dataset(X, y, free_raw_data=True)
        Xv, yv, _ = load_set('val', nfeat=nfeat)
        dv = lgb.Dataset(Xv, yv, reference=ds)
        t1 = time.time()
        bst = lgb.train(param, ds, num_boost_round=CB_MAX_ITERS, valid_sets=[dv],
                        callbacks=[lgb.early_stopping(CB_OD_WAIT, verbose=False), lgb.log_evaluation(100)])
        rec.update(num_leaves=hp, learning_rate=CB_LR, best_iteration=int(bst.best_iteration),
                   train_s=round(time.time() - t1, 1), val_logloss=float(bst.best_score['valid_0']['binary_logloss']))
        bst.save_model(os.path.join(MODELS, rn + '.mdl'), num_iteration=bst.best_iteration)
        del ds, dv, X, y, Xv
    elif model.startswith('lgb'):
        import lightgbm as lgb
        nl, nt = LGB_CAPACITY[size]
        param = {'num_leaves': nl, 'objective': 'binary', 'metric': 'binary_logloss', 'boosting': 'gbdt',
                 'verbose': -1, 'num_threads': 4, 'seed': seed}
        ds = lgb.Dataset(X, y, free_raw_data=True)
        t1 = time.time()
        bst = lgb.train(param, ds, num_boost_round=nt)
        rec.update(num_leaves=nl, num_trees=nt, train_s=round(time.time() - t1, 1))
        del ds, X, y
        gc.collect()
        path = os.path.join(MODELS, rn + '.mdl')
        bst.save_model(path)
        Xv, yv, _ = load_set('val', nfeat=nfeat)
        rec['val_logloss'] = logloss(yv, bst.predict(Xv))
    else:
        from catboost import CatBoostClassifier, Pool
        tr = Pool(X, y.astype(np.int32))
        del X, y
        gc.collect()
        Xv, yv, _ = load_set('val', nfeat=nfeat)
        va = Pool(Xv, yv.astype(np.int32))
        del Xv
        gc.collect()
        clf = CatBoostClassifier(loss_function='Logloss', iterations=CB_MAX_ITERS, learning_rate=CB_LR,
                                 depth=hp, thread_count=4, random_seed=seed, od_type='Iter',
                                 od_wait=CB_OD_WAIT, use_best_model=True, verbose=100,
                                 train_dir=os.path.join(SCRATCH, 'catboost_info'), allow_writing_files=False)
        t1 = time.time()
        clf.fit(tr, eval_set=va)
        rec.update(depth=hp, learning_rate=CB_LR, best_iteration=int(clf.get_best_iteration()),
                   tree_count=int(clf.tree_count_), train_s=round(time.time() - t1, 1),
                   val_logloss=float(clf.get_best_score()['validation']['Logloss']))
        clf.save_model(os.path.join(MODELS, rn + '.cbm'))
    rec['total_s'] = round(time.time() - t0, 1)
    print(f'{rn}: {rec}')
    with open(rec_path, 'w') as fh:
        json.dump(rec, fh, indent=1)
    return rec


# ---------------------------------------------------------------- predict

def trained_runs() -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(RUNS, '*.json'))):
        with open(p) as fh:
            out.append(json.load(fh))
    return out


def predict(ren: bool) -> None:
    import lightgbm as lgb
    os.makedirs(PREDS, exist_ok=True)
    X, y, g = load_set('test', sym=True, nfeat=54)
    np.save(os.path.join(PREDS, 'y.npy'), y)
    np.save(os.path.join(PREDS, 'g.npy'), g)
    print(f'test: {len(np.unique(g)):,} games, {len(y):,} sym-aug states')
    CH = 1_000_000

    def chunked(fn):
        return np.concatenate([fn(X[lo:lo + CH]) for lo in range(0, len(X), CH)]).astype(np.float32)

    todo = [(r['run'], r['model']) for r in trained_runs()] + [('preferred', 'lgb52')]
    for rn, model in todo:
        out = os.path.join(PREDS, rn + '.npy')
        if os.path.exists(out):
            continue
        t0 = time.time()
        if model.startswith('lgb'):
            bst = lgb.Booster(model_file=PREFERRED if rn == 'preferred' else os.path.join(MODELS, rn + '.mdl'))
            nf = 52 if model == 'lgb52' else 54
            assert bst.num_feature() == nf, (rn, bst.num_feature())
            z = chunked(lambda A: bst.predict(A[:, :nf], raw_score=True, num_threads=4))
        else:
            from catboost import CatBoostClassifier
            clf = CatBoostClassifier()
            clf.load_model(os.path.join(MODELS, rn + '.cbm'))
            z = chunked(lambda A: clf.predict(A, prediction_type='RawFormulaVal', thread_count=4))
        np.save(out, z)
        print(f'  {rn}: {time.time() - t0:.0f}s')
    if ren:
        _predict_ren(X)


def _predict_ren(X) -> None:
    """Ren students: stored per-teacher-leaf values gathered on the preferred model's leaf ids."""
    import lightgbm as lgb
    from model_compression import forest_codec as fc
    from model_compression import holdout_eval as HE
    models = HE.load_models()
    todo = [nm for nm in models if not os.path.exists(os.path.join(PREDS, nm + '.npy'))]
    if not todo:
        return
    bst = lgb.Booster(model_file=PREFERRED)
    trees = fc.parse_lgb_model(PREFERRED)
    nl = np.array([len(t.leaf_value) for t in trees])
    offset = np.concatenate([[0], np.cumsum(nl)[:-1]])
    Z = {nm: np.empty(len(X), np.float32) for nm in todo}
    max_err = 0.0
    CH = 500_000
    for lo in range(0, len(X), CH):
        A = np.ascontiguousarray(X[lo:lo + CH, :52])
        leaves = bst.predict(A, pred_leaf=True, num_threads=4).astype(np.int64) + offset
        for nm in todo:
            md = models[nm]
            Z[nm][lo:lo + CH] = md['lv'][leaves].sum(1) + md['b']
            idx = np.arange(0, len(A), 97)  # spot-check the gather against the decoded .kqf bytes
            max_err = max(max_err, float(np.abs(md['flat'].predict_raw(A[idx]) - Z[nm][lo:lo + CH][idx]).max()))
    assert max_err < 1e-4, max_err
    print(f'  Ren students: {len(todo)}, decoded-bytes spot check max |dz| = {max_err:.1e}')
    for nm in todo:
        np.save(os.path.join(PREDS, nm + '.npy'), Z[nm])
    with open(os.path.join(PREDS, 'ren_bytes.json'), 'w') as fh:
        json.dump({nm: models[nm]['bytes'] for nm in models}, fh)


# ---------------------------------------------------------------- analysis

def auc_ranks(z):
    u, inv = np.unique(z, return_inverse=True)
    return inv, len(u)


def weighted_auc(rank, nr, y, w) -> float:
    """Exact (tie-aware) AUC with per-state weights w (model_compression/holdout_eval.py)."""
    pos = np.bincount(rank, weights=w * y, minlength=nr)
    neg = np.bincount(rank, weights=w * (1 - y), minlength=nr)
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def metrics(y, z):
    q = sigmoid(z.astype(np.float64))
    qq = np.clip(q, 1e-12, 1 - 1e-12)
    ll = -(y * np.log(qq) + (1 - y) * np.log(1 - qq))
    br = (q - y) ** 2
    bins = np.minimum((q * 10).astype(np.int64), 9)
    ece = float(np.abs(np.bincount(bins, weights=q - y, minlength=10)).sum() / len(y))
    r, nr = auc_ranks(z)
    return dict(logloss=float(ll.mean()), brier=float(br.mean()), auc=weighted_auc(r, nr, y, np.ones(len(y))),
                ece10=ece), ll, br


def ci(bs, pt) -> dict:
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(point=float(pt), boot_sd=float(bs.std()), ci95=[float(lo), float(hi)], p_le_0=float((bs <= 0).mean()))


def analyze(n_boot: int, seed: int, auc_states: int) -> dict:
    y_all = np.load(os.path.join(PREDS, 'y.npy')).astype(np.float64)
    g_all = np.load(os.path.join(PREDS, 'g.npy'))
    runs = {r['run']: r for r in trained_runs()}
    # final CatBoost depth / lgb54es leaves: the one chosen at 100K seed 0 (smaller val loss)
    chosen = {m: choose_hp(m) for m in HP if any(r['model'] == m for r in runs.values())}
    cb_depth = chosen['cb54']
    groups: dict[str, list[str]] = {}
    for rn, r in runs.items():
        if r['model'] in HP and r[HP[r['model']][0]] != chosen[r['model']]:
            continue
        groups.setdefault(f'{r["model"]}_{r["size_label"]}', []).append(rn)
    ren_bytes = {}
    if os.path.exists(os.path.join(PREDS, 'ren_bytes.json')):
        with open(os.path.join(PREDS, 'ren_bytes.json')) as fh:
            ren_bytes = json.load(fh)
    singles = ['preferred'] + sorted(ren_bytes, key=lambda nm: ren_bytes[nm])
    ref = 'lgb52_full'
    assert ref in groups, 'need the full-pool LightGBM-52 runs'
    ren_fit = np.unique(np.load(REN_FIT)['fit_g']) if ren_bytes else np.zeros(0, np.int64)
    test_ids = load_ids('test')
    subsets = {'all': test_ids, 'tournament': load_ids('test_tournament'),
               'all_minus_ren_fit': test_ids[~np.isin(test_ids, ren_fit)]}
    subsets['tournament_minus_ren_fit'] = subsets['tournament'][~np.isin(subsets['tournament'], ren_fit)]
    res: dict = dict(n_boot=n_boot, boot_seed=seed, cb_depth=cb_depth, chosen_hp=chosen, groups=groups,
                     runs=runs, ren_bytes=ren_bytes, test={})
    for sname, sids in subsets.items():
        t0 = time.time()
        sel = np.isin(g_all, sids)
        y, g = y_all[sel], g_all[sel]
        ug, gi = np.unique(g, return_inverse=True)
        G = len(ug)
        n_g = np.bincount(gi, minlength=G).astype(np.float64)
        rng = np.random.default_rng(seed)
        C = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot)]).astype(np.float64)
        denom = C @ n_g
        srng = np.random.default_rng(seed + 1)
        sub = np.sort(srng.choice(len(y), auc_states, replace=False)) if len(y) > auc_states else np.arange(len(y))
        ys, gs = y[sub], gi[sub]

        per_run = {}
        out: dict = dict(n_games=int(G), n_states=int(len(y)), runs={}, groups={}, singles={}, diffs={})
        # every trained run, and singles
        names = [rn for rns in groups.values() for rn in rns] + singles
        for nm in names:
            z = np.load(os.path.join(PREDS, nm + '.npy'), mmap_mode='r')[sel].astype(np.float64)
            m, ll, br = metrics(y, z)
            per_run[nm] = (np.bincount(gi, weights=ll, minlength=G), np.bincount(gi, weights=br, minlength=G),
                           z[sub])
            (out['singles'] if nm in singles else out['runs'])[nm] = m
        # group = mean over seeds: per-game sums averaged, AUC on mean logit
        per = {}
        for gname, rns in groups.items():
            ms = [out['runs'][rn] for rn in rns]
            agg = {k: dict(mean=float(np.mean([m[k] for m in ms])), std=float(np.std([m[k] for m in ms], ddof=1))
                           if len(ms) > 1 else 0.0, min=float(min(m[k] for m in ms)), max=float(max(m[k] for m in ms)))
                   for k in ms[0]}
            agg['n_seeds'] = len(rns)
            out['groups'][gname] = agg
            per[gname] = tuple(np.mean([per_run[rn][i] for rn in rns], axis=0) for i in range(3))
        for nm in singles:
            per[nm] = per_run[nm]
        aucr = {k: auc_ranks(v[2]) for k, v in per.items()}

        def boot_auc(k):
            return np.array([weighted_auc(*aucr[k], ys, C[i][gs]) for i in range(n_boot)])

        auc_cache: dict = {}

        def diff(a, b):
            """a - b, paired over games."""
            la, ba, _ = per[a]
            lb, bb, _ = per[b]
            for k in (a, b):
                if k not in auc_cache:
                    auc_cache[k] = boot_auc(k)
            dl = (C @ (la - lb)) / denom
            db = (C @ (ba - bb)) / denom
            pa = weighted_auc(*aucr[a], ys, np.ones(len(ys))) - weighted_auc(*aucr[b], ys, np.ones(len(ys)))
            return dict(logloss=ci(dl, (la - lb).sum() / n_g.sum()), brier=ci(db, (ba - bb).sum() / n_g.sum()),
                        auc=ci(auc_cache[a] - auc_cache[b], pa))

        pairs = [(gname, ref) for gname in groups if gname != ref] + [('preferred', ref)]
        for lbl in [size_label(s) for s in SIZES]:
            if f'cb54_{lbl}' in groups and f'lgb54_{lbl}' in groups:
                pairs.append((f'cb54_{lbl}', f'lgb54_{lbl}'))
            if f'lgb54_{lbl}' in groups and f'lgb52_{lbl}' in groups:
                pairs.append((f'lgb54_{lbl}', f'lgb52_{lbl}'))
            if f'cb54_{lbl}' in groups and f'lgb52_{lbl}' in groups:
                pairs.append((f'cb54_{lbl}', f'lgb52_{lbl}'))
            if f'cb54_{lbl}' in groups and f'lgb54es_{lbl}' in groups:
                pairs.append((f'cb54_{lbl}', f'lgb54es_{lbl}'))
        pairs += [(nm, 'preferred') for nm in singles[1:]]
        for a, b in pairs:
            out['diffs'][f'{a} - {b}'] = diff(a, b)
        tl = per[ref][0]
        out['ref_logloss_ci95'] = [float(x) for x in np.quantile((C @ tl) / denom, [0.025, 0.975])]
        out['auc_bootstrap_states'] = int(len(sub))
        res['test'][sname] = out
        print(f'{sname}: {G} games, {len(y):,} states ({time.time() - t0:.0f}s)')
        for gname in sorted(out['groups']):
            a = out['groups'][gname]
            print(f'  {gname:<14} LL {a["logloss"]["mean"]:.5f} +- {a["logloss"]["std"]:.5f}  '
                  f'AUC {a["auc"]["mean"]:.5f}  n={a["n_seeds"]}')
        for k, d in out['diffs'].items():
            print(f'  {k:<28} dLL {d["logloss"]["point"]:+.5f} [{d["logloss"]["ci95"][0]:+.5f},'
                  f'{d["logloss"]["ci95"][1]:+.5f}]')
        del C
    with open(os.path.join(HERE, 'results.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    plot(res)
    return res


def choose_hp(model: str) -> int:
    key, tag, grid = HP[model]
    best = None
    for d in grid:
        p = os.path.join(RUNS, f'{run_name(model, 100_000, 0)}_{tag}{d}.json')
        if os.path.exists(p):
            with open(p) as fh:
                v = json.load(fh)['val_logloss']
            if best is None or v < best[1]:
                best = (d, v)
    assert best is not None, f'run the {key} selection for {model} first'
    return best[0]


def plot(res: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'lgb52': 'LightGBM 52 (teacher recipe)', 'lgb54': 'LightGBM 54 (+berry difficulty)',
              'cb54': f'CatBoost 54 (depth {res["cb_depth"]}, early-stopped)',
              'lgb54es': f'LightGBM 54 ({res["chosen_hp"].get("lgb54es")} leaves, early-stopped)'}
    colors = {'lgb52': '#1f77b4', 'lgb54': '#2ca02c', 'cb54': '#d62728', 'lgb54es': '#ff7f0e'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, sname, title in zip(axes, ('all', 'tournament'), ('All QF test games', 'Tournament test games')):
        out = res['test'][sname]
        for model in ('lgb52', 'lgb54', 'lgb54es', 'cb54'):
            pts = []
            for gname, rns in res['groups'].items():
                if not gname.startswith(model + '_'):
                    continue
                n = np.mean([res['runs'][rn]['n_games'] for rn in rns])
                a = out['groups'][gname]['logloss']
                pts.append((n, a['mean'], a['std']))
            if not pts:
                continue
            pts.sort()
            n, m, s = map(np.array, zip(*pts))
            ax.plot(n, m, 'o-', color=colors[model], label=labels[model])
            ax.fill_between(n, m - s, m + s, color=colors[model], alpha=0.2)
        pref = out['singles']['preferred']['logloss']
        ax.axhline(pref, color='k', ls='--', lw=1, label='current preferred model (to 2026-01-15)')
        ax.set_xscale('log')
        ax.set_xlabel('training games (pre-2026-05-01 QF pool)')
        ax.set_ylabel('test log-loss (sym-aug, all states)')
        ax.set_title(f'{title} ({out["n_games"]:,} games)')
        ax.grid(alpha=0.3, which='both')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'scaling_logloss.png'), dpi=130)


# ---------------------------------------------------------------- tables

def tables() -> None:
    """Markdown tables for README.md from results.json."""
    with open(os.path.join(HERE, 'results.json')) as fh:
        res = json.load(fh)
    models = [m for m in ('lgb52', 'lgb54', 'lgb54es', 'cb54') if any(g.startswith(m + '_') for g in res['groups'])]
    labels = [size_label(s) for s in SIZES]
    T = res['test']

    def f(d, k='logloss'):
        return f'{d[k]["mean"]:.5f} ± {d[k]["std"]:.5f}'

    def dci(d, k='logloss', p=5):
        x = d[k]
        b = '**' if x['ci95'][0] > 0 or x['ci95'][1] < 0 else ''
        return f'{b}{x["point"]:+.{p}f} [{x["ci95"][0]:+.{p}f}, {x["ci95"][1]:+.{p}f}]{b}'

    for sname in ('all', 'tournament'):
        print(f'\n#### Test {sname}: log-loss, mean ± std over seeds (n seeds)\n')
        print('| Model | ' + ' | '.join(labels) + ' |')
        print('|---|' + '---:|' * len(labels))
        for m in models:
            row = []
            for lbl in labels:
                g = T[sname]['groups'].get(f'{m}_{lbl}')
                row.append(f'{f(g)} ({g["n_seeds"]})' if g else '')
            print(f'| {m} | ' + ' | '.join(row) + ' |')
        print(f'| preferred (to 2026-01-15) | ' + ' | '.join([''] * (len(labels) - 1)) +
              f' | {T[sname]["singles"]["preferred"]["logloss"]:.5f} |')
    for sname in ('all', 'tournament'):
        print(f'\n#### Test {sname}: Brier / AUC / ECE10 (seed means)\n')
        print('| Model | Size | Brier | AUC | ECE10 |')
        print('|---|---|---:|---:|---:|')
        for m in models:
            for lbl in labels:
                g = T[sname]['groups'].get(f'{m}_{lbl}')
                if g:
                    print(f'| {m} | {lbl} | {g["brier"]["mean"]:.5f} | {g["auc"]["mean"]:.5f} | {g["ece10"]["mean"]:.4f} |')
        p = T[sname]['singles']['preferred']
        print(f'| preferred | (to 2026-01-15) | {p["brier"]:.5f} | {p["auc"]:.5f} | {p["ece10"]:.4f} |')
    for sname in ('all', 'tournament'):
        print(f'\n#### Test {sname}: paired differences (game-level bootstrap, 95% CI)\n')
        print('| Comparison | Δ log-loss | Δ Brier | Δ AUC |')
        print('|---|---|---|---|')
        for k, d in T[sname]['diffs'].items():
            if k.startswith('ren_'):
                continue
            print(f'| {k} | {dci(d)} | {dci(d, "brier")} | {dci(d, "auc")} |')
    for sname in ('all_minus_ren_fit', 'tournament_minus_ren_fit'):
        print(f'\n#### Ren students vs preferred, test {sname} ({T[sname]["n_games"]:,} games)\n')
        print('| Student | Bytes | Δ log-loss | Δ Brier | Δ AUC |')
        print('|---|---:|---|---|---|')
        for k, d in T[sname]['diffs'].items():
            if k.startswith('ren_'):
                nm = k.split(' ')[0]
                print(f'| {nm} | {res["ren_bytes"][nm]:,} | {dci(d)} | {dci(d, "brier")} | {dci(d, "auc")} |')


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['split', 'materialize', 'train', 'predict', 'analyze', 'tables'])
    ap.add_argument('--which', nargs='+', default=['val', 'test', 'train'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--model', choices=['lgb52', 'lgb54', 'cb54', 'lgb54es'])
    ap.add_argument('--size', type=int, default=FULL, help='train games; 0 = whole pool')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hp', type=int, default=None, help='cb54: depth; lgb54es: num_leaves '
                    '(default: the value chosen on val at 100K seed 0)')
    ap.add_argument('--depth', dest='hp', type=int, help='alias of --hp')
    ap.add_argument('--no-ren', action='store_true')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--auc-states', type=int, default=500_000)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.cmd == 'split':
        split()
    elif args.cmd == 'materialize':
        materialize(args.which, args.seeds)
    elif args.cmd == 'train':
        hp = args.hp if args.model not in HP or args.hp else choose_hp(args.model)
        train(args.model, args.size, args.seed, hp)
    elif args.cmd == 'predict':
        predict(not args.no_ren)
    elif args.cmd == 'tables':
        tables()
    else:
        analyze(args.n_boot, args.seed, args.auc_states)


if __name__ == '__main__':
    main()
