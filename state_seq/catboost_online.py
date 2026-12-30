#!/usr/bin/env python3
"""CatBoost-60 per-state win model with the online pregame logit, fold-k holdout on the queen cache.

The online counterpart of the deleted catboost_team.py (same recipe and states: keep 0.1, depth 7, lr 0.05, symmetric
training, held-out prediction = mean of the state and its team swap). Every pregame input comes from
pregame_online_f<k>.npz (online_ridge.py --fold k): past visible games only, fold k never updates anything.
Arms:
  oridge         cb60 + the online ridge logit with its tournament team terms (blue's view, negated by the swap)
  oridge_noteam  cb60 + the online ridge logit without team terms
  oridge_sess    cb60 + the online ridge logit with team terms and cabinet-seat terms (online_ridge_sess.py,
                 pregame_online_sess_f<k>.npz)
Objectives (--objectives, each arm is trained once per objective):
  binary  Logloss on blue wins ('CB <arm>')
  end6    6-way MultiClass on winner x win condition (intents/int_end.npy, END_NAMES; the swap maps a class through
          END_SWAP), P(blue) = sum of the three blue classes ('CB6 <arm>'). One oblivious tree per round with a
          6-vector per leaf, so the condition labels act as an aux target on the shared splits. Early stopping is on the
          6-way loss. Also reports the held-out 6-way cross-entropy.
  end6t<e1>[_<e2>...]  winner x condition x time-to-end bucket (seconds until the game's last state, edges e1 < e2 ...,
          e.g. end6t30 = 12 classes: ends within 30 s or later; end6t15_45 = 18 classes). The swap flips the winner and
          keeps condition and bucket; P(blue) = sum of the blue classes ('CB6t<edges> <arm>'). The 6-way CE is reported
          after summing out the time bucket.
Compared on the same held-out states with cb60 alone (runs/catboost_pregame/preds_f<k>.npz, no player inputs) and the
online GRUs (runs/mem_pre_queens/*@online_f<k>_s0.npz), plus fixed equal-logit CatBoost + GRU ensembles (nothing fitted
on held-out games).

Writes runs/catboost_online[_tag]/preds_f<k>[_s<seed>].npz and results_catboost_online[_tag]_f<k>_s<seed>.{txt,json}
after each arm.
usage: ~/envs/kquity/bin/python state_seq/catboost_online.py [--fold 0] [--seed 0] [--arms oridge,oridge_noteam]
       [--objectives binary,end6]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from symmetry import swap_teams  # noqa: E402
from build_intents import END_NAMES, END_SWAP  # noqa: E402

GRUS = {'GRU oridge': 'mem_pre_queens/ne+in+end@seat@pre-oridge@rates-attn@online{role}_f{k}_s0',
        'GRU oridge_noteam': 'mem_pre_queens/ne+in+end@seat@pre-oridge_noteam@rates-attn@online{role}_f{k}_s0'}
# fold 0's online GRUs predate seat-role order (pid order, '@online'); folds 1-4 are '@online@role'


def bce(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(d, gi, sel=None, B=1000):
    ng = gi.max() + 1 if sel is None else len(sel)
    gs = np.bincount(gi, weights=d, minlength=ng); gn = np.bincount(gi, minlength=ng).astype(float)
    m = gn > 0
    if sel is not None:
        m &= sel
    gs, gn = gs[m], gn[m]
    b = np.random.default_rng(0).integers(0, len(gs), (B, len(gs)))
    v = 1000 * gs[b].sum(1) / gn[b].sum(1)
    return 1000 * gs.sum() / gn.sum(), [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def swap(X):
    s, _ = swap_teams(X[:, :60], np.zeros(len(X), np.int8))
    return np.concatenate([s, -X[:, 60:]], 1)


def pt():
    return subprocess.run(['date', '+%Y-%m-%d %H:%M:%S %Z'], env={**os.environ, 'TZ': 'America/Los_Angeles'},
                          capture_output=True, text=True).stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--arms', default='oridge,oridge_noteam')
    ap.add_argument('--keep', type=float, default=0.1)
    ap.add_argument('--depth', type=int, default=7)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0, help='CatBoost seed; also shifts the state subsample (42 + seed)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--objectives', default='binary', help='comma list of binary, end6')
    a = ap.parse_args(argv)
    from catboost import CatBoostClassifier
    t0 = time.time(); k = a.fold
    d = os.path.join(a.cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy')); G = len(off) - 1
    gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    X60 = np.load(os.path.join(d, 'features60_lag.npy'), mmap_mode='r')
    lab = np.load(os.path.join(d, 'labels.npy'), mmap_mode='r')
    iend = np.load(os.path.join(d, 'intents', 'int_end.npy'), mmap_mode='r')
    tourn = np.load(os.path.join(d, 'team.npz'))['tournament']
    cols, names = [], []
    for fn in (f'pregame_online_f{k}.npz', f'pregame_online_sess_f{k}.npz'):   # sess: online_ridge_sess.py
        if os.path.exists(os.path.join(d, fn)):
            z = np.load(os.path.join(d, fn))
            assert int(z['fold']) == k and (z['gid'] == gid).all()
            for j, c in enumerate(z['names']):
                if c not in names:
                    names.append(str(c)); cols.append(z['logit'][:, j])
    pz = dict(logit=np.stack(cols, 1))
    lens = np.diff(off); gall = np.repeat(np.arange(G), lens)
    er = np.flatnonzero(gid[gall] % 5 == k)    # held-out = every state of the fold-k games
    egi = gall[er]; ye = np.asarray(lab[er]).astype(np.float64)
    preds = {}
    rp = os.path.join(HERE, 'runs', 'catboost_pregame', f'preds_f{k}.npz')
    if os.path.exists(rp):   # cb60 without player inputs (fold 0 only)
        ref = np.load(rp); assert (ref['rows'] == er).all()
        preds['cb60'] = ref['cb60'].astype(np.float64)
    for n, f in GRUS.items():
        p = next((q for q in (os.path.join(HERE, 'runs', f.format(k=k, role=r) + '.npz') for r in ('', '@role'))
                  if os.path.exists(q)), None)
        if p:
            z = np.load(p)
            if len(z['rows']) == len(er) and (z['rows'] == er).all():
                preds[n] = 1 / (1 + np.exp(-z['logit'].astype(np.float64)))
            else:
                print(f'  {n}: held-out rows differ, skipped', flush=True)
    test_g = gid % 5 == k
    rng = np.random.default_rng(42 + a.seed)
    tr_rows = np.flatnonzero(~test_g[gall] & (rng.random(int(off[-1])) < a.keep))
    tgi = gall[tr_rows]
    ids = np.unique(gid[tgi]); vg = ids[np.random.default_rng(42).random(len(ids)) < .1]
    val = np.isin(gid[tgi], vg)
    Xr = np.asarray(X60[tr_rows]); yr = np.asarray(lab[tr_rows]); Xe60 = np.asarray(X60[er])
    er6 = np.asarray(iend[tr_rows]).astype(np.int64); ee6 = np.asarray(iend[er]).astype(np.int64)
    assert ((er6 < 3) == (yr == 1)).all() and ((ee6 < 3) == (ye == 1)).all()   # classes 0-2 = blue wins = label 1
    prior6 = np.bincount(er6, minlength=6) / len(er6); end_ce = {}
    ts = np.load(os.path.join(d, 'timestamps.npy'), mmap_mode='r')
    tend = np.asarray(ts)[off[1:] - 1]
    rem_tr = tend[tgi] - np.asarray(ts[tr_rows]); rem_te = tend[egi] - np.asarray(ts[er])   # target only, never an input
    sfx = f'_{a.tag}' if a.tag else ''
    odir = os.path.join(HERE, 'runs', f'catboost_online{sfx}'); os.makedirs(odir, exist_ok=True)
    res = os.path.join(HERE, f'results_catboost_online{sfx}_f{k}_s{a.seed}')
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
    out = dict(cmd=' '.join(sys.argv), args=vars(a), git=git, start=pt(), arms={})
    print(f'fold {k}: train states {len(tr_rows):,}, held-out {len(er):,} ({time.time() - t0:.0f}s)', flush=True)
    subs = {'all': None, 'tournament': tourn >= 0, 'casual': tourn < 0}
    for arm, obj in [(x, o) for x in a.arms.split(',') for o in a.objectives.split(',')]:
        ta = time.time(); pre = pz['logit'][:, names.index(arm)].astype(np.float32)
        Xa = np.concatenate([Xr, pre[tgi, None]], 1); Xe = np.concatenate([Xe60, pre[egi, None]], 1)
        Xt = np.concatenate([Xa[~val], swap(Xa[~val])]); Xv = np.concatenate([Xa[val], swap(Xa[val])])
        if obj == 'binary':
            nm, loss, akey = f'CB {arm}', 'Logloss', arm
            yt = np.r_[yr[~val], 1 - yr[~val]]; yv = np.r_[yr[val], 1 - yr[val]]
        elif obj.startswith('end6'):
            edges = [float(x) for x in obj[5:].split('_')] if obj.startswith('end6t') else []
            nb = len(edges) + 1; ncls = 6 * nb
            tb = np.searchsorted(edges, rem_tr, side='right') if edges else np.zeros(len(rem_tr), np.int64)
            cl = er6 * nb + tb; cswap = (END_SWAP[:, None] * nb + np.arange(nb)).ravel()   # cswap[c] = swapped class
            nm, loss, akey = f'CB{obj[3:]} {arm}', 'MultiClass', f'{arm}@{obj}'
            yt = np.r_[cl[~val], cswap[cl[~val]]]; yv = np.r_[cl[val], cswap[cl[val]]]
            if edges:
                print(f'  {obj}: {ncls} classes, train time buckets {np.bincount(tb, minlength=nb) / len(tb)}', flush=True)
        else:
            raise SystemExit(f'unknown objective {obj}')
        m = CatBoostClassifier(iterations=6000, depth=a.depth, learning_rate=a.lr, loss_function=loss,
                               thread_count=a.threads, random_seed=a.seed, allow_writing_files=False,
                               early_stopping_rounds=40)
        m.fit(Xt, yt, eval_set=(Xv, yv), verbose=500)
        if obj == 'binary':
            p = m.predict_proba(Xe)[:, 1]; ps = m.predict_proba(swap(Xe))[:, 1]
        else:   # symmetric: average the state with its swap mapped back through cswap; then sum out the time bucket
            assert [int(c) for c in m.classes_] == list(range(ncls)), m.classes_
            qf = 0.5 * (m.predict_proba(Xe) + m.predict_proba(swap(Xe))[:, cswap])
            q = qf.reshape(len(qf), 6, nb).sum(2)
            p = q[:, :3].sum(1); ps = 1 - p
            if edges:
                tbe = np.searchsorted(edges, rem_te, side='right')
                cet = -np.log(np.clip(qf[np.arange(len(qf)), ee6 * nb + tbe], 1e-7, 1))
                pb = np.bincount(cl, minlength=ncls) / len(cl)
                end_ce[nm + ' full'] = dict(mn=1000 * float(cet.mean()),
                                            prior_mn=1000 * float(-np.log(pb[ee6 * nb + tbe]).mean()),
                                            cond_given_winner_mn=float('nan'))
            qt = np.clip(q[np.arange(len(q)), ee6], 1e-7, 1); ce6 = -np.log(qt)
            pw = np.where(ee6 < 3, p, 1 - p)
            end_ce[nm] = dict(mn=1000 * float(ce6.mean()), prior_mn=1000 * float(-np.log(prior6[ee6]).mean()),
                              cond_given_winner_mn=1000 * float(np.mean(-np.log(np.clip(qt / pw, 1e-7, 1)))))
            np.savez_compressed(os.path.join(odir, f'{obj}_{arm}_f{k}_s{a.seed}.npz'), gid=gid[test_g],
                                ce6=np.bincount(egi, weights=ce6, minlength=G)[test_g],
                                q=q.astype(np.float16), names=np.array(END_NAMES))
        preds[nm] = 0.5 * (p + 1 - ps)
        g = f'GRU {arm}' if f'GRU {arm}' in preds else 'GRU oridge'
        if g in preds:   # fixed equal-logit average, nothing fitted on held-out games
            preds[nm.replace('CB', 'CB+GRU', 1)] = 1 / (1 + np.exp(-0.5 * (logit(preds[nm]) + logit(preds[g]))))
        ev = m.get_evals_result()
        out['arms'][akey] = dict(rounds=int(m.tree_count_), seconds=round(time.time() - ta),
                                 eval_curve=[float(x) for x in ev['validation'][loss][::10]])
        out['end6_heldout'] = end_ce
        m.save_model(os.path.join(odir, f'{akey}_f{k}_s{a.seed}.cbm'))
        print(f'  {akey}: {m.tree_count_} rounds, {time.time() - ta:.0f}s', flush=True)
        np.savez_compressed(os.path.join(odir, f'preds_f{k}_s{a.seed}.npz'), rows=er, y=ye,
                            **{n.replace('+', 'P').replace(' ', '_'): v.astype(np.float32) for n, v in preds.items()})
        L = {n: bce(v, ye) for n, v in preds.items()}
        lines = [f'catboost_online{sfx} fold {k} seed {a.seed} (keep {a.keep}, depth {a.depth}, lr {a.lr}): held-out mn '
                 f'per state, {len(er):,} states; deltas paired game bootstrap 95%', '',
                 f'  {"":28s} {"all":>8s} {"tourn":>8s} {"casual":>8s}']
        out['heldout_mn'] = {}
        for n, v in L.items():
            r = {sn: boot(v, egi, sel)[0] for sn, sel in subs.items()}
            out['heldout_mn'][n] = r
            lines.append(f'  {n:28s} ' + ' '.join(f'{x:8.2f}' for x in r.values()))
        for n, e in end_ce.items():
            lines.append(f'  {n} 6-way end CE {e["mn"]:.1f} mn/state (class prior {e["prior_mn"]:.1f}); '
                         f'condition given true winner {e["cond_given_winner_mn"]:.1f}')
        lines.append('')
        out['deltas'] = {}
        pairs = [('CB6 oridge_sess', 'CB oridge_sess'), ('CB6 oridge', 'CB oridge'), ('CB6 oridge_sess', 'GRU oridge'),
                 ('CB+GRU6 oridge_sess', 'CB+GRU oridge_sess'),
                 ('CB oridge_sess', 'CB oridge'), ('CB oridge_sess', 'GRU oridge'), ('CB+GRU oridge_sess', 'GRU oridge'),
                 ('CB oridge', 'cb60'), ('CB oridge', 'CB oridge_noteam'), ('CB oridge', 'GRU oridge'),
                 ('CB oridge_noteam', 'GRU oridge_noteam'), ('CB+GRU oridge', 'GRU oridge'),
                 ('CB+GRU oridge_noteam', 'GRU oridge_noteam')]
        for m1, m0 in pairs:
            if m1 in L and m0 in L:
                dl = L[m1] - L[m0]; s = f'  {m1 + " - " + m0:40s}'
                for sn, sel in subs.items():
                    mv, ci = boot(dl, egi, sel)
                    s += f'  {sn} {mv:+6.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]'
                    out['deltas'].setdefault(f'{m1} - {m0}', {})[sn] = [mv, ci]
                lines.append(s)
        for m1 in L:   # every multiclass arm against the binary model on the same input
            pre_, _, arm_ = m1.partition(' ')
            m0 = f'CB+GRU {arm_}' if pre_.startswith('CB+GRU') else f'CB {arm_}'
            if pre_.startswith('CB') and pre_ not in ('CB', 'CB+GRU') and m0 in L and (m1, m0) not in pairs:
                dl = L[m1] - L[m0]; s = f'  {m1 + " - " + m0:40s}'
                for sn, sel in subs.items():
                    mv, ci = boot(dl, egi, sel)
                    s += f'  {sn} {mv:+6.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]'
                    out['deltas'].setdefault(f'{m1} - {m0}', {})[sn] = [mv, ci]
                lines.append(s)
        gs = {n: np.bincount(egi, weights=v, minlength=G)[test_g] for n, v in L.items()}
        np.savez_compressed(os.path.join(odir, f'game_loss_f{k}_s{a.seed}.npz'), gid=gid[test_g],
                            n=np.bincount(egi, minlength=G)[test_g], tourn=tourn[test_g],
                            **{n.replace('+', 'P').replace(' ', '_'): v for n, v in gs.items()})
        out['end'] = pt()
        open(res + '.txt', 'w').write('\n'.join(lines) + '\n'); json.dump(out, open(res + '.json', 'w'), indent=1)
        print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
