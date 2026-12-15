#!/usr/bin/env python3
"""Outcome (predictive) loss of Ren-pruned students vs the teacher on clean holdouts.

See HOLDOUT_EVAL.md. Three phases, each a subcommand (run in separate
processes to keep peak RSS low):

  build    Rebuild 5a-ren students (Ren et al. CVPR 2015 sibling-merge pruning +
           codebook) on the seed-0 harness data through rules_residual's own
           code path (Sets, leaf_gram, ren_path, Student.codebook), save each
           forest_codec blob to ren_models/ren_m{m}_K{K}.kqf plus a sidecar
           .npz with the per-teacher-leaf stored values (for fast scoring), and
           check the decoded model's KL on the full harness eval set against
           results_rules_seed0.json.
  holdout  Materialize the three holdouts (sym-augmented, as the harness does)
           and score the teacher + every student. Students are scored by
           gathering their stored per-teacher-leaf values on the teacher's leaf
           ids; that gather is checked against the decoded .kqf bytes
           (FlatForest.predict_raw) on every tournament row and on every 80th
           row of the QF holdout (max |diff| < 1e-6).
  analyze  Metrics + game-level paired bootstrap -> results_holdout_eval.json.

Holdout (a) post-cutoff QF: QF games with id > 1,718,882 (the newest game in the
teacher's training export), minus the seed-0 fit-set games (which the Ren
refits were fit on) and minus all late-tournament game ids. Frozen list:
holdout_post_teacher_game_ids.txt. All states (rel_ts > 5 s, as in training)
are used; peak RSS of the holdout phase is ~2.5 GB.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import numpy.typing as npt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_compression import forest_codec as fc  # noqa: E402
from model_compression import harness as H  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, 'ren_models')
CACHE = os.environ.get('KQ_COMPRESSION_CACHE', '/tmp/claude-0/s/487055421255/scratchpad/cache')
CUTOFF = 1_718_882  # newest game id in the teacher's training export (2026-01-15)
IDS_FILE = os.path.join(HERE, 'holdout_post_teacher_game_ids.txt')
TOUR_OLD = H.HOLDOUT
TOUR_2026 = os.path.join(H.DATA, 'late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg')
TOUR_2026_ALL = os.path.join(H.DATA, 'late_tournament_games_2026/encoded/all_games.kqg')
# (m, K): Ren leaf count after pruning, codebook size.
POINTS = [(1500, 32), (2000, 32), (3000, 32), (4000, 64), (6000, 64), (6000, 256), (8000, 64)]
# ren_path's step sizes are clipped at the largest remaining checkpoint, so the
# path depends on the checkpoint list. These reproduce results_rules_seed0.json:
# run 1 used 6000,4000,3000,2000,1500,... and run 2 used 8000,1000,...
PATHS = [[6000, 4000, 3000, 2000, 1500], [8000]]
HOLDOUTS = ['post_qf', 'tour_old', 'tour_2026']


def name(m: int, K: int) -> str:
    return f'ren_m{m}_K{K}'


# ---------------------------------------------------------------- build

def build(seed: int) -> None:
    from model_compression import rules_residual as R
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(HERE, f'results_rules_seed{seed}.json')) as fh:
        prev = {r['label']: r for r in json.load(fh)['results'] if r['step'] == '5a-ren'}
    data = H.prepare_data(CACHE, seed, 6000, 1_000_000)
    S = R.Sets(data, seed)
    del data
    view = R.View(S)
    G, b, sw, swz = R.leaf_gram(S)
    report = []
    for cps in PATHS:
        want = {m: [K for mm, K in POINTS if mm == m] for m in cps}
        for m, b0, vals in R.ren_path(S, G, b, sw, swz, cps):
            for K in want.get(m, []):
                st = R.Student(S, vals, b0, [], {})
                # Student.codebook, unrolled so the stored per-leaf values are kept.
                vv = np.concatenate([st.beta, st.res_vals])
                wts = np.concatenate([st.rule_traffic(), st.res_traffic()])
                fixed_zero = bool(np.any(st.beta == 0))
                codes, cb = H.kmeans_codebook(vv, wts, K, seed, fixed_zero)
                cb, icpt = st.refit(codes, cb, fixed_zero)
                cb32 = cb.astype(np.float32)
                rv = cb32[codes].astype(np.float64)
                f = st.forest([int(c) for c in codes], [], fc.LEAF_CODE, cb32, icpt)
                # harness evaluation (also checks decoded bytes on 20k eval/tour rows)
                r = H.evaluate(view, f, f'{name(m, K)} (rebuilt)', '5a-ren',
                               dict(_leaf_vals=lambda nm, rv=rv: st.S.rule_logit(nm, rv)))
                blob, stats = fc.encode(f, use_refs=True)
                with open(os.path.join(MODELS_DIR, name(m, K) + '.kqf'), 'wb') as fh:
                    fh.write(blob)
                np.savez(os.path.join(MODELS_DIR, name(m, K) + '_leafvals.npz'),
                         leaf_vals=rv, intercept=np.float64(f.intercept))
                # independent check: decode the saved file, predict the FULL eval set
                with open(os.path.join(MODELS_DIR, name(m, K) + '.kqf'), 'rb') as fh:
                    flat = fc.decode(fh.read())
                ev = S.sets['eval']
                zd = np.concatenate([flat.predict_raw(ev['X'][lo:lo + 100_000])
                                     for lo in range(0, len(ev['X']), 100_000)])
                kl_dec = float(H.bernoulli_kl(ev['p'], H.sigmoid(zd)).mean())
                old = prev.get(f'5a ren m={m} K={K}')
                row = dict(model=name(m, K), m=m, K=K, bytes=len(blob), lzma_bytes=stats['lzma_bytes'],
                           eval_kl_rebuilt=r['eval_kl_mean'], eval_kl_decoded_full=kl_dec,
                           tour_kl_rebuilt=r['tour_kl_mean'],
                           eval_kl_prev=old and old['eval_kl_mean'], lzma_bytes_prev=old and old['lzma_bytes'])
                print('  ', row)
                report.append(row)
                if old is not None:
                    rel = abs(kl_dec - old['eval_kl_mean']) / old['eval_kl_mean']
                    assert rel < 1e-3, f'{name(m, K)}: decoded KL {kl_dec} vs previous {old["eval_kl_mean"]}'
    with open(os.path.join(MODELS_DIR, 'build_report.json'), 'w') as fh:
        json.dump(report, fh, indent=1)


# ---------------------------------------------------------------- holdouts

def holdout_ids(seed: int) -> npt.NDArray[np.int64]:
    from packed_games import read_game_ids
    qf = read_game_ids(H.QF)
    fit_g = np.load(os.path.join(CACHE, f'data_seed{seed}_g6000_s1000000.npz'))['fit_g']
    excl = np.concatenate([np.unique(fit_g), read_game_ids(TOUR_OLD), read_game_ids(TOUR_2026),
                           read_game_ids(TOUR_2026_ALL)])
    ids = np.sort(qf[(qf > CUTOFF) & ~np.isin(qf, excl)])
    print(f'post-cutoff QF: {int((qf > CUTOFF).sum())} games; excluded fit/tournament '
          f'{int(((qf > CUTOFF) & np.isin(qf, excl)).sum())}; holdout {len(ids)}')
    return ids


def load_models() -> dict:
    out = {}
    for m, K in POINTS:
        z = np.load(os.path.join(MODELS_DIR, name(m, K) + '_leafvals.npz'))
        with open(os.path.join(MODELS_DIR, name(m, K) + '.kqf'), 'rb') as fh:
            blob = fh.read()
        out[name(m, K)] = dict(lv=z['leaf_vals'], b=float(z['intercept']), flat=fc.decode(blob), bytes=len(blob))
    return out


def score_chunk(bst, offset, models, entries, drop: float, seed: int, verify_every: int):
    from event_codec import materialize_entries
    from symmetry import swap_teams
    X, y, g, _ = materialize_entries(entries, drop_state_probability=drop, seed=seed)
    sX, sy = swap_teams(X, y)
    n = len(y)
    X = np.concatenate([X, sX]); y = np.concatenate([y, sy]); g = np.concatenate([g, g])
    aug = np.concatenate([np.zeros(n, bool), np.ones(n, bool)])
    del sX
    zt = bst.predict(X, raw_score=True)
    leaves = bst.predict(X, pred_leaf=True).astype(np.int64) + offset
    Z = {'teacher': zt}
    max_err = 0.0
    idx = np.arange(0, len(y), verify_every)
    for nm, md in models.items():
        Z[nm] = md['lv'][leaves].sum(1) + md['b']
        zd = md['flat'].predict_raw(X[idx])
        max_err = max(max_err, float(np.abs(zd - Z[nm][idx]).max()))
    assert max_err < 1e-6, max_err
    return dict(y=y.astype(np.int8), g=g, aug=aug, **{k: v for k, v in Z.items()}), len(idx), max_err


def holdout(seed: int) -> None:
    import lightgbm as lgb
    from event_codec import read_packed_games
    ids = holdout_ids(seed)
    np.savetxt(IDS_FILE, ids, fmt='%d')
    bst = lgb.Booster(model_file=H.MODEL)
    trees = fc.parse_lgb_model(H.MODEL)
    nl = np.array([len(t.leaf_value) for t in trees])
    offset = np.concatenate([[0], np.cumsum(nl)[:-1]])
    models = load_models()
    specs = [('post_qf', H.QF, set(ids.tolist()), 0.0, 80),
             ('tour_old', TOUR_OLD, None, 0.0, 1),
             ('tour_2026', TOUR_2026, None, 0.0, 1)]
    for hname, path, keep, drop, vevery in specs:
        t0 = time.time()
        parts, buf, nver, err = [], [], 0, 0.0
        n_games = 0

        def flush():
            nonlocal nver, err
            if buf:
                d, nv, e = score_chunk(bst, offset, models, buf, drop, seed + len(parts), vevery)
                parts.append(d); nver += nv; err = max(err, e)
                buf.clear()
        for gid, data in read_packed_games(path):
            if keep is not None and gid not in keep:
                continue
            buf.append((gid, data)); n_games += 1
            if len(buf) >= 2000:
                flush()
                print(f'  {hname}: {n_games} games ({time.time() - t0:.0f}s)')
        flush()
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        print(f'{hname}: {n_games} games, {len(out["y"]):,} sym-aug states; decoded-bytes check on '
              f'{nver:,} rows x {len(models)} students, max |dz| = {err:.1e} ({time.time() - t0:.0f}s)')
        np.savez(os.path.join(CACHE, f'holdout_{hname}.npz'), n_verified=nver, max_err=err, **out)
        del out, parts


# ---------------------------------------------------------------- analysis

def auc_ranks(z: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.int64], int]:
    u, inv = np.unique(z, return_inverse=True)
    return inv, len(u)


def weighted_auc(rank, nr, y, w) -> float:
    """Exact (tie-aware) AUC with per-state weights w."""
    pos = np.bincount(rank, weights=w * y, minlength=nr)
    neg = np.bincount(rank, weights=w * (1 - y), minlength=nr)
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def metrics(y, z, zt) -> dict:
    q = H.sigmoid(z)
    qq = np.clip(q, 1e-12, 1 - 1e-12)
    ll = -(y * np.log(qq) + (1 - y) * np.log(1 - qq))
    br = (q - y) ** 2
    bins = np.minimum((q * 10).astype(np.int64), 9)
    cnt = np.bincount(bins, minlength=10)
    ece = float(np.abs(np.bincount(bins, weights=q - y, minlength=10)).sum() / len(y))
    r, nr = auc_ranks(z)
    return dict(logloss=float(ll.mean()), brier=float(br.mean()),
                auc=weighted_auc(r, nr, y, np.ones(len(y))), accuracy=float(((q > 0.5) == (y == 1)).mean()),
                ece10=ece, kl_teacher_student=float(H.bernoulli_kl(H.sigmoid(zt), q).mean()),
                ece_bin_counts=cnt.tolist()), ll, br


def analyze(n_boot: int, seed: int, auc_states: int) -> dict:
    models = ['teacher'] + [name(m, K) for m, K in POINTS]
    sizes = {name(m, K): os.path.getsize(os.path.join(MODELS_DIR, name(m, K) + '.kqf')) for m, K in POINTS}
    sizes['teacher'] = os.path.getsize(H.MODEL)
    with open(os.path.join(MODELS_DIR, 'build_report.json')) as fh:
        build_rep = {r['model']: r for r in json.load(fh)}
    res: dict = dict(cutoff_game_id=CUTOFF, n_boot=n_boot, boot_seed=seed, models={}, holdouts={})
    for nm in models:
        res['models'][nm] = dict(bytes=sizes[nm], **({k: build_rep[nm][k] for k in ('m', 'K', 'eval_kl_decoded_full')}
                                                     if nm in build_rep else {}))
    for hname in HOLDOUTS:
        d = np.load(os.path.join(CACHE, f'holdout_{hname}.npz'))
        hres: dict = dict(n_verified_rows=int(d['n_verified']), verify_max_abs_dlogit=float(d['max_err']))
        for view in ('symaug', 'orig'):
            t0 = time.time()
            sel = np.ones(len(d['y']), bool) if view == 'symaug' else ~d['aug']
            y = d['y'][sel].astype(np.float64)
            g = d['g'][sel]
            ug, gi = np.unique(g, return_inverse=True)
            G = len(ug)
            n_g = np.bincount(gi, minlength=G).astype(np.float64)
            zt = d['teacher'][sel]
            per = {}
            v = dict(n_games=int(G), n_states=int(len(y)), models={})
            for nm in models:
                z = d[nm][sel]
                m, ll, br = metrics(y, z, zt)
                v['models'][nm] = m
                per[nm] = (np.bincount(gi, weights=ll, minlength=G), np.bincount(gi, weights=br, minlength=G))
            # game-level paired bootstrap: game multiplicities c ~ Multinomial(G, 1/G)
            rng = np.random.default_rng(seed)
            C = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot)]).astype(np.float64)
            denom = C @ n_g
            # AUC bootstrap on a fixed state subsample (exact tie-aware weighted AUC)
            srng = np.random.default_rng(seed + 1)
            sub = (np.sort(srng.choice(len(y), auc_states, replace=False)) if len(y) > auc_states
                   else np.arange(len(y)))
            ys, gs = y[sub], gi[sub]
            rk = {nm: auc_ranks(d[nm][sel][sub]) for nm in models}
            boot_auc = {nm: np.empty(n_boot) for nm in models}
            for i in range(n_boot):
                w = C[i][gs]
                for nm in models:
                    boot_auc[nm][i] = weighted_auc(*rk[nm], ys, w)
            tl, tb = per['teacher']
            for nm in models[1:]:
                sl, sb = per[nm]
                dl = (C @ (sl - tl)) / denom
                db = (C @ (sb - tb)) / denom
                da = boot_auc[nm] - boot_auc['teacher']
                mm = v['models'][nm]
                for key, pt, bs in (('logloss', mm['logloss'] - v['models']['teacher']['logloss'], dl),
                                    ('brier', mm['brier'] - v['models']['teacher']['brier'], db),
                                    ('auc', mm['auc'] - v['models']['teacher']['auc'], da)):
                    lo, hi = np.quantile(bs, [0.025, 0.975])
                    mm[f'd_{key}'] = dict(point=float(pt), boot_mean=float(bs.mean()), boot_sd=float(bs.std()),
                                          ci95=[float(lo), float(hi)], ci_width=float(hi - lo),
                                          p_le_0=float((bs <= 0).mean()))
            # resolution of the holdout itself: CI width of the teacher's own log-loss
            tll = (C @ tl) / denom
            v['teacher_logloss_ci95'] = [float(x) for x in np.quantile(tll, [0.025, 0.975])]
            v['auc_bootstrap_states'] = int(len(sub))
            hres[view] = v
            print(f'{hname}/{view}: {G} games, {len(y):,} states ({time.time() - t0:.0f}s)')
            for nm in models:
                mm = v['models'][nm]
                extra = ''
                if nm != 'teacher':
                    extra = '  dLL {point:+.5f} [{ci95[0]:+.5f},{ci95[1]:+.5f}]'.format(**mm['d_logloss'])
                print(f'  {nm:<16} KL={mm["kl_teacher_student"]:.2e} LL={mm["logloss"]:.5f} '
                      f'AUC={mm["auc"]:.5f} ECE={mm["ece10"]:.4f}{extra}')
        res['holdouts'][hname] = hres
    with open(os.path.join(HERE, 'results_holdout_eval.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'holdout', 'analyze'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--auc-states', type=int, default=2_000_000)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.cmd == 'build':
        build(args.seed)
    elif args.cmd == 'holdout':
        holdout(args.seed)
    else:
        analyze(args.n_boot, args.seed, args.auc_states)


if __name__ == '__main__':
    main()
