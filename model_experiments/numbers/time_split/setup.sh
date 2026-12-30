#!/bin/bash
# Private copy of the win-probability GRU code (branch t3/gru-win-prob-log-loss + its uncommitted files) with a
# causal split. Large inputs are symlinked; everything written stays inside ~/KQuity-causal.
set -euo pipefail
S=~/.t3/worktrees/KQuity/t3-45da6126-b70cb86539babac4; D=~/KQuity-causal; Q=~/KQuity/state_seq/cache_scale
[ -e $D ] && { echo "$D exists"; exit 1; }
mkdir -p $D/state_seq/cache_scale/queens/all $D/state_seq/runs
cp $S/*.py $S/*.json $D/ 2>/dev/null || true; cp $S/state_seq/*.py $D/state_seq/; ln -s $S/models $D/models
cp $S/state_seq/*.json $D/state_seq/
(git -C $S rev-parse HEAD; git -C $S status --short; cd $S && sha256sum state_seq/*.py) > $D/SOURCE.txt
ln -s $Q/sessions $D/state_seq/cache_scale/sessions
for f in $Q/queens/*; do [ "$(basename $f)" = all ] || ln -s $f $D/state_seq/cache_scale/queens/; done
for f in $Q/queens/all/*; do case $(basename $f) in pregame_logits_*|player_rates.npz) ;; *) ln -s $f $D/state_seq/cache_scale/queens/all/;; esac; done
cd $D/state_seq; python3 - <<'P'
def sub(p, prs):
    s = open(p).read()
    for a, b in prs: assert s.count(a) == 1, (p, a, s.count(a)); s = s.replace(a, b)
    open(p, 'w').write(s)
sub('train_gru_fast.py', [
 ("    import session_memory as SM\n    s = SM.load_index(cache)['session']\n    h = np.random",
  "    import session_memory as SM\n    s = SM.load_index(cache)['session']\n    if by == 'time':        # fold 0 = games from the cutoff on; whole sessions for early stopping\n        import time_split as TS\n        return np.where(TS.start(data.gid) >= TS.CUT, 0, 1), np.random.default_rng(0).random(s.max() + 1)[s] < .1\n    h = np.random"),
 ("choices=['game', 'session']", "choices=['game', 'session', 'time']"),
 ("a.fold_by == 'game', '--pregame", "a.fold_by in ('game', 'time'), '--pregame"),
])
s = open('player_strength.py').read()   # population averages from pre-cutoff games only
a = "        mu = D.num[r].sum(0) / np.maximum(D.den[r].sum(0), 1e-9)\n        k0 = prior_games * np.nan_to_num(np.nanmedian(np.where(D.den[r] > 0, D.den[r], np.nan), 0), nan=1.0)"
assert s.count(a) == 1
s = s.replace(a, "        import time_split as TS\n        pop = np.repeat(TS.start(D.gid) < TS.CUT, ns)\n        mu = D.num[r][pop].sum(0) / np.maximum(D.den[r][pop].sum(0), 1e-9)\n        k0 = prior_games * np.nan_to_num(np.nanmedian(np.where(D.den[r][pop] > 0, D.den[r][pop], np.nan), 0), nan=1.0)")
open('player_strength.py', 'w').write(s)
sub('catboost_pregame.py', [
 ("        assert (gid[egi] % 5 == k).all()\n", ""), ("        test_g = gid % 5 == k\n", "        import time_split as TS;\n        test_g = TS.start(gid) >= TS.CUT; ses = np.load(os.path.join(d, 'session_index_k16.npz'))['session']\n"),
 ("        ref = np.load(os.path.join(a.ref_run, f'{a.ref_cfg}_f{k}.npz'))\n        er = ref['rows']; egi", "        _g = np.repeat(np.arange(G), np.diff(off)); import time_split as TS\n        er = np.flatnonzero(TS.start(gid)[_g] >= TS.CUT); egi"),
 ("        ids = np.unique(gid[tgi]); vg = ids[np.random.default_rng(42).random(len(ids)) < .1]\n        val = np.isin(gid[tgi], vg)\n", "        val = (np.random.default_rng(0).random(ses.max() + 1)[ses] < .1)[tgi]       # the GRU's early-stopping sessions\n"),
 ("        cbp = np.load(os.path.join(a.ref_run, f'catboost60_f{k}.npz'))\n        assert (cbp['rows'] == er).all()\n        preds['released catboost_nl90_cv'] = cbp['p'].astype(np.float64)\n        preds['GRU ' + a.ref_cfg] = 1 / (1 + np.exp(-ref['wp'].astype(np.float64)))\n", ""),
])
P
echo ok
sed -i "s/random_seed=0,/random_seed=int(os.environ.get('CB_SEED', 0)),/" $D/state_seq/catboost_pregame.py
sed -i 's/    ng = gi.max() + 1$/    ng = gi.max() + 1 if sel is None else len(sel)/' $D/state_seq/catboost_pregame.py
