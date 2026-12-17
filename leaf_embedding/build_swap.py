"""Time-weighted leaf occupancy of the team-swapped games (blue<->gold), for side-invariant similarity.

Reads WORK/meta.parquet from build.py and writes WORK/leaf_time_swap.npz, rows aligned to meta.
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from event_codec import materialize_entries  # noqa: E402
from packed_games import read_packed_games  # noqa: E402
from symmetry import swap_teams  # noqa: E402

work = os.path.join(REPO, 'leaf_embedding', 'work')
data = os.path.join(os.path.dirname(REPO), 'KQ_hivemind_data')
meta = pd.read_parquet(os.path.join(work, 'meta.parquet'))
want = set(meta.game_id.tolist())
entries = [(g, b) for g, b in read_packed_games(os.path.join(data, 'quality_filtered/encoded/all_games.kqg')) if g in want]
states, labels, gids, ts = materialize_entries(entries)
ugid, gidx = np.unique(gids, return_inverse=True)
assert (ugid == meta.game_id.values).all()
n = len(ugid)
dt = np.zeros(len(ts))
same = gidx[1:] == gidx[:-1]
dt[:-1][same] = np.maximum(ts[1:] - ts[:-1], 0)[same]
w = dt / np.maximum(np.bincount(gidx, dt, n)[gidx], 1e-9)
b = lgb.Booster(model_file=os.path.join(REPO, 'current_preferred_model.mdl'))
offs = np.arange(100, dtype=np.int32) * 100
m = sp.csr_matrix((n, 10000))
for i in range(0, len(states), 200_000):
    X, _ = swap_teams(states[i:i + 200_000], labels[i:i + 200_000])
    lv = b.predict(X, pred_leaf=True).astype(np.int32)
    m = m + sp.csr_matrix((np.repeat(w[i:i + 200_000], 100),
                           (np.repeat(gidx[i:i + 200_000], 100), (lv + offs).ravel())), shape=(n, 10000))
sp.save_npz(os.path.join(work, 'leaf_time_swap.npz'), m)
print('swap done', m.shape)
