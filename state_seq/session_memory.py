#!/usr/bin/env python3
"""Cross-game memory for the win-probability GRU: a slow state per cabinet, built from the games played just before.

People stay at the same seat from game to game. HiveMind logins say 98-99.8% of seats keep their player when the gap
between games is under a minute (74% of games), and tournament match ids say P(same match | gap) drops from .98 at 90 s
to .15 at 165 s (KEEP_GAP / KEEP_P). So the previous games on a cabinet say who is probably standing there, without logins.

The slow state is updated once per finished game, from fixed per-game summaries (build_session_stats.py), and the fast GRU
reads it in two ways: as its initial hidden state and as extra inputs at every step. The summaries do not depend on the
model, so training still draws games independently; each game brings its last K games with it.

  s <- keep(gap) * s                      before each game, the state decays with the time since the previous game ended
  s <- GRUCell(summary of that game, s)   and is then updated with what happened

keep is a sigmoid per state dimension, w_d * logit P(same match | gap) + c_d, starting at w = 1, c = 0: every dimension
starts out resetting at an inferred match change, and training can make some of them outlast it.

Kinds (train_gru_fast.py --memory):
  outcome      one state per game stream; summary = who won, how, how long, map. No per-seat information.
  seat         ten states, one per seat, with shared weights; summary = outcome (from the seat's side) + the seat's own
               counts. Read out as (queen, sum over workers) per team.
  seat-hard    seat, keep = 1 if gap < 120 s else 0, not learned: a hard reset at the inferred match change
  seat-never   seat, keep = 1: no reset at all (the session's games are still the only history)
  seat-shuf    seat, with the histories of random other games: a placebo that should gain nothing

Only games that ended before the current game started, on the same cabinet and in the same session (no gap over
SESSION_GAP), are used, and overlapping duplicate records are left out.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SESS = os.path.join(HERE, 'cache_scale', 'sessions')
K = 16
SESSION_GAP = 7200.0
KEEP_GAP = (0, 82, 97, 112, 135, 165, 210, 270, 450, 1200, 7200)  # seconds; tournament P(same match | gap), bin centres
KEEP_P = (.99, .976, .899, .714, .364, .145, .089, .062, .054, .02, .005)
HARD_GAP = 120.0


def build_index(gid, games, k=K):
    """For each pool game: hist (G, k) rows of its previous games, oldest first, -1 padded on the left; gap (G, k + 1)
    seconds before each of them and before the game itself; session id (G,)."""
    cab, start, end, chain = games['cabinet'], games['start'], games['end'], games['chain']
    ch = np.flatnonzero(chain)  # sorted by (cabinet, start), and by end within a cabinet
    order = np.argsort(games['game_id'])
    row = order[np.searchsorted(games['game_id'][order], gid)]
    assert (games['game_id'][row] == gid).all()
    g_in = np.r_[np.inf, start[ch[1:]] - end[ch[:-1]]]  # gap before chain game i
    g_in[np.r_[True, cab[ch[1:]] != cab[ch[:-1]]]] = np.inf
    sess_ch = np.cumsum(g_in > SESSION_GAP)
    # last chain game of the same cabinet that ended by this game's start
    base = 1e11
    pos = np.searchsorted(cab[ch] * base + end[ch], cab[row] * base + start[row], side='right') - 1
    ok = (pos >= 0) & (cab[ch[np.maximum(pos, 0)]] == cab[row])
    gap0 = np.where(ok, start[row] - end[ch[np.maximum(pos, 0)]], np.inf)
    ok &= gap0 <= SESSION_GAP
    hist = np.full((len(gid), k), -1, np.int64); gap = np.full((len(gid), k + 1), np.inf)
    gap[:, k] = np.where(ok, gap0, np.inf)
    cur, alive = pos.copy(), ok.copy()
    for j in range(k - 1, -1, -1):
        hist[alive, j] = ch[cur[alive]]
        gap[alive, j] = g_in[cur[alive]]
        alive &= gap[:, j] <= SESSION_GAP
        cur = cur - 1
    # session of a game: that of its previous chain game if there is one, else the session it starts
    own = np.searchsorted(ch, row, side='right') - 1  # chain position of the game (or of the record it duplicates)
    return dict(hist=hist, gap=gap.astype(np.float32), session=np.where(ok, sess_ch[np.maximum(pos, 0)], sess_ch[own]), row=row)


STRICT_FOLD = None  # the held-out fold k (train_gru_fast sets it): the model inputs' index never holds a fold-k game


def strict_games(games, cache_gid, k):
    """games.npz with the cache's fold-k games (game_id % 5 == k) taken out of the history chain: they never appear as
    an earlier game of anything (their results and stats stay hidden); their own row is still found by game_id."""
    g = dict(games)
    g['chain'] = g['chain'] & ~np.isin(g['game_id'], cache_gid[cache_gid % 5 == k])
    return g


def load_index(cache, hide_fold=None):
    """build_index of a pool cache, cached next to it. hide_fold=k: strict holdout (strict_games)."""
    f = os.path.join(cache, 'all', f'session_index_k{K}' + ('' if hide_fold is None else f'_strict_f{hide_fold}') + '.npz')
    src = os.path.join(SESS, 'games.npz')
    if not os.path.exists(f) or os.path.getmtime(f) < os.path.getmtime(src):
        off = np.load(os.path.join(cache, 'all', 'game_offsets.npy'))
        gid = np.asarray(np.load(os.path.join(cache, 'all', 'game_ids.npy'), mmap_mode='r')[off[:-1]])
        games = dict(np.load(src))
        if hide_fold is not None:
            games = strict_games(games, gid, hide_fold)
        np.savez(f, **build_index(gid, games))
    return dict(np.load(f))


def game_table():
    """games.npz of build_session_stats.py. Tables from before 2026-12-29 have stats.npy in another seat order."""
    g = dict(np.load(os.path.join(SESS, 'games.npz')))
    if 'gold_on_left' not in g:
        raise SystemExit(f'{SESS} is out of date: rerun state_seq/build_session_stats.py')
    return g


def gold_on_left(gids):
    """gold_on_left (bool) of these game ids."""
    g = game_table(); o = np.argsort(g['game_id'])
    r = o[np.minimum(np.searchsorted(g['game_id'], gids, sorter=o), len(o) - 1)]
    if not ((g['game_id'][r] == gids) & g['has_stats'][r]).all():
        raise ValueError('some games have no events in the session table')
    return g['gold_on_left'][r]


class SessionMemory(nn.Module):
    def __init__(self, kind, cache, data, hidden, layers, d=64, d_step=16):
        super().__init__()
        from build_session_stats import STATS
        self.kind, self.d, self.d_step, self.layers, self.hidden = kind, d, d_step, layers, hidden
        self.seat = kind.startswith('seat')
        assert STRICT_FOLD is not None, 'set session_memory.STRICT_FOLD to the held-out fold'
        ix, g = load_index(cache, STRICT_FOLD), game_table()
        dev = data.dev
        to = lambda a, t=None: torch.as_tensor(a, dtype=t).to(dev)  # noqa: E731
        hist, gap = ix['hist'], np.minimum(ix['gap'], 1e6)
        if kind.endswith('shuf'):
            p = np.random.default_rng(0).permutation(len(hist)); hist, gap = hist[p], gap[p]
        # plain attributes, not buffers: they are data, and must not end up in checkpoints
        self.hist, self.gap = to(hist), to(gap)
        self.keep_logit = to(np.interp(gap, KEEP_GAP, np.log(np.array(KEEP_P) / (1 - np.array(KEEP_P)))), torch.float32)
        dur = np.clip(g['end'] - g['start'], 1, 1200)
        eye = np.eye(8, dtype=np.float32)
        self.win = to(np.where(g['blue_win'], 1.0, -1.0), torch.float32)
        self.ctx = to(np.c_[eye[g['cond']][:, :3], eye[g['map']][:, :5], np.log(dur / 120), g['has_stats']], torch.float32)
        n_ctx = self.ctx.shape[1]
        if self.seat:
            self.stats = to(np.load(os.path.join(SESS, 'stats.npy')))
            used = np.unique(hist[hist >= 0])
            x = np.sqrt(np.load(os.path.join(SESS, 'stats.npy'), mmap_mode='r')[used[::7]].astype(np.float32))
            self.register_buffer('smu', torch.as_tensor(x.mean((0, 1)))); self.register_buffer('ssd', torch.as_tensor(x.std((0, 1)) + 1e-3))
            # seat role: queen / the four worker roles (build_session_stats.SEATS)
            self.role = torch.eye(5).repeat(2, 1).to(dev)
            d_in = 1 + 3 + n_ctx + len(STATS) + 5
            self.read = nn.Sequential(nn.Linear(4 * d, d), nn.SiLU())
        else:
            d_in = 1 + 3 + n_ctx
            self.read = nn.Sequential(nn.Linear(d, d), nn.SiLU())
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.SiLU())
        self.cell = nn.GRUCell(d, d)
        self.gate_w = nn.Parameter(torch.ones(d)); self.gate_c = nn.Parameter(torch.zeros(d))
        self.to_h0, self.to_step = nn.Linear(d, layers * hidden), nn.Linear(d, d_step)
        for m in (self.to_h0, self.to_step):  # starts as the memoryless model
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def keep(self, j, g):
        """(B, d) share of the state kept across the gap before history step j (K = before the current game)."""
        if self.kind == 'seat-hard':
            return (self.gap[g, j] < HARD_GAP).float()[:, None]
        if self.kind == 'seat-never':
            return torch.ones(len(g), 1, device=g.device)
        return torch.sigmoid(self.keep_logit[g, j][:, None] * self.gate_w + self.gate_c)

    def state(self, g, sw):
        """Slow state before games g (team-swapped where sw): (B, 10, d) for seat kinds, (B, 1, d) for outcome."""
        B, n = len(g), 10 if self.seat else 1
        s = torch.zeros(B, n, self.d, device=g.device)
        flip = torch.where(sw, -1.0, 1.0)
        for j in range(K):
            r = self.hist[g, j]
            has = r >= 0
            if not has.any():
                continue
            s = s * self.keep(j, g)[:, None]
            r = r.clamp_min(0)
            win, ctx = self.win[r] * flip, self.ctx[r]
            if self.seat:
                x = (self.stats[r].float().sqrt() - self.smu) / self.ssd * ctx[:, None, -1:]
                x = torch.where(sw[:, None, None], x.roll(5, 1), x)
                side = torch.ones(10, device=g.device); side[5:] = -1
                win = win[:, None] * side  # won or lost, from the seat's side
                z = torch.cat([win[..., None], win[..., None] * ctx[:, None, :3], ctx[:, None].expand(-1, 10, -1), x,
                               self.role.expand(B, -1, -1)], -1)
            else:
                z = torch.cat([win[:, None], win[:, None] * ctx[:, :3], ctx], -1)[:, None]
            new = self.cell(self.enc(z).flatten(0, 1), s.flatten(0, 1)).view(B, n, self.d).to(s.dtype)
            s = torch.where(has[:, None, None], new, s)
        return s * self.keep(K, g)[:, None]

    def forward(self, b):
        """(h0 (layers, B, hidden), per-step input (1, B, d_step))."""
        s = self.state(b['g'], b['sw'])
        if self.seat:
            s = torch.cat([s[:, 0], s[:, 1:5].sum(1) / 2, s[:, 5], s[:, 6:].sum(1) / 2], -1)
        else:
            s = s[:, 0]
        r = self.read(s)
        h0 = torch.tanh(self.to_h0(r)).view(len(r), self.layers, self.hidden).transpose(0, 1).contiguous()
        return h0, self.to_step(r)[None]


class HistoryAttention(nn.Module):
    """Pregame attention of each seat over its own earlier games in the session, keyed by map and match.

    Tokens: one per (earlier game j, seat), up to K games: that seat's counts (standardized sqrt, as SessionMemory),
    won or lost from the seat's side (and by win condition), the game's condition / map / length, the seat's role,
    plus three relevance features: same map as the current game, log-odds that game j is in the current match
    (sum over the gaps since j of logit-space keep, KEEP_GAP / KEEP_P), and age (games back / K).
    Query per seat: its role and the current game's map (known at the start). heads x (d / heads) attention over the
    seat's own K tokens (missing games masked), read-out d_out per seat, blue - gold sum. No team input, roles mirrored,
    win from the seat's side: swapping teams negates the output exactly (applied with sw)."""

    def __init__(self, cache, data, d=32, heads=4, d_out=8):
        super().__init__()
        from build_session_stats import STATS
        assert STRICT_FOLD is not None, 'set session_memory.STRICT_FOLD to the held-out fold'
        ix, g = load_index(cache, STRICT_FOLD), game_table()
        dev = data.dev
        to = lambda a, t=None: torch.as_tensor(a, dtype=t).to(dev)  # noqa: E731
        hist, gap = ix['hist'], np.minimum(ix['gap'], 1e6)
        self.hist = to(hist)
        kp = np.clip(np.interp(gap, KEEP_GAP, KEEP_P), 1e-4, 1 - 1e-4)
        lk = np.log(kp)                                          # log P(same match) across each gap
        # log P(game j still in the current match) = sum of log keep over the gaps after j (gap index j+1 .. K)
        cum = np.cumsum(lk[:, ::-1], 1)[:, ::-1]                 # cum[:, j] = sum_{i >= j} lk[:, i]
        self.same_match = to(np.clip(cum[:, 1:], -20, 0), torch.float32)   # (G, K)
        self.cur_map = to(g['map'][ix['row']])
        self.map = to(g['map'])
        dur = np.clip(g['end'] - g['start'], 1, 1200)
        eye = np.eye(8, dtype=np.float32)
        self.win = to(np.where(g['blue_win'], 1.0, -1.0), torch.float32)
        self.ctx = to(np.c_[eye[g['cond']][:, :3], eye[g['map']][:, :5], np.log(dur / 120), g['has_stats']], torch.float32)
        self.stats = to(np.load(os.path.join(SESS, 'stats.npy')))
        used = np.unique(hist[hist >= 0])
        x = np.sqrt(np.load(os.path.join(SESS, 'stats.npy'), mmap_mode='r')[used[::7]].astype(np.float32))
        self.register_buffer('smu', torch.as_tensor(x.mean((0, 1)))); self.register_buffer('ssd', torch.as_tensor(x.std((0, 1)) + 1e-3))
        self.register_buffer('role', torch.eye(5).repeat(2, 1))
        self.register_buffer('side', torch.tensor([1.0] * 5 + [-1.0] * 5))
        d_tok = 1 + 3 + self.ctx.shape[1] + len(STATS) + 5 + 3
        self.h, self.K = heads, hist.shape[1]
        self.tok = nn.Sequential(nn.Linear(d_tok, d), nn.SiLU(), nn.Linear(d, 2 * d))   # keys and values
        self.qry = nn.Linear(5 + 5, d)                                                   # role, current map
        self.out = nn.Linear(d, d_out)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)                  # starts as no attention

    def forward(self, g, sw):
        B, K = len(g), self.K
        r = self.hist[g]                                   # (B, K)
        has = r >= 0
        r = r.clamp_min(0)
        ctx = self.ctx[r]                                  # (B, K, c)
        x = (self.stats[r].float().sqrt() - self.smu) / self.ssd * ctx[..., None, -1:]   # (B, K, 10, S)
        win = (self.win[r][..., None] * self.side)[..., None]                            # (B, K, 10, 1)
        rel = torch.stack([(self.map[r] == self.cur_map[g][:, None]).float(), self.same_match[g] / 5,
                           (K - torch.arange(K, device=g.device)).float().expand(B, K) / K], -1)   # (B, K, 3)
        z = torch.cat([win, win * ctx[..., None, :3], ctx[:, :, None].expand(-1, -1, 10, -1), x,
                       self.role.expand(B, K, -1, -1), rel[:, :, None].expand(-1, -1, 10, -1)], -1)
        kv = self.tok(z).permute(0, 2, 1, 3)               # (B, 10, K, 2d)
        k, v = kv.chunk(2, -1)
        d = k.shape[-1]; hd = d // self.h
        cm = torch.nn.functional.one_hot(self.cur_map[g].long().clamp(0, 4), 5).float()
        q = self.qry(torch.cat([self.role.expand(B, -1, -1), cm[:, None].expand(-1, 10, -1)], -1))   # (B, 10, d)
        q, k, v = (t.reshape(*t.shape[:-1], self.h, hd) for t in (q, k, v))
        a = torch.einsum('bshd,bskhd->bshk', q, k) / hd ** 0.5
        a = a.masked_fill(~has[:, None, None, :], float('-inf'))
        w = torch.nan_to_num(a.softmax(-1))                 # seats with no history read nothing
        o = torch.einsum('bshk,bskhd->bshd', w, v).reshape(B, 10, d)
        o = self.out(o) * has.any(1).float()[:, None, None]
        t = (o * self.side[None, :, None]).sum(1)          # blue - gold, (B, d_out)
        return torch.where(sw[:, None], -t, t)


KINDS = ('outcome', 'seat', 'seat-hard', 'seat-never', 'seat-shuf')


def make(kind, cache, data, hidden, layers):
    if kind not in KINDS:
        raise ValueError(f'{kind}: not one of {KINDS}')
    return SessionMemory(kind, cache, data, hidden, layers)


def report(tag, cache, arms, base, boot=2000):
    """Paired comparison of runs/<tag> arms on their common held-out games, bootstrapped over sessions."""
    import glob
    from train_mlp import RUNS
    d = os.path.join(RUNS, tag)
    off = np.load(os.path.join(cache, 'all', 'game_offsets.npy')); n = np.diff(off)
    y = np.load(os.path.join(cache, 'all', 'labels.npy')).astype(np.float64)
    ts = np.load(os.path.join(cache, 'all', 'timestamps.npy')); src = np.load(os.path.join(cache, 'all', 'source.npy'))
    ix = load_index(cache); gof = np.repeat(np.arange(len(n)), n); early = ts < 30
    loss, seeds = {}, {}
    ref = np.load(os.path.join(cache, 'all', 'nl90_logit_oof.npy')).astype(np.float64)
    for a in arms:
        z, c = np.zeros(len(y)), np.zeros(len(y))
        for f in sorted(glob.glob(os.path.join(d, f'{a}_f*_s*.npz'))):
            q = np.load(f); z[q['rows']] += q['logit']; c[q['rows']] += 1
            m = q['rows']; seeds.setdefault(a, []).append(1000 * float(np.mean(np.logaddexp(0, q['logit'].astype(np.float64)) - y[m] * q['logit'])))
        with np.errstate(invalid='ignore'):
            loss[a] = z / c  # mean logit over seeds
    ok = np.all([np.isfinite(v) for v in loss.values()], 0)
    loss['catboost60'] = ref
    L = {a: np.where(ok, np.logaddexp(0, z) - y * z, 0) for a, z in loss.items()}
    n_prev = (ix['hist'] >= 0).sum(1)
    test = np.bincount(gof, ok) > 0
    groups = {'all': test, 'no previous game': test & (n_prev == 0), 'has previous game': test & (n_prev > 0),
              'gap < 90 s': test & (ix['gap'][:, K] < 90), 'gap 90 s - 2 h': test & (ix['gap'][:, K] >= 90) & (n_prev > 0),
              '16 previous games': test & (n_prev == K), 'val': test & (src == 1), 'tourn_old': test & (src == 2), 'tourn2026': test & (src == 3)}
    rng = np.random.default_rng(0)
    out, lines = {}, [f'{tag}: held-out WP log loss (mn per state), delta vs {base}, 95% CI from a session bootstrap; '
                      'arms are the mean logit of their seeds']
    for w, sel in (('all states', np.ones(len(y), bool)), ('first 30 s', early)):
        for gname, m in groups.items():
            if w == 'first 30 s' and gname != 'all':
                continue
            cnt = np.bincount(gof, ok & sel, minlength=len(n))[m]
            u, inv = np.unique(ix['session'][m], return_inverse=True)
            wts = [rng.multinomial(len(u), np.full(len(u), 1 / len(u))) for _ in range(boot if len(u) < 5000 else 400)]
            C = np.bincount(inv, cnt)
            lines.append(f'\n== {gname}, {w}: {int(m.sum())} games, {len(u)} sessions')
            per = {a: np.bincount(gof, L[a] * sel, minlength=len(n))[m] for a in L}
            for a in L:
                v = 1000 * per[a].sum() / cnt.sum(); r = dict(mn=v)
                s = f'{a:26s} {v:8.2f}'
                if a != base:
                    D = np.bincount(inv, per[a] - per[base]); bs = [1000 * (k @ D) / (k @ C) for k in wts]
                    r.update(delta=1000 * D.sum() / C.sum(), ci=list(map(float, np.percentile(bs, [2.5, 97.5]))))
                    s += f'  {r["delta"]:+7.2f} [{r["ci"][0]:+.2f}, {r["ci"][1]:+.2f}]'
                if gname == 'all' and w == 'all states' and a in seeds:
                    r['runs'] = seeds[a]; s += '   single runs ' + ' '.join(f'{x:.2f}' for x in seeds[a])
                out.setdefault(f'{gname} | {w}', {})[a] = r; lines.append(s)
    txt = '\n'.join(lines); print(txt)
    open(os.path.join(HERE, f'results_{tag}.txt'), 'w').write(txt + '\n')
    json.dump(out, open(os.path.join(HERE, f'results_{tag}.json'), 'w'), indent=1)


if __name__ == '__main__':  # python state_seq/session_memory.py <tag> <cache> <arm,arm,...> (first arm = baseline)
    arms_ = sys.argv[3].split(',')
    report(sys.argv[1], sys.argv[2], arms_, arms_[0])
