#!/usr/bin/env python3
"""Per-queen style: fine-tune the CV win-probability GRU with a learned embedding per queen, so that the
embeddings capture how each queen decides, and can be clustered.

Data: build_queen_cache.py (games with a known queen, cache_scale/queens/all). Fold k holds out
game_id % 5 == k and starts from runs/<--init-tag>/ne+in+end_f<k>.pt, the cv_wp.py GRU that never saw fold k
(GRU + WP head + next-event, per-player next-action and game-end heads). As in cv_wp.py, 10% of the training
games ((game_id // 5) % 10 == 0) are the early-stopping set.

Queen identity enters twice, both zero-initialised so fine-tuning starts exactly at the pretrained GRU:
  input   each step's GRU input gets + P [e_blue, e_gold] (P: 2d -> GRU input width)
  head    each queen's next-action logits get + B e_queen (B: d -> actions): a per-queen action prior
Embedding 0 is "unknown": queens with under --min-games side-games in the fold's training games, and, during
training, any queen with probability --emb-dropout (so "unknown" stays the average queen). Under the team swap
the two queens swap.

Config suffixes: '+ctx' adds per-game skill and scene inputs (build_queen_context.py), zero-initialised the same
way; '+id' adds queen inference: from the GRU state at the end of a game in which a queen is hidden (at least
--id-dropout of training games), score every embedded queen against the embedding table (loss weight --w-id).
A hidden queen's own skill inputs are mean-ablated in '+id' models, so she must be recognised by her play, not
her rating. '+noscene' also sets the scene of those games to the shared 'other scenes' index, so she cannot
be narrowed down by where she plays either.

Objective (next action and next event, not win probability): --w-queen * CE(each queen's next action)
+ --w-players * CE(all 10 players' next actions) + --w-ne * (CE(event) + CE(dt bucket)) + --w-end * CE(game end)
+ --w-wp * BCE(win). Early stopping on the queen next-action loss of known queens.

Configs: 'ids' (embeddings on) and 'anon' (every queen unknown: the same fine-tuning without identity).
Report: held-out queen next-action normalized CE (CE / entropy of the base-rate action mix; per queen-state,
sides whose queen has an embedding) for
anon, ids, and ids with the queens hidden; per action; per queen game-count band. Embeddings go to
runs/<tag>/emb_f<k>.npz with the queen ids and game counts, for clustering.

usage: python state_seq/queen_style.py --tag queens_v1 --folds 0 [--configs ids,anon]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import train_mlp as M  # noqa: E402
import train_rnn as RN  # noqa: E402
from build_data import load_split  # noqa: E402
import build_intents as BI  # noqa: E402
from build_intents import ACTIONS, K as N_ACT, N_END, N_PLAYERS  # noqa: E402
from train_mlp import RUNS, run_dir, device, epoch_order  # noqa: E402

SPLIT = 'all'
FOLDS = 5
QSLOT = (0, 5)  # blue queen, gold queen
N_CTX = 8       # build_queen_context.py: [bq_mu, bq_known, bd_mu, bd_share, gq_mu, gq_known, gd_mu, gd_share]
CTX_SWAP = [4, 5, 6, 7, 0, 1, 2, 3]
ERA_MID, ERA_SCALE = 2.0, 1.25  # era (years since 2022-09-01, 0..4.3) -> about -1.6..1.8


def set_actions(intents):
    """Choose the per-player action set (build_intents.ACTION_SETS): 'intents' (21 actions), 'intents_sk' (23: kills
    of speed warriors and speed workers split out), 'intents_skd' (26: also deaths by killer; build_speed_kills.py)
    or 'intents_skdb' (27: also bump assists).
    Sets the module's ACTIONS, N_ACT and PARENTS (new class -> the 21-action class it splits)."""
    global ACTIONS, N_ACT, PARENTS
    ACTIONS, PARENTS = BI.ACTION_SETS[intents]
    N_ACT = len(ACTIONS)


PARENTS = {}
NEW_ACTION_P = 0.01   # starting probability of an action with no parent (intents_skdb's bump_assist)


class QueenGRU(nn.Module):
    """A pretrained SeqModel (with ne, intent and end heads) plus queen embeddings; optionally the per-game skill
    and scene context (n_scene > 0) and a queen-inference head (id_head)."""

    def __init__(self, base, n_emb, d, n_scene=0, scene_dim=8, id_head=False, n_vg=0, vg_dim=4):
        super().__init__()
        self.base = base
        self.emb = nn.Embedding(n_emb, d)
        nn.init.normal_(self.emb.weight, std=0.1)
        d_in = base.encoder.out_dim + RN.N_STEP_EXTRA
        self.proj = nn.Linear(2 * d, d_in, bias=False)
        self.prior = nn.Linear(d, N_ACT, bias=False)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.prior.weight)
        self.use_ctx = n_scene > 0
        self.use_time = self.use_ctx and n_vg > 0
        if self.use_ctx:  # context enters like identity: GRU input and each queen's action prior, zero-initialised
            self.scene = nn.Embedding(n_scene, scene_dim)
            nn.init.normal_(self.scene.weight, std=0.1)
            w = N_CTX + scene_dim
            if self.use_time:  # '+time': the era trend (1 number) and a game-version-group vector
                self.vg = nn.Embedding(n_vg, vg_dim)
                nn.init.normal_(self.vg.weight, std=0.1)
                w += 1 + vg_dim
            self.ctx_proj = nn.Linear(w, d_in, bias=False)
            self.ctx_prior = nn.Linear(w, N_ACT, bias=False)
            nn.init.zeros_(self.ctx_proj.weight); nn.init.zeros_(self.ctx_prior.weight)
        self.id_head = nn.Linear(base.head.in_features, 2 * d) if id_head else None

    def new_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith('base.')]

    def forward(self, x, extra, lens, qb, qg, ctx=None, scene=None, era=None, vg=None):
        m = self.base
        eb, eg = self.emb(qb), self.emb(qg)
        z = torch.cat([m.encoder(x), extra], 1) + self.proj(torch.cat([eb, eg], 1))
        if self.use_ctx:
            s = self.scene(scene)
            if self.use_time:  # shared by both teams, like the scene
                s = torch.cat([s, ((era - ERA_MID) / ERA_SCALE)[:, None], self.vg(vg)], 1)
            cb = torch.cat([ctx, s], 1)                                   # blue's view: blue team first
            cg = torch.cat([ctx[:, CTX_SWAP], s], 1)                      # gold's view
            z = z + self.ctx_proj(cb)
        packed = pack_padded_sequence(RN.to_padded(z, lens), torch.as_tensor(lens), batch_first=True,
                                      enforce_sorted=False)
        for i, g in enumerate(m.gru):
            if i:
                packed = PackedSequence(m.drop(packed.data), packed.batch_sizes, packed.sorted_indices,
                                        packed.unsorted_indices)
            packed, _ = g(packed)
        out, _ = pad_packed_sequence(packed, batch_first=True)
        h = RN.from_padded(out, lens)
        hd = m.drop(h)
        intent = m.intent(hd).view(-1, N_PLAYERS, N_ACT)
        pb, pg = self.prior(eb), self.prior(eg)
        if self.use_ctx:
            pb, pg = pb + self.ctx_prior(cb), pg + self.ctx_prior(cg)
        intent = intent + torch.zeros_like(intent).index_add_(
            1, torch.tensor(QSLOT, device=h.device), torch.stack([pb, pg], 1))
        out = dict(wp=m.head(hd).squeeze(-1), intent=intent, ev=m.ne[0](hd), dtb=m.ne[1](hd), end=m.end(hd))
        if self.id_head is not None:  # who is each queen, from the game so far: scores against the embedding table
            last = torch.as_tensor(np.cumsum(lens) - 1, device=h.device)
            u = self.id_head(h[last]).view(-1, 2, self.emb.embedding_dim)
            out['id'] = u @ self.emb.weight[1:].T                         # (games, 2, n_queens)
        return out


def load_base(path, a, states=None):
    """The pretrained GRU. With wider inputs (--features features60_lag: 52 + 8 new columns), the encoder keeps
    the pretrained standardisation of the first 52 columns (new columns: fit on `states`), and the first GRU
    layer's input weights for the new columns start at zero, so the model starts as the pretrained one."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    info, sd = ck['info'], dict(ck['state_dict'])
    n_old = sd['encoder.mu'].shape[0]
    n_new = states.d[states.fkey].shape[1] if states is not None else n_old
    if n_new != n_old:
        Xs = states.sample_features(1_000_000)
        mu, s = Xs.mean(0), Xs.std(0); s[s < 1e-6] = 1.0
        mu[:n_old], s[:n_old] = sd['encoder.mu'].numpy(), sd['encoder.sd'].numpy()
        sd['encoder.mu'], sd['encoder.sd'] = torch.as_tensor(mu, dtype=torch.float32), torch.as_tensor(s, dtype=torch.float32)
        w = sd['gru.0.weight_ih_l0']  # (3H, n_old + extras): features, then the clock extras
        nw = torch.zeros(w.shape[0], n_new + RN.N_STEP_EXTRA)
        nw[:, :n_old] = w[:, :n_old]; nw[:, n_new:] = w[:, n_old:]
        sd['gru.0.weight_ih_l0'] = nw
    enc = M.Standardize(np.zeros(n_new), np.ones(n_new))
    m = RN.SeqModel('2a', enc, info['hidden'], info['layers'], 0, None, info.get('dropout', 0.0))
    from build_events import N_DT
    m.ne = nn.ModuleList([nn.Linear(info['hidden'], sd['ne.0.weight'].shape[0]), nn.Linear(info['hidden'], N_DT)])
    m.intent = nn.Linear(info['hidden'], N_PLAYERS * N_ACT)
    m.end = nn.Linear(info['hidden'], N_END)
    k_old = sd['intent.weight'].shape[0] // N_PLAYERS
    if k_old != N_ACT:  # finer classes: each starts as a copy of its parent, the parent's mass split evenly among them
        H = sd['intent.weight'].shape[1]
        w, b = sd['intent.weight'].view(N_PLAYERS, k_old, H), sd['intent.bias'].view(N_PLAYERS, k_old)
        nw, nb = torch.zeros(N_PLAYERS, N_ACT, H), torch.zeros(N_PLAYERS, N_ACT)
        nw[:, :k_old], nb[:, :k_old] = w, b
        for k in [k for k, p in PARENTS.items() if p is None]:   # a new action: zero weights, prior NEW_ACTION_P
            nb[:, k] = torch.logsumexp(b, 1) + math.log(NEW_ACTION_P)
        for parent in set(PARENTS.values()) - {None}:
            kids = [parent] + [k for k, p in PARENTS.items() if p == parent]
            for k in kids:
                nw[:, k] = w[:, parent]; nb[:, k] = b[:, parent] - math.log(len(kids))
        sd['intent.weight'], sd['intent.bias'] = nw.reshape(-1, H), nb.reshape(-1)
    m.load_state_dict(sd)
    return m, info


class Pool:
    def __init__(self, cache, ctx_name='context'):
        d = load_split(SPLIT, ['game_offsets', 'game_ids', 'queen_blue', 'queen_gold'], out=cache)
        self.off = np.asarray(d['game_offsets'])
        self.gid = np.asarray(d['game_ids'])[self.off[:-1]]
        self.qb, self.qg = np.asarray(d['queen_blue']), np.asarray(d['queen_gold'])
        self.L = np.diff(self.off)
        p = os.path.join(cache, SPLIT, f'{ctx_name}.npy')
        self.ctx = np.load(p) if os.path.exists(p) else None                  # build_queen_context.py
        self.scene = np.load(os.path.join(cache, SPLIT, 'scene.npy')) if self.ctx is not None else None
        self.n_scene = int(self.scene.max()) + 1 if self.scene is not None else 0
        p = os.path.join(cache, SPLIT, 'era.npy')
        self.era = np.load(p) if os.path.exists(p) else None              # build_queen_context.py
        self.vgroup = np.load(os.path.join(cache, SPLIT, 'version_group.npy')) if self.era is not None else None
        self.n_vg = int(self.vgroup.max()) + 1 if self.vgroup is not None else 0
        if self.ctx is not None:  # mean of each queen-skill column (mu, known) over all queen sides
            self.q_mean = np.r_[self.ctx[:, [0, 4]].mean(), self.ctx[:, [1, 5]].mean()].astype(np.float32)

    def batch_ctx(self, idx, n, ablate=None):
        """Per state of a batch (row indices; >= n: the team-swapped copy): blue-view context and scene index.
        ablate = (blue, gold) per-state masks: those queens' skill columns are set to their means (mean ablation)."""
        base = idx % n
        g = np.searchsorted(self.off, base, side='right') - 1
        c = self.ctx[g].copy(); sw = idx >= n
        c[sw] = c[sw][:, CTX_SWAP]
        if ablate is not None:
            c[ablate[0], 0:2] = self.q_mean; c[ablate[1], 4:6] = self.q_mean
        return torch.as_tensor(c), torch.as_tensor(self.scene[g])

    def batch_time(self, idx, n):
        """Per state: the era (years since build_queen_context.ERA0) and the game version group (the same under swap)."""
        g = np.searchsorted(self.off, idx % n, side='right') - 1
        return torch.as_tensor(self.era[g]), torch.as_tensor(self.vgroup[g])

    def fold(self, k):
        """(train, early-stopping, test) games; k = -1: every game trains (no test), for the final embedding map."""
        gid = self.gid.astype(np.int64)
        test = gid % FOLDS == k if k >= 0 else np.zeros(len(gid), bool)
        es = ~test & ((gid // FOLDS) % 10 == 0)
        return np.flatnonzero(~test & ~es), np.flatnonzero(es), np.flatnonzero(test)

    def vocab(self, games, min_games):
        """user id -> embedding index (1..), for queens with >= min_games side-games among `games`."""
        u, c = np.unique(np.r_[self.qb[games], self.qg[games]], return_counts=True)
        keep = (u >= 0) & (c >= min_games)
        return {int(x): i + 1 for i, x in enumerate(u[keep])}, dict(zip(u[keep].tolist(), c[keep].tolist()))


def state_queens(pool, vocab, n):
    """Per-state embedding index of the blue and gold queen (0 = unknown)."""
    vb = np.array([vocab.get(int(u), 0) for u in pool.qb], np.int64)
    vg = np.array([vocab.get(int(u), 0) for u in pool.qg], np.int64)
    return np.repeat(vb, pool.L), np.repeat(vg, pool.L)


def batch_queens(sq, idx, n, use_ids, emb_dropout=0.0, rng=None, lens=None, with_true=False):
    """Embedding indices of the blue and gold queen per state. Dropout hides a queen for a whole game (needs
    lens); with_true also returns the unhidden indices."""
    base, sw = idx % n, idx >= n
    qb, qg = sq[0][base].copy(), sq[1][base].copy()
    qb[sw], qg[sw] = sq[1][base[sw]], sq[0][base[sw]]
    tb, tg = qb.copy(), qg.copy()
    if not use_ids:
        qb[:] = 0; qg[:] = 0
    elif emb_dropout:
        B = len(lens)
        qb[np.repeat(rng.random(B) < emb_dropout, lens)] = 0
        qg[np.repeat(rng.random(B) < emb_dropout, lens)] = 0
    r = (torch.as_tensor(qb), torch.as_tensor(qg))
    return r + (torch.as_tensor(tb), torch.as_tensor(tg)) if with_true else r


def model_inputs(model, pool, b, n, qb, qg, dev, tb=None, tg=None):
    """Model arguments for a batch. In queen-inference models (id head), a queen hidden from the model (true
    embedding index tb/tg > 0, given 0) also has her skill inputs mean-ablated, so the inference head cannot
    identify her from her rating: it must use how she plays."""
    args = [b['x'].to(dev), b['extra'].to(dev), b['lens'], qb.to(dev), qg.to(dev)]
    if model.use_ctx:
        abl = None
        if model.id_head is not None and tb is not None:
            abl = ((qb == 0) & (tb > 0)).numpy(), ((qg == 0) & (tg > 0)).numpy()
        c, s = pool.batch_ctx(b['idx'], n, abl)
        if abl is not None and getattr(model, 'hide_scene', False):
            s[torch.as_tensor(abl[0] | abl[1])] = 0  # scene index 0: the shared 'other scenes' bucket
        args += [c.to(dev), s.to(dev)]
        if model.use_time:
            e, v = pool.batch_time(b['idx'], n)
            args += [e.to(dev), v.to(dev)]
    return args


def id_targets(lens, qb, qg, tb, tg):
    """Queen-inference targets per game and side: the true queen's class (embedding index - 1) where that queen
    was hidden from the model and has an embedding; -100 (ignored) otherwise."""
    last = np.cumsum(np.asarray(lens)) - 1
    t = torch.stack([tb[last], tg[last]], 1) - 1
    hid = torch.stack([qb[last] == 0, qg[last] == 0], 1)
    return torch.where(hid & (t >= 0), t, torch.full_like(t, -100))


def losses(out, b, dev, a, idt=None):
    nxt = b['int_next'].to(dev)
    ce_all = F.cross_entropy(out['intent'].reshape(-1, N_ACT), nxt.reshape(-1), reduction='none').view(-1, N_PLAYERS)
    q = ce_all[:, list(QSLOT)]
    terms = dict(queen=q.mean(), players=ce_all.mean(),
                 ne=F.cross_entropy(out['ev'], b['ev'].to(dev)) + F.cross_entropy(out['dtb'], b['dtb'].to(dev)),
                 end=F.cross_entropy(out['end'], b['int_end'].to(dev)),
                 wp=F.binary_cross_entropy_with_logits(out['wp'], b['y'].to(dev)))
    total = (a.w_queen * terms['queen'] + a.w_players * terms['players'] + a.w_ne * terms['ne'] +
             a.w_end * terms['end'] + a.w_wp * terms['wp'])
    if idt is not None and 'id' in out and (idt >= 0).any():
        terms['id'] = F.cross_entropy(out['id'].reshape(-1, out['id'].shape[-1]), idt.to(dev).reshape(-1),
                                      ignore_index=-100)
        total = total + a.w_id * terms['id']
    return total, terms


@torch.no_grad()
def predict(model, games, sq, use_ids, pool=None, batch_games=128):
    """Per state of the view (games.rows order): queen next-action CE (n, 2), the true action (n, 2), and
    next-event CE (n,). With a queen-inference head and use_ids False, also per game of the view (games.sel
    order) and side: the true queen's rank among all embedded queens (0 = top; -1 = no embedding) and CE."""
    model.eval()
    dev = next(model.parameters()).device
    n = games.n
    ce = np.full((n, 2), np.nan, np.float32); act = np.zeros((n, 2), np.int8); ne = np.full(n, np.nan, np.float32)
    want_id = model.id_head is not None and not use_ids
    id_rank = np.full((games.G, 2), -1, np.int32); id_ce = np.full((games.G, 2), np.nan, np.float32)
    order = np.argsort(games.lengths)
    for s in range(0, len(order), batch_games):
        gi = order[s:s + batch_games]
        b = games.batch(gi)
        qb, qg, tb, tg = batch_queens(sq, b['idx'], n, use_ids, with_true=True)
        out = model(*model_inputs(model, pool, b, n, qb, qg, dev, tb, tg))
        nxt = b['int_next'].to(dev)[:, list(QSLOT)]
        c = F.cross_entropy(out['intent'][:, list(QSLOT)].reshape(-1, N_ACT), nxt.reshape(-1), reduction='none')
        ce[b['idx']] = c.view(-1, 2).cpu().numpy(); act[b['idx']] = nxt.cpu().numpy()
        ne[b['idx']] = (F.cross_entropy(out['ev'], b['ev'].to(dev), reduction='none') +
                        F.cross_entropy(out['dtb'], b['dtb'].to(dev), reduction='none')).cpu().numpy()
        if want_id:
            t = id_targets(b['lens'], qb, qg, tb, tg).to(dev)
            lg = out['id']
            ok = t >= 0
            tt = t.clamp(min=0)
            true = lg.gather(2, tt[..., None])[..., 0]
            rk = (lg > true[..., None]).sum(-1)
            cc = torch.logsumexp(lg, -1) - true
            gsel = np.asarray(gi)
            id_rank[gsel] = torch.where(ok, rk, torch.full_like(rk, -1)).cpu().numpy()
            id_ce[gsel] = torch.where(ok, cc, torch.full_like(cc, float('nan'))).cpu().numpy()
    r = games.rows
    if want_id:
        return ce[r], act[r], ne[r], id_rank, id_ce
    return ce[r], act[r], ne[r]


def known_mean(ce, sq_rows):
    m = sq_rows > 0
    return float(1000 * ce[m].mean())


def parse_cfg(cfg):
    """'ids' / 'anon', optionally with '+ctx' (skill and scene inputs), '+time' (with '+ctx': the era trend and the
    game version group), '+id' (queen-inference loss) and '+noscene' (with '+id': games with a hidden queen also
    lose their scene)."""
    parts = cfg.split('+')
    assert parts[0] in ('ids', 'anon') and set(parts[1:]) <= {'ctx', 'time', 'id', 'noscene'}, cfg
    assert 'noscene' not in parts or 'id' in parts, cfg
    assert 'time' not in parts or 'ctx' in parts, cfg
    return parts[0] == 'ids', 'ctx' in parts, 'id' in parts


def train(cfg, k, a, pool, vocab, sq, tr, es):
    seed = k if k >= 0 else FOLDS  # the all-games fit gets its own seed
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = device()
    base, info = load_base(os.path.join(RUNS, a.init_tag, f'ne+in+end_f{max(k, 0)}.pt'), a, tr.states)  # all-games fit: fold 0's GRU
    use_ids, use_ctx, use_id = parse_cfg(cfg)
    if use_ctx and pool.ctx is None:
        raise SystemExit(f'no {a.context_file}.npy in the cache: run build_queen_context.py')
    use_time = 'time' in cfg.split('+')
    if use_time and pool.era is None:
        raise SystemExit('no era.npy in the cache: run build_queen_context.py')
    model = QueenGRU(base, len(vocab) + 1, a.emb_dim, pool.n_scene if use_ctx else 0, a.scene_dim, use_id,
                     pool.n_vg if use_time else 0).to(dev)
    model.hide_scene = 'noscene' in cfg.split('+')
    drop = max(a.emb_dropout, a.id_dropout) if use_id else a.emb_dropout
    params = [{'params': model.base.parameters(), 'lr': a.lr},
              {'params': model.new_params(), 'lr': a.lr_emb, 'weight_decay': 0.0}]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(tr.size / a.batch_games)
    total = int(steps_per_epoch * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    eval_steps = max(5, math.ceil(steps_per_epoch / a.evals_per_epoch))
    es_known = np.stack([t.numpy() for t in batch_queens(sq, es.rows, es.n, True)], 1)  # rows < n: no swap
    best, best_state, bad, step, t0, hist = float('inf'), None, 0, 0, time.time(), []

    def score():
        ce = predict(model, es, sq, use_ids, pool)[0]
        return known_mean(ce, es_known)

    best = score(); best_state = {kk: t.detach().clone() for kk, t in model.state_dict().items()}
    hist.append((0, best))
    print(f'  {cfg} f{k} step 0 es queen CE {best:.2f}', flush=True)
    for ep in range(math.ceil(a.epochs)):
        order = epoch_order(tr.size, seed, ep)
        for s in range(0, tr.size, a.batch_games):
            if step >= total:
                break
            b = tr.batch(order[s:s + a.batch_games])
            qb, qg, tb, tg = batch_queens(sq, b['idx'], tr.n, use_ids, drop, rng, b['lens'], with_true=True)
            model.train()
            out = model(*model_inputs(model, pool, b, tr.n, qb, qg, dev, tb, tg))
            loss, terms = losses(out, b, dev, a, id_targets(b['lens'], qb, qg, tb, tg) if use_id else None)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % eval_steps == 0 or step == total:
                v = score(); hist.append((step, v))
                if v < best - 1e-3:
                    best, bad = v, 0
                    best_state = {kk: t.detach().clone() for kk, t in model.state_dict().items()}
                else:
                    bad += 1
                print(f'  {cfg} f{k} step {step}/{total} es queen CE {v:.2f} (best {best:.2f}) '
                      + ' '.join(f'{kk} {float(t.detach()):.3f}' for kk, t in terms.items()) + f' {time.time() - t0:.0f}s',
                      flush=True)
                if bad >= a.patience:
                    break
        if bad >= a.patience or step >= total:
            break
    model.load_state_dict(best_state)
    return model, dict(cfg=cfg, fold=k, es_best=best, steps=step, total=total, history=hist,
                       seconds=time.time() - t0, init=info.get('aux_spec', ''), intents=a.intents, actions=list(ACTIONS))


def run_fold(a, k, pool):
    tr_g, es_g, te_g = pool.fold(k)
    vocab, counts = pool.vocab(tr_g, a.min_games)
    d = run_dir(a.tag)
    todo = [c for c in a.configs.split(',') if not os.path.exists(os.path.join(d, f'{c}_f{k}.npz'))]
    if not todo:
        return
    rows = np.concatenate([np.arange(pool.off[g], pool.off[g + 1]) for g in tr_g])
    states = M.TrainStates(a.cache, split=SPLIT, rows=rows, features=a.features)
    tr = RN.Games(SPLIT, None, swap=True, cache=a.cache, states=states, extras='lagged', games=tr_g, intents=a.intents)
    es = RN.Games(SPLIT, None, cache=a.cache, extras='lagged', games=es_g, features=a.features, intents=a.intents)
    te = RN.Games(SPLIT, None, cache=a.cache, extras='lagged', games=te_g, features=a.features, intents=a.intents)
    sq = state_queens(pool, vocab, tr.n)
    te_known = np.stack([t.numpy() for t in batch_queens(sq, te.rows, te.n, True)], 1)
    print(f'fold {k}: train {tr.G} games, es {es.G}, test {te.G}; {len(vocab)} queens with >= {a.min_games} '
          f'side-games; test queen-states known {np.mean(te_known > 0) if te.G else 0:.1%}', flush=True)
    for c in todo:
        print(f'== {c}_f{k}', flush=True)
        model, info = train(c, k, a, pool, vocab, sq, tr, es)
        res, act = {}, np.zeros((0, 2), np.int8)
        use_ids = parse_cfg(c)[0]
        for name, use in (('main', use_ids),) + ((('hidden', False),) if use_ids else ()) if te.G else ():
            p = predict(model, te, sq, use, pool)
            ce, act, ne = p[:3]
            res[name] = dict(ce=ce, ne=ne)
            if len(p) > 3:
                res[name].update(id_rank=p[3], id_ce=p[4])
        np.savez(os.path.join(d, f'{c}_f{k}.npz'), rows=te.rows, act=act, known=te_known, games=te_g,
                 **{f'{n}_{kk}': v for n, r in res.items() for kk, v in r.items()})
        json.dump(info, open(os.path.join(d, f'{c}_f{k}.json'), 'w'), indent=1)
        torch.save(RN.checkpoint(model, info), os.path.join(d, f'{c}_f{k}.pt'))
        if use_ids:
            sfx = '' if c == 'ids' else '_' + c.replace('+', '_')
            inv = {i: u for u, i in vocab.items()}
            E = model.emb.weight.detach().cpu().numpy()
            np.savez(os.path.join(d, f'emb{sfx}_f{k}.npz'), emb=E, user_id=np.array([inv.get(i, -1) for i in range(len(E))]),
                     games=np.array([counts.get(inv.get(i, -1), 0) for i in range(len(E))]),
                     prior=model.prior.weight.detach().cpu().numpy())


def _load(d, c, k):
    """Test predictions of config c on fold k: {'main': ce, 'hidden': ce, ...} (also reads the v1/v2 key names)."""
    f = os.path.join(d, f'{c}_f{k}.npz')
    if not os.path.exists(f):
        return None
    z = dict(np.load(f))
    for old, new in ((f'{c}_', 'main_'), ('ids_hidden_', 'hidden_')):
        for kk in [x for x in z if x.startswith(old)]:
            z.setdefault(new + kk[len(old):], z[kk])
    return z


def base_entropy(act):
    """Entropy (nats) of the empirical distribution of true queen next actions: the CE of always predicting the
    base rate, the denominator of the normalized CE."""
    p = np.bincount(np.asarray(act).ravel(), minlength=N_ACT) / act.size
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def _boot(pool, rows, known, delta, scale=1000, seed=0):
    """Paired game bootstrap 95% interval of a per-queen-state difference (x scale)."""
    gi = np.searchsorted(pool.off, rows, side='right') - 1
    gs = np.bincount(gi, weights=(delta * known).sum(1)); gn = np.bincount(gi, weights=known.sum(1))
    sel = gn > 0; gs, gn = gs[sel], gn[sel]
    bs = np.random.default_rng(seed).integers(0, len(gs), (1000, len(gs)))
    b = scale * gs[bs].sum(1) / gn[bs].sum(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def report(a, pool):
    """Per fold and config: held-out queen next-action normalized CE (NCE) on known queens; each ids config
    against the anon config with the same context ('ids+ctx+id' -> 'anon+ctx'); '+ctx' against no context; queen
    inference.

    NCE = CE / H, H = the entropy of the fold's true queen next actions (known queens): the CE of predicting the
    base rate, so 1 = no better than the action mix, 0 = perfect. Differences are in points of NCE (x 100);
    raw CE (nats x 1000) stays in the json and in brackets."""
    d = os.path.join(RUNS, a.tag)
    lines = [f'{a.tag}: queen next-action normalized CE (CE / entropy of the base-rate action mix; per queen-state, '
             'sides whose queen has an embedding), held-out folds. Differences: points of NCE (x 100). '
             'Next-event CE: raw nats x 1000.', '']
    out = {}
    cfgs = sorted({f.rsplit('_f', 1)[0] for f in os.listdir(d) if f.endswith('.npz') and not f.startswith('emb')
                   and '_f' in f}, key=lambda c: (c.count('+'), c)) if os.path.isdir(d) else []
    for k in range(FOLDS):
        Z = {c: z for c in cfgs if (z := _load(d, c, k)) is not None}
        if not Z:
            continue
        known = next(iter(Z.values()))['known'] > 0
        rows = next(iter(Z.values()))['rows']
        H = base_entropy(next(iter(Z.values()))['act'][known])
        sc = 100 / H                                                  # nats -> points of NCE
        r = {c: 1000 * float(z['main_ce'][known].mean()) for c, z in Z.items()}
        rh = {c: 1000 * float(z['hidden_ce'][known].mean()) for c, z in Z.items() if 'hidden_ce' in z}
        nce = {c: v / 1000 / H for c, v in r.items()}
        nceh = {c: v / 1000 / H for c, v in rh.items()}
        ne = {c: 1000 * float(z['main_ne'].mean()) for c, z in Z.items()}
        o = out[k] = dict(nce=nce, nce_hidden=nceh, base_entropy=H, ce=r, hidden=rh, ne=ne, gain={}, ctx={}, id={})
        lines.append(f'fold {k}: base-rate entropy {H:.4f} nats')
        for c in Z:
            lines.append(f'  {c:20s} NCE {nce[c]:.4f} [CE {r[c]:7.2f}]' +
                         (f'   queens hidden {nceh[c]:.4f}' if c in nceh else '') + f'   next-event CE {ne[c]:.1f}')
        for c, z in Z.items():
            if not c.startswith('ids'):
                continue
            base = 'anon' + ''.join('+' + x for x in ('ctx', 'time') if x in c.split('+'))
            if base in Z:
                dl = z['main_ce'] - Z[base]['main_ce']
                ci = _boot(pool, rows, known, dl, sc)
                acts = z['act'][known]
                per = {ACTIONS[x]: sc * float(dl[known][acts == x].mean()) for x in np.unique(acts)
                       if (acts == x).sum() > 1000}
                freq = {ACTIONS[x]: float((acts == x).mean()) for x in np.unique(acts)}
                dn = 100 * (nce[c] - nce[base])
                o['gain'][c] = dict(vs=base, d=dn, ci=ci, d_ce=r[c] - r[base], per_action=per, freq=freq)
                lines.append(f'  identity gain {c} - {base}: {dn:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] [CE {r[c] - r[base]:+.2f}]'
                             '   by true next action: ' +
                             ', '.join(f'{n} {v:+.2f}' for n, v in sorted(per.items(), key=lambda kv: kv[1])[:6]))
            if 'hidden_id_rank' in z:
                rk = z['hidden_id_rank']; ok = rk >= 0
                n_q = int(np.load(os.path.join(d, f"emb_{c.replace('+', '_')}_f{k}.npz"))['emb'].shape[0] - 1) \
                    if os.path.exists(os.path.join(d, f"emb_{c.replace('+', '_')}_f{k}.npz")) else 0
                o['id'][c] = dict(top1=float((rk[ok] == 0).mean()), top5=float((rk[ok] < 5).mean()),
                                  median_rank=float(np.median(rk[ok])), ce=float(np.nanmean(z['hidden_id_ce'][ok])),
                                  n_sides=int(ok.sum()), n_queens=n_q)
                q = o['id'][c]
                lines.append(f'  queen inference ({c}, queen hidden, end of game, {q["n_sides"]} sides, {n_q} queens): '
                             f'top-1 {q["top1"]:.1%}, top-5 {q["top5"]:.1%}, median rank {q["median_rank"]:.0f}, '
                             f'CE {q["ce"]:.2f} nats (uniform {math.log(max(n_q, 1)):.2f})')
        for c in Z:
            if '+time' in c and c.replace('+time', '') in Z:
                b0 = c.replace('+time', '')
                dl = Z[c]['main_ce'] - Z[b0]['main_ce']
                ci = _boot(pool, rows, known, dl, sc)
                dn = 100 * (nce[c] - nce[b0])
                o['ctx'][c] = dict(vs=b0, d=dn, ci=ci, d_ce=r[c] - r[b0])
                lines.append(f'  time gain {c} - {b0}: {dn:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] [CE {r[c] - r[b0]:+.2f}]')
        for c in Z:
            if '+ctx' in c and c.replace('+ctx', '') in Z:
                b0 = c.replace('+ctx', '')
                dl = Z[c]['main_ce'] - Z[b0]['main_ce']
                ci = _boot(pool, rows, known, dl, sc)
                dn = 100 * (nce[c] - nce[b0])
                o['ctx'][c] = dict(vs=b0, d=dn, ci=ci, d_ce=r[c] - r[b0])
                lines.append(f'  context gain {c} - {b0}: {dn:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] [CE {r[c] - r[b0]:+.2f}]')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(HERE, f'results_{a.tag}.txt'), 'w').write(txt + '\n')
    json.dump(out, open(os.path.join(HERE, f'results_{a.tag}.json'), 'w'), indent=1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--init-tag', default='cv_n200000_cont')
    ap.add_argument('--folds', default='0')
    ap.add_argument('--configs', default='ids,anon')
    ap.add_argument('--features', default='features60_lag',
                    help='features (the 52 the GRU was trained on) or features60_lag (CatBoost-60 inputs, add_features60.py)')
    ap.add_argument('--min-games', type=int, default=50)
    ap.add_argument('--emb-dim', type=int, default=16)
    ap.add_argument('--emb-dropout', type=float, default=0.15)
    ap.add_argument('--lr', type=float, default=3e-4, help='pretrained GRU and heads')
    ap.add_argument('--lr-emb', type=float, default=3e-3, help='embeddings, input projection, action prior')
    ap.add_argument('--wd', type=float, default=1e-6)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--batch-games', type=int, default=256)
    ap.add_argument('--evals-per-epoch', type=int, default=4)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--w-queen', type=float, default=1.0)
    ap.add_argument('--w-players', type=float, default=0.3)
    ap.add_argument('--w-ne', type=float, default=0.3)
    ap.add_argument('--w-end', type=float, default=0.1)
    ap.add_argument('--w-wp', type=float, default=0.1)
    ap.add_argument('--w-id', type=float, default=0.1, help="queen-inference loss ('+id' configs)")
    ap.add_argument('--id-dropout', type=float, default=0.3,
                    help="'+id' configs hide each queen for at least this share of training games (the inference targets)")
    ap.add_argument('--scene-dim', type=int, default=8)
    ap.add_argument('--intents', default='intents', choices=tuple(BI.ACTION_SETS),
                    help='next-action targets: intents (21 actions), intents_sk (speed-warrior and speed-worker kills split '
                         'out) or intents_skd (also deaths by killer)')
    ap.add_argument('--context-file', default='context',
                    help="'+ctx' inputs: context (exact ratings) or context_t3 (3 rating tiers, build_queen_context.py --tiers 3)")
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--hp-from', help='a queen_search.py search.json: take its best trial\'s hyperparameters')
    a = ap.parse_args(argv)
    set_actions(a.intents)
    if a.hp_from:
        for k, v in json.load(open(a.hp_from))['best']['hp'].items():
            setattr(a, k, v)
        print(f'hyperparameters from {a.hp_from}:', json.load(open(a.hp_from))['best']['hp'], flush=True)
    return a


def main(argv=None):
    a = parse_args(argv)
    pool = Pool(a.cache, a.context_file)
    if not a.report_only:
        for k in (int(x) for x in a.folds.split(',')):
            run_fold(a, k, pool)
    report(a, pool)


if __name__ == '__main__':
    main()
