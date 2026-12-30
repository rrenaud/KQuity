#!/usr/bin/env python3
"""Fast single-GPU (NVIDIA) trainer for the win-probability GRU: train_rnn arm 2a, 12x faster on an RTX 4090
(a 200K-game fold in 53 s instead of 650-680 s).

Same model, inputs and objective as cv_wp.py / train_rnn.py (2a, --extras lagged). What makes it fast, in order:

  padded, not packed    A left-to-right GRU's output at a valid step cannot depend on padding to its right, so
                        pack_padded_sequence is not needed. cuDNN's backward pass on packed batches is ~8x its forward.
  length buckets        Random batches of 256 games are only 26% real states once padded. Games are shuffled, cut into
                        pools of --pool batches, sorted by length within a pool, and cut into batches (~95% real).
  fixed-state batches   Batches hold a fixed number of padded cells, not of games, so the per-batch mean loss still
                        weights every state (nearly) equally even though a batch's games have similar lengths.
  two buckets a step    A step on games of a single length trains worse, so each step mixes --micro 2 length buckets.
  one cuDNN call        One 3-layer nn.GRU instead of three 1-layer ones (dropout must be 0, as in the tuned config).
  fp16 autocast         with a GradScaler. bf16 is slower than fp32 here: PyTorch 2.10's cuDNN path is not fast for it.
  data on the GPU       Features and targets live in GPU memory (~9 GB for 212K games); the team swap is done there.

Test log loss of fold 0 (game_id % 5) of cv_n200000, WP only, mean of 3 seeds (mn = milli-nats per state):
  train_rnn 568.23   --micro 1 569.10   --micro 1 --no-amp 569.08   --micro 2 568.48   --micro 4 568.50   --micro 8 568.33
So fp16 costs nothing and the default is about 0.25 mn worse than train_rnn; --micro 8 (139 s) closes most of that.

Checkpoints convert to and from train_rnn.SeqModel (to_seqmodel_state / from_seqmodel_state).

Memory across games (--memory, see SESSION_MEMORY.md) adds a slow per-cabinet state built from the previous games.

Seat order (--seat-order role, the default; run name @role): the ten player slots of the intent targets and of the session
memory hold seat roles (seat_roles.py: own / opponent side x outside / inside), not cabinet seat names, so a slot means the
same seat habits for both teams and the team swap maps each role to itself. pid is the old order, whose swap sent the
snail seat to the other team's outside seat on the opponent's side. Needs build_gold_on_left.py.

usage: python state_seq/train_gru_fast.py --cache state_seq/cache_scale/cv_n200000 --tag fast_n200000 --folds 0
           [--configs control=,ne+in+end=next_event:0.3+intent_next:1+game_end:0.3] [--fold-by game|session]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import build_events as BE  # noqa: E402
import seat_roles  # noqa: E402
from build_data import load_split  # noqa: E402
from build_intents import END_SWAP, K as N_ACT, N_END, N_PLAYERS, SLOT_SWAP  # noqa: E402
from train_mlp import run_dir, swap_of  # noqa: E402

HP = dict(hidden=512, layers=3, lr=0.0014272279614843807, wd=1e-6)  # best 2a of the 25K search (cv_wp.py's default)
SPLIT = 'all'


class GpuGames:
    """The whole pool on the GPU. Game g in [G, 2G) is the team swap of game g - G."""

    def __init__(self, cache, dev='cuda', aux=True, features='features', seat_order='pid'):
        from fast_materialize import SCREEN_WIDTH, SPEED_SNAIL_PPS
        from next_event import lagged_extras
        t = time.time()
        d = load_split(SPLIT, ['game_offsets', 'game_ids', 'labels', features], out=cache)
        evd, ind = (os.path.join(cache, SPLIT, x) for x in ('events', 'intents'))
        ev = {k: np.load(os.path.join(evd, k + '.npy')) for k in
              ('ev_dt', 'ev_dt_lag', 'ev_ts_prev') + (('ev_op', 'ev_team', 'ev_sub') if aux else ())}
        self.off_np = np.asarray(d['game_offsets'])
        self.len_np = np.diff(self.off_np)
        self.G, self.n = len(self.len_np), int(self.off_np[-1])
        self.gid = np.asarray(d['game_ids'][self.off_np[:-1]]).astype(np.int64)
        self.y_np = np.asarray(d['labels'])
        self.dev = dev
        X = np.array(d[features], np.float32)
        # lagged inputs only: the snail is moved back to the previous event's time, as train_rnn.Games.batch
        X[:, 49] -= ev['ev_dt'].astype(np.float32) * X[:, 50] * (SPEED_SNAIL_PPS / SCREEN_WIDTH)
        to = lambda a: torch.as_tensor(a).to(dev)  # noqa: E731
        self.x, self.e = to(X), to(lagged_extras(ev['ev_dt_lag'], ev['ev_ts_prev']))
        del X
        self.y, self.off, self.len = to(self.y_np.copy()), to(self.off_np.copy()), to(self.len_np.copy())
        perm, sign = swap_of(self.x.shape[1])
        self.perm, self.sign = to(perm), to(sign)
        self.aux = aux
        self.seat_order = seat_order
        self.gol = None                                        # gold_on_left per game
        if seat_order == 'role':
            from build_gold_on_left import load as load_gol
            self.gol = to(load_gol(self.gid).astype(np.int64))
        # slots[gold_on_left, swapped, j]: the pid slot whose player is in slot j of the (swapped) game
        P = seat_roles.ROLE_FROM_PID_SLOT if seat_order == 'role' else np.tile(np.arange(N_PLAYERS), (2, 1))
        self.slots = to(np.stack([P, P[:, SLOT_SWAP]], 1))
        if aux:
            tab = BE.load_class_table()
            self.cls = to(BE.classes_of(ev['ev_op'], ev['ev_team'], ev['ev_sub'], tab).astype(np.uint8))
            self.dtb = to(BE.dt_bucket(ev['ev_dt']).astype(np.uint8))
            self.cperm, self.C = to(BE.swap_class_perm(tab)), len(tab['classes'])
            self.act = to(np.load(os.path.join(ind, 'int_next.npy')))
            self.end = to(np.load(os.path.join(ind, 'int_end.npy')))
            self.end_swap = to(END_SWAP)
        print(f'{self.G} games, {self.n} states on {dev} in {time.time() - t:.0f}s', flush=True)

    def batch(self, games, targets=True):
        """games: 1-D int64 array in [0, 2G). Time-major (T, B, ...) padded tensors; mask marks real states."""
        g = torch.as_tensor(games, device=self.dev)
        sw, g = g >= self.G, g % self.G
        ln = self.len[g]
        T = int(self.len_np[np.asarray(games) % self.G].max())
        t = torch.arange(T, device=self.dev)[:, None]
        mask = t < ln
        idx = self.off[g] + torch.minimum(t, ln - 1)
        x = self.x[idx]
        x = torch.where(sw[None, :, None], x[..., self.perm] * self.sign, x)
        y = self.y[idx].float()
        b = dict(g=g, sw=sw, idx=idx, mask=mask, x=x, e=self.e[idx], y=torch.where(sw, 1 - y, y))
        if self.aux and targets:
            c, a, n = self.cls[idx].long(), self.act[idx].long(), self.end[idx].long()
            slot = self.slots[self.gol[g] if self.gol is not None else torch.zeros_like(g), sw.long()]
            b.update(cls=torch.where(sw, self.cperm[c], c), dtb=self.dtb[idx].long(),
                     act=a.gather(2, slot[None].expand(len(a), -1, -1)), end=torch.where(sw, self.end_swap[n], n))
        return b

    def standardizer(self, games, k=1_000_000, seed=0):
        """Mean / SD of the inputs over a sample of the games' states, original + swapped (train_mlp.build_encoder).
        train_mlp fits it before the snail correction; the difference is a sub-pixel shift of one column."""
        keep = np.zeros(self.G, bool); keep[games] = True
        rows = np.flatnonzero(np.repeat(keep, self.len_np))
        r = torch.as_tensor(np.random.default_rng(seed).choice(rows, min(k, len(rows)), replace=False), device=self.dev)
        X = self.x[r].double()
        X = torch.cat([X, X[:, self.perm] * self.sign])
        sd = X.std(0, unbiased=False)
        return X.mean(0).float(), torch.where(sd < 1e-6, torch.ones_like(sd), sd).float()


def batches(lengths, games, cells, pool, rng):
    """Length-bucketed batches: shuffle, sort within pools of `pool` batches, cut at `cells` padded cells, shuffle."""
    games = rng.permutation(games)
    per_pool = max(1, int(pool * cells / lengths[games % len(lengths)].mean()))
    out = []
    for s in range(0, len(games), per_pool):
        g = games[s:s + per_pool]
        g = g[np.argsort(lengths[g % len(lengths)], kind='stable')]
        out += cut(lengths[g % len(lengths)], g, cells)
    return [out[i] for i in rng.permutation(len(out))]


def cut(L, g, cells):
    """Cut length-sorted games g (lengths L, ascending) into runs whose padded size stays within cells."""
    out, s = [], 0
    for i in range(len(g)):
        if i > s and (i + 1 - s) * L[i] > cells:
            out.append(g[s:i]); s = i
    out.append(g[s:])
    return out


class FastGRU(nn.Module):
    def __init__(self, mu, sd, hidden=512, layers=3, terms=None, n_cls=0, memory=None):
        super().__init__()
        self.register_buffer('mu', mu); self.register_buffer('sd', sd)
        self.memory = memory
        d_mem = memory.d_step if memory is not None else 0
        self.gru = nn.GRU(len(mu) + 2 + d_mem, hidden, layers)
        self.head = nn.Linear(hidden, 1)
        terms = terms or {}
        self.ne = nn.ModuleList([nn.Linear(hidden, n_cls), nn.Linear(hidden, BE.N_DT)]) if 'next_event' in terms else None
        self.intent = nn.Linear(hidden, N_PLAYERS * N_ACT) if 'intent_next' in terms else None
        self.end = nn.Linear(hidden, N_END) if 'game_end' in terms else None

    def forward(self, b):
        z = torch.cat([(b['x'] - self.mu) / self.sd, b['e']], -1)
        h0 = None
        if self.memory is not None:
            h0, step = self.memory(b)
            z = torch.cat([z, step.expand(len(z), -1, -1)], -1)
        h, _ = self.gru(z, h0)
        return self.head(h).squeeze(-1), h


def loss_fn(model, b, logit, h, terms):
    m = b['mask']
    loss = F.binary_cross_entropy_with_logits(logit[m].float(), b['y'][m])
    if terms:
        h = h[m]
        ce = lambda z, t: F.cross_entropy(z.float(), t)  # noqa: E731
        if 'next_event' in terms:
            loss = loss + terms['next_event'] * (ce(model.ne[0](h), b['cls'][m]) + ce(model.ne[1](h), b['dtb'][m]))
        if 'intent_next' in terms:
            loss = loss + terms['intent_next'] * ce(model.intent(h).view(-1, N_ACT), b['act'][m].reshape(-1))
        if 'game_end' in terms:
            loss = loss + terms['game_end'] * ce(model.end(h), b['end'][m])
    return loss


@torch.no_grad()
def predict(model, data, games, amp=True, cells=400_000):
    """(state rows, logits) of the games, original orientation, in game order."""
    model.eval()
    games = np.asarray(games)
    order = games[np.argsort(data.len_np[games], kind='stable')]
    out = torch.full((data.n,), float('nan'), device=data.dev)
    for g in cut(data.len_np[order], order, cells):
        b = data.batch(g, targets=False)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logit, _ = model(b)
        out[b['idx'][b['mask']]] = logit[b['mask']].float()
    rows = np.concatenate([np.arange(data.off_np[g], data.off_np[g + 1]) for g in games])
    return rows, out[torch.as_tensor(rows, device=data.dev)].cpu().numpy()


@torch.no_grad()
def intent_loss(model, data, games, amp=True, cells=400_000):
    """Next-action cross-entropy (nats) summed over each game's states, (games, 10 slots in the model's slot order)."""
    model.eval()
    games = np.asarray(games); order = games[np.argsort(data.len_np[games], kind='stable')]
    out = torch.zeros((data.G, N_PLAYERS), device=data.dev)
    for g in cut(data.len_np[order], order, cells):
        b = data.batch(g)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            _, h = model(b)
            z = model.intent(h)
        ce = F.cross_entropy(z.float().view(-1, N_ACT), b['act'].reshape(-1), reduction='none').view(b['act'].shape)
        out[b['g']] = (ce * b['mask'][..., None]).sum(0)
    return out[torch.as_tensor(games, device=data.dev)].cpu().numpy()


def bce(z, y):
    z = np.asarray(z, np.float64)
    return np.logaddexp(0, z) - y * z


def train(model, data, tr, es, terms, a, seed, log=print):
    """Train on games tr (original + swapped), keep the snapshot with the best WP loss on es."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    both = np.r_[tr, tr + data.G]
    cells = int(a.batch_games * data.len_np[tr].mean() / 0.95)  # ~ the states of a random batch of batch_games games
    # a step = --micro length buckets drawn at random, so its gradient mixes game lengths like a random batch does
    plan = []
    for _ in range(a.epochs):
        bs = batches(data.len_np, both, cells // a.micro, a.pool * a.micro, rng)
        plan.append([bs[i:i + a.micro] for i in range(0, len(bs), a.micro)])
    total = sum(map(len, plan))
    decay = [p for n, p in model.named_parameters() if not n.startswith('memory.gate')]
    gate = [p for n, p in model.named_parameters() if n.startswith('memory.gate')]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd)] + ([dict(params=gate, weight_decay=0.0)] if gate else []),
                            lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler('cuda', enabled=a.amp)
    every = max(1, math.ceil(len(plan[0]) / a.evals_per_epoch))
    best, best_state, hist, step, t0, t_eval = float('inf'), None, [], 0, time.time(), 0.0
    run = torch.zeros((), device=data.dev); nrun = 0
    for ep, bs in enumerate(plan):
        for micro in bs:
            model.train()
            n_states = [int(data.len_np[g % data.G].sum()) for g in micro]
            for g, ns in zip(micro, n_states):
                b = data.batch(g, targets=bool(terms))
                with torch.autocast('cuda', dtype=torch.float16, enabled=a.amp):
                    logit, h = model(b)
                    loss = loss_fn(model, b, logit, h, terms) * (ns / sum(n_states))
                scaler.scale(loss).backward()
                run += loss.detach()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            nrun += 1; step += 1
            if step % every == 0 or step == total:
                torch.cuda.synchronize(); te = time.time()
                rows, z = predict(model, data, es, a.amp)
                v = float(1000 * bce(z, data.y_np[rows]).mean())
                hist.append((step, v, float(run) / nrun)); run.zero_(); nrun = 0
                if v < best:
                    best = v; best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                t_eval += time.time() - te
                log(f'  step {step}/{total} ep {ep} train {hist[-1][2]:.4f} es {v:.2f} (best {best:.2f}) '
                    f'{time.time() - t0:.0f}s (eval {t_eval:.0f}s)')
    model.load_state_dict(best_state)
    return dict(es_logloss=best, steps=step, seconds=time.time() - t0, eval_seconds=t_eval, history=hist,
                ms_per_step=1000 * (time.time() - t0 - t_eval) / step, scale=float(scaler.get_scale()))


def from_seqmodel_state(sd):
    """train_rnn.SeqModel (2a) state dict -> FastGRU state dict."""
    out = {}
    for k, v in sd.items():
        p = k.split('.')
        if p[0] == 'gru':
            k = f'gru.{p[2][:-1]}{p[1]}'  # gru.<layer>.weight_ih_l0 -> gru.weight_ih_l<layer>
        elif p[0] == 'encoder':
            k = p[1]
        out[k] = v
    return out


def to_seqmodel_state(sd):
    """Inverse of from_seqmodel_state (models without --memory)."""
    out = {}
    for k, v in sd.items():
        if k.startswith('gru.'):
            name, layer = k[4:].rsplit('_l', 1)
            k = f'gru.{layer}.{name}_l0'
        elif k in ('mu', 'sd'):
            k = 'encoder.' + k
        out[k] = v
    return out


def parse_terms(spec):
    out = {k: float(v) for k, v in (p.split(':') for p in spec.split('+') if p)}
    bad = set(out) - {'next_event', 'intent_next', 'game_end'}
    if bad:
        raise ValueError(f'unsupported auxiliaries {bad}')
    return out


def folds_of(data, by, cache):
    """Fold of every game: game_id % 5 (as cv_wp.py), or by cabinet session (session_memory.py), so that no
    session is split between training and test."""
    if by == 'game':
        return data.gid % 5, (data.gid // 5) % 10 == 0
    import session_memory as SM
    s = SM.load_index(cache)['session']
    h = np.random.default_rng(0).integers(0, 50, s.max() + 1)[s]
    return h % 5, h // 5 == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--folds', default='0')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--configs', default='control=', help='name=aux spec, comma separated; empty spec = WP only')
    ap.add_argument('--fold-by', default='game', choices=['game', 'session'])
    ap.add_argument('--memory', default='none', help='none, or a comma list of session_memory.py kinds: one arm each')
    ap.add_argument('--seat-order', default='role', choices=['role', 'pid'])
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--evals-per-epoch', type=int, default=4)
    ap.add_argument('--batch-games', type=int, default=256, help='average games per batch')
    ap.add_argument('--pool', type=int, default=48, help='batches per length-sorting pool')
    ap.add_argument('--micro', type=int, default=2, help='length buckets per optimizer step (same states per step)')
    ap.add_argument('--limit-games', type=int, default=0, help='smoke test: random subset of training games')
    ap.add_argument('--no-amp', dest='amp', action='store_false')
    for k, v in HP.items():
        ap.add_argument('--' + k, type=type(v), default=v)
    a = ap.parse_args(argv)
    if a.limit_games:
        a.tag += f'_limit{a.limit_games}'
    configs = dict(p.split('=', 1) for p in a.configs.split(','))
    data = GpuGames(a.cache, aux=any(configs.values()), seat_order=a.seat_order)
    fold, is_es = folds_of(data, a.fold_by, a.cache)
    d = run_dir(a.tag)
    now = lambda: subprocess.check_output(['date'], env={**os.environ, 'TZ': 'America/Los_Angeles'}, text=True).strip()  # noqa: E731
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    for k in map(int, a.folds.split(',')):
        tr, es, te = (np.flatnonzero(m) for m in ((fold != k) & ~is_es, (fold != k) & is_es, fold == k))
        if a.limit_games:
            tr = np.random.default_rng(0).choice(tr, a.limit_games, replace=False)
        mu, sd = data.standardizer(tr)
        for mem in a.memory.split(','):
            for c, spec in configs.items():
                for seed in map(int, a.seeds.split(',')):
                    name = f'{c}{"" if mem == "none" else "@" + mem}{"@role" if a.seat_order == "role" else ""}_f{k}_s{seed}'
                    if os.path.exists(os.path.join(d, name + '.npz')):
                        continue
                    start = now()
                    print(f'== {name}: train {len(tr)}, early-stop {len(es)}, test {len(te)} games', flush=True)
                    torch.manual_seed(seed)
                    memory = None
                    if mem != 'none':
                        import session_memory as SM
                        memory = SM.make(mem, a.cache, data, a.hidden, a.layers)
                    terms = parse_terms(spec)
                    model = FastGRU(mu, sd, a.hidden, a.layers, terms, getattr(data, 'C', 0), memory).to(data.dev)
                    info = train(model, data, tr, es, terms, a, seed, lambda s: print(s, flush=True))
                    rows, z = predict(model, data, te, a.amp)
                    info.update(test_logloss=float(1000 * bce(z, data.y_np[rows]).mean()), config=c, aux=spec, memory=mem,
                                fold=k, seed=seed, args=vars(a), git=git, start=start, end=now(),
                                peak_gb=torch.cuda.max_memory_allocated() / 1e9)
                    print(f'   {name}: test {info["test_logloss"]:.2f} mn, {info["seconds"]:.0f}s, '
                          f'{info["ms_per_step"]:.1f} ms/step, peak {info["peak_gb"]:.1f} GB', flush=True)
                    extra = {}
                    if model.intent is not None:
                        ce = intent_loss(model, data, te, a.amp)
                        extra = dict(intent_games=te, intent_ce=ce.astype(np.float32))
                        info['test_intent_ce'] = float(ce.sum() / (N_PLAYERS * data.len_np[te].sum()))
                    np.savez(os.path.join(d, name + '.npz'), rows=rows, logit=z, **extra)
                    json.dump(info, open(os.path.join(d, name + '.json'), 'w'), indent=1)
                    torch.save(dict(state_dict=model.state_dict(), info=info), os.path.join(d, name + '.pt'))


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
