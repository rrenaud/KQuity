"""Faster data path and GRU forward for train_rnn.py (ROCm/MIOpen tuning).

GpuGames: a train_rnn.Games whose per-state arrays live on the GPU, so a batch is a few gathers instead of
numpy fancy indexing + host->device copies. Same contents as Games.batch (same virtual swap rules).

scatter_pad / gather_unpad: to_padded / from_padded without torch.split + pad_sequence (one kernel each).
"""
import numpy as np
import torch


class GpuGames:
    def __init__(self, games, dev):
        g = games
        missing = [k for k in ('intents', 'rates', 'heat') if getattr(g, k, None) is not None]
        if missing:
            raise ValueError(f'GpuGames does not carry the {missing} sidecars; run without --fast-data')
        self.src, self.G, self.n, self.size, self.swap = g, g.G, g.n, g.size, g.swap
        self.lengths, self.off, self.lagged, self.base_name = g.lengths, g.off, g.lagged, g.base_name
        self.states = g.states
        self.dev = dev
        d = g.states.d
        T = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt).to(dev)  # noqa: E731
        fkey = getattr(g.states, 'fkey', 'features')
        self.X = T(d[fkey])
        self.sel_t = T(getattr(g, 'sel', np.arange(g.G)), torch.int64)
        self.y = T(d['labels'])
        self.extras = T(g.extras)
        self.off_t = T(g.off, torch.int64)
        self.len_t = T(np.diff(g.off), torch.int64)  # by split game index (g.lengths is by view index)
        if hasattr(g.states, 'perm'):  # TrainStates: the swap that matches its feature width
            perm, sign = g.states.perm, g.states.sign
        else:
            from symmetry import SWAP_PERM as perm, SWAP_SIGN as sign
        self.perm = T(perm, torch.int64); self.sign = T(sign)
        self.base = self.base_sw = None
        if g.base_name:
            self.base = T(d[g.base_name])
            if g.swap:
                self.base_sw = T(d[g.base_name + '_swap'])
        self.dt = T(g.dt) if g.lagged else None
        self.ev = None
        if g.ev is not None:
            self.ev = dict(cls=T(g.ev['cls'], torch.int64), dtb=T(g.ev['dtb'], torch.int64),
                           perm=T(g.ev['perm'], torch.int64), C=g.ev['C'])

    def batch(self, games, max_len=0):
        """games: numpy/tensor of game indices in [0, size). Returns Games.batch's dict, tensors on the GPU,
        plus 'lens_t' (GPU) and 'pos' (position of each state in its game)."""
        gt = torch.as_tensor(np.ascontiguousarray(games), dtype=torch.int64).to(self.dev)
        b = self.sel_t[gt % self.G]
        sw = gt >= self.G
        lens = self.len_t[b]
        if max_len:
            lens = lens.clamp(max=max_len)
        lens_np = lens.cpu().numpy()  # needed on host for pack_padded_sequence anyway
        N = int(lens_np.sum())
        gi = torch.repeat_interleave(torch.arange(len(gt), device=self.dev), lens, output_size=N)
        starts = torch.cumsum(lens, 0) - lens
        pos = torch.arange(N, device=self.dev) - starts[gi]
        base_idx = self.off_t[b][gi] + pos
        s = sw[gi]
        x = self.X[base_idx]
        if self.swap:
            x = torch.where(s[:, None], x[:, self.perm] * self.sign, x)
        out = {}
        if self.lagged:
            from fast_materialize import SCREEN_WIDTH, SPEED_SNAIL_PPS
            x[:, 49] -= self.dt[base_idx] * x[:, 50] * (SPEED_SNAIL_PPS / SCREEN_WIDTH)
            if self.ev is not None:
                c = self.ev['cls'][base_idx]
                c = torch.where(s, self.ev['perm'][c], c)
                out = dict(ev=c, dtb=self.ev['dtb'][base_idx])
        y = self.y[base_idx]
        y = torch.where(s, 1 - y, y)
        base = None
        if self.base is not None:
            base = self.base[base_idx]
            if self.base_sw is not None:
                base = torch.where(s, self.base_sw[base_idx], base)
        virt = (base_idx + s.long() * self.n).cpu().numpy()
        return dict(idx=virt, lens=lens_np, lens_t=lens, gi=gi, pos=pos, x=x, extra=self.extras[base_idx], y=y,
                    base=base, **out)


def to_device_batch(b, dev):
    """A train_rnn.Games.batch dict moved to dev, with GpuGames' extra keys (lens_t, gi, pos)."""
    out = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
    lens = torch.as_tensor(b['lens'], device=dev)
    N = int(b['lens'].sum())
    gi = torch.repeat_interleave(torch.arange(len(lens), device=dev), lens, output_size=N)
    out.update(lens_t=lens, gi=gi, pos=torch.arange(N, device=dev) - (torch.cumsum(lens, 0) - lens)[gi])
    return out


def amp_ctx(amp):
    import contextlib
    if not amp or amp == 'none':
        return contextlib.nullcontext()
    return torch.autocast('cuda', dtype={'fp16': torch.float16, 'bf16': torch.bfloat16}[amp])


def scatter_pad(flat, gi, pos, B, L):
    pad = flat.new_zeros(B, L, flat.shape[1])
    pad[gi, pos] = flat
    return pad


def gather_unpad(pad, gi, pos):
    return pad[gi, pos]


def seq_forward(model, b, mode='packed', base=None):
    """SeqModel.forward on a GpuGames batch, with the same parameters (checkpoints interchangeable).
    packed: pack_padded_sequence as train_rnn. padded: the GRU runs over the zero-padded batch without packing;
    a GRU is causal, so outputs at valid positions are identical (padding only follows them)."""
    from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence
    trunk_aux = None
    if model.trunk is not None:
        _, trunk_aux, h0 = model.trunk(b['x'])
    else:
        h0 = model.encoder(b['x'])
    z = torch.cat([h0, b['extra']], 1)
    B, L = len(b['lens']), int(b['lens'].max())
    pad = scatter_pad(z, b['gi'], b['pos'], B, L)
    if mode == 'packed':
        packed = pack_padded_sequence(pad, torch.as_tensor(b['lens']), batch_first=True, enforce_sorted=False)
        for i, g in enumerate(model.gru):
            if i:
                packed = PackedSequence(model.drop(packed.data), packed.batch_sizes, packed.sorted_indices,
                                        packed.unsorted_indices)
            packed, _ = g(packed)
        out, _ = pad_packed_sequence(packed, batch_first=True, total_length=L)
    elif mode == 'padded':
        out = pad
        for i, g in enumerate(model.gru):
            if i:
                out = model.drop(out)
            out, _ = g(out)
    else:
        raise ValueError(mode)
    h = gather_unpad(out, b['gi'], b['pos'])
    logit = model.head(model.drop(h)).squeeze(-1)
    if base is not None:
        logit = logit + base
    aux = model.aux(h) if model.aux is not None else trunk_aux
    return logit, aux, h


def bucketed_order(order, lengths_of, batch_games, k, seed):
    """Split a shuffled game order into chunks of k batches, sort each chunk by game length, cut into batches,
    and shuffle the batch order. Returns a list of game-index arrays. k=0: plain consecutive batches."""
    if not k:
        return [order[s:s + batch_games] for s in range(0, len(order), batch_games)]
    rng = np.random.default_rng(seed)
    batches = []
    for c in range(0, len(order), batch_games * k):
        ch = order[c:c + batch_games * k]
        ch = ch[np.argsort(lengths_of(ch), kind='stable')]
        batches += [ch[s:s + batch_games] for s in range(0, len(ch), batch_games)]
    rng.shuffle(batches)
    return batches
