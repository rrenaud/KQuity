"""Packed multi-game files: the shared reader/writer for encoded game datasets.

Every dataset reader goes through this module (``read_packed_games`` /
``load_games``); every writer goes through ``write_packed_games``.  Per-game
payloads are the compact event encoding from event_codec.py (one header byte,
then ``[ts delta: 1-2 B][opcode+payload: 1-3 B]`` per event).  Two container
formats hold them:

v1 (legacy ``.bin``, read-only)
    [u32 num_games] then per game [u32 game_id][u16 length][payload].
    No magic or version; detected as "not v2".  Must parse to exactly the
    file size, otherwise ValueError (a truncated or foreign file is never read
    silently).

v2 (``.kqg``, written by default)
    Columnar, zstd-compressed, chunked.  All integers little-endian.

    header (32 B):
        magic   8s   b'KQGAMES\\0'
        version u16  2
        flags   u16  0
        n_chunks u32
        n_games  u64
        n_events u64
    chunk directory: n_chunks x (offset u64, n_games u32, n_events u32,
                                 payload_bytes u64)
    chunk: NCOLS x (raw_len u32, comp_len u32), then NCOLS zstd frames
           (an empty column has comp_len 0 and no frame)

    A chunk holds up to CHUNK_GAMES consecutive games.  Its columns, in order:
        game_id   u32 per game
        header    u8  per game   (version_id << 3 | map_idx << 1 | gold_on_left;
                          see game_version.py)
        n_events  u16 per game
        opcode    u8  per event
        ts_delta  u16 per event  (centiseconds since previous event)
        payload   one column per opcode class, events of that class in file
                  order.  Classes: each non-snail opcode is its own class;
                  the four snail opcodes (8-11) share one class so that the
                  snail x coordinate can be delta-coded along the game.
                    1-byte opcodes: u8 = low nibble
                    2-byte opcodes: u16 = 12-bit payload
                    snail class:   u16 snail-x delta (mod 2^16, vs the previous
                                   snail event of the same game, 0 for the
                                   first)
        snail_low u8 per snail event: the low field (pid nibble, or
                  rider<<4|eaten for snailEat)
    That is 5 + 11 + 1 = 17 columns.  Multi-byte columns are stored byte-plane
    split (all low bytes, then all high bytes) before compression, which
    roughly halves their size.

    Decoding rebuilds the exact v1 per-game payload bytes, so consumers see
    identical (game_id, bytes) pairs.  Decoding uses the Rust implementation
    (kq-rs/kqg, ``libkqg.so`` via ctypes) when it is built, else numpy.  The
    writer re-derives every game's bytes from the columns and refuses to write
    if any game does not round-trip (e.g. a non-canonical timestamp encoding).
    zstd frames carry no checksum, so (as with v1) bit flips inside a frame
    are not guaranteed to be detected; structural damage (truncation, bad
    counts, bad version) is.
"""

from __future__ import annotations

import collections.abc
import ctypes
import itertools
import mmap
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

MAGIC = b'KQGAMES\0'
VERSION = 2
CHUNK_GAMES = 4096
ZSTD_LEVEL = 19
V2_SUFFIX = '.kqg'

# Bytes of opcode+payload per opcode (must match event_codec._OPCODE_SIZES).
OPCODE_SIZES: tuple[int, ...] = (1, 1, 2, 1, 2, 2, 1, 2, 3, 3, 3, 3, 2, 1)
_OPSZ = np.array(OPCODE_SIZES + (0, 0), dtype=np.uint8)
_SNAIL_CLASS = 8
# opcode -> payload class (snail ops 8..11 -> 8); invalid opcodes -> 255
_OP_CLASS = np.array(list(range(8)) + [8, 8, 8, 8, 12, 13, 255, 255], dtype=np.uint8)
_CLASSES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13)
# class -> stored payload width in bytes (snail class handled specially)
_CLASS_WIDTH = {c: (1 if OPCODE_SIZES[c] == 1 else 2) for c in _CLASSES if c != _SNAIL_CLASS}

_HDR = struct.Struct('<8sHHIQQ')
_DIR = struct.Struct('<QIIQ')  # offset, n_games, n_events, payload bytes
_COLLEN = struct.Struct('<II')
_NCOLS = 5 + len(_CLASSES) + 1  # + snail low-field column

_V1_HEADER = struct.Struct('<I')
_V1_ENTRY = struct.Struct('<IH')
MAX_GAME_BYTES = 65535  # both writers skip larger games (v1 length field limit)


# ---------------------------------------------------------------------------
# zstd backend (stdlib on 3.14+, else the zstandard package, else pyarrow)
# ---------------------------------------------------------------------------

def _zstd_backend() -> tuple[collections.abc.Callable[[bytes, int], bytes],
                             collections.abc.Callable[[bytes, int], bytes]]:
    try:
        from compression import zstd as _z  # type: ignore[import-not-found]
        return (lambda b, lvl: _z.compress(b, level=lvl),
                lambda b, n: _z.decompress(b))
    except ImportError:
        pass
    try:
        import zstandard as _zs  # type: ignore[import-not-found]
        return (lambda b, lvl: _zs.ZstdCompressor(level=lvl).compress(b),
                lambda b, n: _zs.ZstdDecompressor().decompress(b, max_output_size=n))
    except ImportError:
        pass
    try:
        import pyarrow as _pa  # type: ignore[import-not-found]
        return (lambda b, lvl: _pa.Codec('zstd', compression_level=lvl).compress(b, asbytes=True),
                lambda b, n: _pa.Codec('zstd').decompress(b, decompressed_size=n, asbytes=True))
    except ImportError:
        pass
    raise ImportError('reading/writing .kqg files needs zstd: Python 3.14+, '
                      '`pip install zstandard`, or pyarrow')


_ZSTD: tuple | None = None


def _zstd() -> tuple:
    global _ZSTD
    if _ZSTD is None:
        _ZSTD = _zstd_backend()
    return _ZSTD


def _n_threads() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(n, 16))


# ---------------------------------------------------------------------------
# In-memory game table
# ---------------------------------------------------------------------------

@dataclass
class GameTable:
    """Games as one flat buffer of v1 per-game payloads.

    Game i is ``buf[offsets[i]:offsets[i+1]]`` with id ``game_ids[i]``.
    Iterating yields ``(game_id: int, payload: bytes)`` like read_packed_games.
    """
    game_ids: npt.NDArray[np.int64]
    offsets: npt.NDArray[np.int64]
    buf: npt.NDArray[np.uint8]
    # When buf is a view of a bytes object, slicing that object directly makes
    # one Python object per game instead of two.
    data: bytes | None = None

    def __len__(self) -> int:
        return len(self.game_ids)

    def __iter__(self) -> collections.abc.Iterator[tuple[int, bytes]]:
        # C-level iterator chain (no Python frame per game): lazy and faster than a generator.
        off = self.offsets.tolist()
        slices = map(slice, off[:-1], off[1:])
        if self.data is not None:
            return zip(self.game_ids.tolist(), map(self.data.__getitem__, slices))
        mv = memoryview(self.buf)
        return zip(self.game_ids.tolist(), map(bytes, map(mv.__getitem__, slices)))

    def entries(self) -> list[tuple[int, bytes]]:
        return list(self)

    def payload(self, i: int) -> bytes:
        return self.buf[self.offsets[i]:self.offsets[i + 1]].tobytes()

    @property
    def headers(self) -> npt.NDArray[np.uint8]:
        """Per-game header byte: (version_id << 3) | (map_idx << 1) | gold_on_left (game_version.unpack_header)."""
        return self.buf[self.offsets[:-1]]

    @staticmethod
    def concat(parts: collections.abc.Sequence['GameTable']) -> 'GameTable':
        if len(parts) == 1:
            return parts[0]
        if not parts:
            return GameTable(np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.uint8))
        sizes = np.array([len(p.buf) for p in parts], dtype=np.int64)
        base = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        offs = [p.offsets[:-1] + b for p, b in zip(parts, base)] + [np.array([sizes.sum()])]
        return GameTable(np.concatenate([p.game_ids for p in parts]),
                         np.concatenate(offs).astype(np.int64),
                         np.concatenate([p.buf for p in parts]))

    @staticmethod
    def from_entries(entries: collections.abc.Iterable[tuple[int, bytes]]) -> 'GameTable':
        ids: list[int] = []
        lens: list[int] = []
        chunks: list[bytes] = []
        for g, d in entries:
            ids.append(g)
            lens.append(len(d))
            chunks.append(d)
        offsets = np.zeros(len(ids) + 1, np.int64)
        np.cumsum(lens, out=offsets[1:])
        return GameTable(np.array(ids, dtype=np.int64), offsets,
                         np.frombuffer(b''.join(chunks), dtype=np.uint8).copy())


# ---------------------------------------------------------------------------
# Events <-> v1 payload bytes (vectorized over many games)
# ---------------------------------------------------------------------------

@dataclass
class _Events:
    header: npt.NDArray[np.uint8]      # (G,)
    n_events: npt.NDArray[np.int64]    # (G,)
    op: npt.NDArray[np.uint8]          # (N,)
    ts: npt.NDArray[np.uint16]         # (N,)
    payload: npt.NDArray[np.uint32]    # (N,)


def _parse_payloads(t: GameTable) -> _Events:
    """Parse every game's v1 payload into flat event arrays.

    Steps all games in lockstep (one numpy pass per event index), so the cost
    is ~max events per game numpy passes over the still-active games.
    Raises ValueError on invalid opcodes or truncated games.
    """
    buf = t.buf
    G = len(t)
    start = t.offsets[:-1]
    end = t.offsets[1:]
    if np.any(end <= start):
        raise ValueError('empty game payload (no header byte)')
    header = buf[start]
    pad = np.concatenate([buf, np.zeros(3, np.uint8)])  # safe over-reads at the end

    def lockstep(out: _Events | None, ev_start: npt.NDArray[np.int64] | None) -> npt.NDArray[np.int64]:
        nev = np.zeros(G, np.int64)
        act = np.flatnonzero(start + 1 < end)
        p = start[act] + 1
        k = 0
        while len(act):
            b = pad[p].astype(np.int64)
            lng = b >> 7
            ts = np.where(lng == 1, ((b & 0x7F) << 8) | pad[p + 1], b)
            p = p + 1 + lng
            b0 = pad[p].astype(np.int64)
            op = b0 >> 4
            if np.any(op >= len(OPCODE_SIZES)):
                bad = act[np.flatnonzero(op >= len(OPCODE_SIZES))[0]]
                raise ValueError(f'invalid opcode in game {t.game_ids[bad]}')
            sz = _OPSZ[op].astype(np.int64)
            b1 = pad[p + 1].astype(np.int64)
            b2 = pad[p + 2].astype(np.int64)
            pl = np.where(sz == 1, b0 & 0xF,
                          np.where(sz == 2, ((b0 & 0xF) << 8) | b1, ((b0 & 0xF) << 16) | (b1 << 8) | b2))
            p = p + sz
            if np.any(p > end[act]):
                bad = act[np.flatnonzero(p > end[act])[0]]
                raise ValueError(f'truncated event in game {t.game_ids[bad]}')
            if out is not None:
                assert ev_start is not None
                e = ev_start[act] + k
                out.ts[e] = ts
                out.op[e] = op
                out.payload[e] = pl
            nev[act] += 1
            k += 1
            keep = p < end[act]
            act = act[keep]
            p = p[keep]
        return nev

    nev = lockstep(None, None)
    N = int(nev.sum())
    ev_start = np.zeros(G, np.int64)
    np.cumsum(nev[:-1], out=ev_start[1:])
    ev = _Events(header, nev, np.empty(N, np.uint8), np.empty(N, np.uint16), np.empty(N, np.uint32))
    lockstep(ev, ev_start)
    return ev


def _events_to_payloads(ev: _Events) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint8]]:
    """Inverse of _parse_payloads: (offsets (G+1,), buf) in v1 per-game layout."""
    G = len(ev.n_events)
    op, ts, pl = ev.op, ev.ts, ev.payload
    sz = _OPSZ[op]
    lng = (ts >= 128).astype(np.uint8)
    step = (sz + lng + 1).astype(np.int64)            # event byte length
    first = np.zeros(G, np.int64)
    np.cumsum(ev.n_events[:-1], out=first[1:])
    has = ev.n_events > 0
    game_len = np.ones(G, np.int64)
    if len(op):
        game_len[has] += np.add.reduceat(step, first[has])
    offsets = np.zeros(G + 1, np.int64)
    np.cumsum(game_len, out=offsets[1:])
    buf = np.empty(int(offsets[-1]), np.uint8)
    buf[offsets[:-1]] = ev.header
    if not len(op):
        return offsets, buf
    # event start = its game's offset + 1 (header) + bytes of earlier events in the game
    excl = np.cumsum(step) - step
    adj = offsets[:-1][has] + 1 - excl[first[has]]
    pos = excl + np.repeat(adj, ev.n_events[has])
    buf[pos] = np.where(lng == 1, 0x80 | (ts >> 8), ts).astype(np.uint8)
    li = np.flatnonzero(lng)
    buf[pos[li] + 1] = ts[li].astype(np.uint8)
    q = pos + 1 + lng
    buf[q] = ((op.astype(np.uint32) << 4) | ((pl >> ((sz.astype(np.uint32) - 1) * 8)) & 0xF)).astype(np.uint8)
    i2 = np.flatnonzero(sz >= 2)
    buf[q[i2] + 1] = (pl[i2] >> ((sz[i2].astype(np.uint32) - 2) * 8)).astype(np.uint8)
    i3 = np.flatnonzero(sz == 3)
    buf[q[i3] + 2] = pl[i3].astype(np.uint8)
    return offsets, buf


# ---------------------------------------------------------------------------
# Column transforms
# ---------------------------------------------------------------------------

def _planes(a: npt.NDArray, width: int) -> bytes:
    """Little-endian ints -> byte planes (all byte 0s, then all byte 1s, ...)."""
    v = np.ascontiguousarray(a.astype(f'<u{width}')).view(np.uint8).reshape(-1, width)
    return v.T.tobytes()


def _unplanes(b: bytes, width: int, n: int) -> npt.NDArray:
    if len(b) != n * width:
        raise ValueError('corrupt .kqg column (length mismatch)')
    v = np.frombuffer(b, dtype=np.uint8).reshape(width, n).T
    return np.ascontiguousarray(v).view(f'<u{width}').reshape(n)


def _snail_split(ev: _Events, order: npt.NDArray[np.int64],
                 bounds: npt.NDArray[np.int64]) -> tuple[npt.NDArray, npt.NDArray]:
    """Snail events (in file order) -> (x delta mod 2^16, low field)."""
    idx = order[bounds[_SNAIL_CLASS]:bounds[_SNAIL_CLASS + 1]]
    op = ev.op[idx]
    pl = ev.payload[idx]
    shift = np.where(op == 9, 8, 4).astype(np.uint32)
    x = (pl >> shift).astype(np.int64)
    low = (pl & ((np.uint32(1) << shift) - 1)).astype(np.uint8)
    game = _game_of_events(ev.n_events, idx)
    prev = np.concatenate([[0], x[:-1]])
    if len(x):
        prev[np.concatenate([[True], game[1:] != game[:-1]])] = 0
    return (x - prev) & 0xFFFF, low


def _snail_join(dx: npt.NDArray, low: npt.NDArray, op: npt.NDArray[np.uint8],
                game: npt.NDArray[np.int64]) -> npt.NDArray[np.uint32]:
    c = np.cumsum(dx.astype(np.int64))
    if len(c):
        seg_start = np.flatnonzero(np.concatenate([[True], game[1:] != game[:-1]]))
        base = (c[seg_start] - dx[seg_start])
        c -= np.repeat(base, np.diff(np.concatenate([seg_start, [len(c)]])))
    x = (c & 0xFFFF).astype(np.uint32)
    shift = np.where(op == 9, 8, 4).astype(np.uint32)
    return (x << shift) | low.astype(np.uint32)


def _game_of_events(n_events: npt.NDArray[np.int64], idx: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    ends = np.cumsum(n_events)
    return np.searchsorted(ends, idx, side='right')


def _class_order(op: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    cls = _OP_CLASS[op]
    order = np.argsort(cls, kind='stable')
    bounds = np.searchsorted(cls[order], np.arange(17), side='left')
    return cls, order, bounds


# ---------------------------------------------------------------------------
# v2 chunk encode / decode
# ---------------------------------------------------------------------------

def _encode_chunk(t: GameTable, level: int) -> tuple[bytes, int, int]:
    ev = _parse_payloads(t)
    offsets, buf = _events_to_payloads(ev)
    if not (np.array_equal(offsets - offsets[0], t.offsets - t.offsets[0])
            and np.array_equal(buf, t.buf[t.offsets[0]:t.offsets[-1]])):
        diff = np.flatnonzero(np.diff(offsets) != np.diff(t.offsets))
        gi = int(diff[0]) if len(diff) else -1
        raise ValueError(f'game payload does not round-trip through the columnar encoding '
                         f'(non-canonical bytes?) near game index {gi}')
    if np.any(ev.n_events > 0xFFFF):
        raise ValueError('game with more than 65535 events')
    _cls, order, bounds = _class_order(ev.op)
    cols: list[bytes] = [
        _planes(t.game_ids, 4),
        ev.header.tobytes(),
        _planes(ev.n_events, 2),
        ev.op.tobytes(),
        _planes(ev.ts, 2),
    ]
    for c in _CLASSES:
        if c == _SNAIL_CLASS:
            dx, low = _snail_split(ev, order, bounds)
            cols.append(_planes(dx, 2))
            snail_low = low.tobytes()
        else:
            v = ev.payload[order[bounds[c]:bounds[c + 1]]]
            cols.append(_planes(v, _CLASS_WIDTH[c]))
    cols.append(snail_low)
    assert len(cols) == _NCOLS
    compress = _zstd()[0]
    comp = [compress(c, level) if c else b'' for c in cols]
    out = b''.join(_COLLEN.pack(len(r), len(c)) for r, c in zip(cols, comp)) + b''.join(comp)
    return out, len(t), len(ev.op), len(buf)


def _decode_chunk(data: bytes | memoryview, n_games: int, n_events: int) -> GameTable:
    decompress = _zstd()[1]
    lens = [_COLLEN.unpack_from(data, i * _COLLEN.size) for i in range(_NCOLS)]
    pos = _NCOLS * _COLLEN.size
    cols: list[bytes] = []
    for raw_len, comp_len in lens:
        b = decompress(bytes(data[pos:pos + comp_len]), raw_len) if raw_len else b''
        if len(b) != raw_len:
            raise ValueError('corrupt .kqg chunk (column size mismatch)')
        cols.append(b)
        pos += comp_len
    G, N = n_games, n_events
    gid = _unplanes(cols[0], 4, G).astype(np.int64)
    header = np.frombuffer(cols[1], np.uint8)
    nev = _unplanes(cols[2], 2, G).astype(np.int64)
    op = np.frombuffer(cols[3], np.uint8)
    ts = _unplanes(cols[4], 2, N)
    if len(header) != G or len(op) != N or int(nev.sum()) != N:
        raise ValueError('corrupt .kqg chunk (count mismatch)')
    if np.any(op >= len(OPCODE_SIZES)):
        raise ValueError('corrupt .kqg chunk (invalid opcode)')
    _cls, order, bounds = _class_order(op)
    pl_sorted = np.empty(N, np.uint32)
    for j, c in enumerate(_CLASSES):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        if c == _SNAIL_CLASS:
            idx = order[lo:hi]
            dx = _unplanes(cols[5 + j], 2, hi - lo)
            low = np.frombuffer(cols[-1], np.uint8)
            if len(low) != hi - lo:
                raise ValueError('corrupt .kqg chunk (snail column)')
            pl_sorted[lo:hi] = _snail_join(dx, low, op[idx], _game_of_events(nev, idx))
        else:
            pl_sorted[lo:hi] = _unplanes(cols[5 + j], _CLASS_WIDTH[c], hi - lo)
    pl = np.empty(N, np.uint32)
    pl[order] = pl_sorted
    offsets, buf = _events_to_payloads(_Events(header, nev, op, ts, pl))
    return GameTable(gid, offsets, buf)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def file_version(path: str) -> int:
    """2 for a .kqg (v2) file, 1 otherwise (legacy, validated when read)."""
    with open(resolve_path(path), 'rb') as f:
        head = f.read(len(MAGIC) + 2)
    if head[:len(MAGIC)] == MAGIC:
        (ver,) = struct.unpack('<H', head[len(MAGIC):])
        return ver
    return 1


def _read_v2_directory(mv: memoryview, path: str) -> list[tuple[int, int, int, int, int]]:
    """[(start, end, n_games, n_events, payload_bytes)] per chunk."""
    magic, ver, _flags, n_chunks, n_games, n_events = _HDR.unpack_from(mv, 0)
    if ver != VERSION:
        raise ValueError(f'{path}: unsupported packed-games version {ver} (this code reads v1 and v{VERSION})')
    chunks = [_DIR.unpack_from(mv, _HDR.size + i * _DIR.size) for i in range(n_chunks)]
    ends = [c[0] for c in chunks[1:]] + [len(mv)]
    if (sum(c[1] for c in chunks) != n_games or sum(c[2] for c in chunks) != n_events
            or any(not c[0] <= e <= len(mv) for c, e in zip(chunks, ends))):
        raise ValueError(f'{path}: corrupt .kqg directory')
    return [(off, end, g, e, nb) for (off, g, e, nb), end in zip(chunks, ends)]


def _iter_v1_tables(path: str) -> collections.abc.Iterator[GameTable]:
    data = np.fromfile(path, dtype=np.uint8)
    mv = memoryview(data)
    if len(data) < 4:
        raise ValueError(f'{path}: too short for a packed games file')
    (n,) = _V1_HEADER.unpack_from(mv, 0)
    pos = 4
    ids = np.empty(n, np.int64)
    starts = np.empty(n, np.int64)
    lens = np.empty(n, np.int64)
    unpack = _V1_ENTRY.unpack_from
    for i in range(n):
        if pos + 6 > len(data):
            raise ValueError(f'{path}: truncated v1 file (game {i} of {n})')
        g, ln = unpack(mv, pos)
        ids[i] = g
        starts[i] = pos + 6
        lens[i] = ln
        pos += 6 + ln
    if pos != len(data):
        raise ValueError(f'{path}: not a valid v1 packed games file '
                         f'({n} games parse to {pos} bytes, file has {len(data)})')
    # gather payloads into one contiguous buffer
    keep = np.ones(len(data), bool)
    keep[:4] = False
    hdr_pos = starts - 6
    for k in range(6):
        keep[hdr_pos + k] = False
    offsets = np.zeros(n + 1, np.int64)
    np.cumsum(lens, out=offsets[1:])
    yield GameTable(ids, offsets, data[keep])


# ---------------------------------------------------------------------------
# Native (Rust) decoder: kq-rs/kqg built as libkqg.so
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
_NATIVE: ctypes.CDLL | None | bool = None


def _native() -> ctypes.CDLL | None:
    """The kqg shared library if built (``cargo build --release --workspace`` in
    kq-rs) and of the same format version; None otherwise. KQG_LIB overrides the
    path; KQG_NO_NATIVE=1 forces the numpy decoder."""
    global _NATIVE
    if _NATIVE is None:
        _NATIVE = False
        if not os.environ.get('KQG_NO_NATIVE'):
            names = ('libkqg.so', 'libkqg.dylib', 'kqg.dll')
            cands = [os.environ.get('KQG_LIB')] + [os.path.join(_HERE, 'kq-rs', 'target', 'release', n) for n in names]
            for c in cands:
                if not c or not os.path.exists(c):
                    continue
                try:
                    lib = ctypes.CDLL(c)
                    lib.kqg_format_version.restype = ctypes.c_uint32
                    if lib.kqg_format_version() != VERSION:
                        continue
                    lib.kqg_info.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                             ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
                    lib.kqg_info.restype = ctypes.c_int32
                    lib.kqg_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
                    lib.kqg_decode.restype = ctypes.c_int32
                    lib.kqg_decode_chunk.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
                                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                     ctypes.c_uint64]
                    lib.kqg_decode_chunk.restype = ctypes.c_int32
                except (OSError, AttributeError):
                    continue
                _NATIVE = lib
                break
    return _NATIVE or None


def decoder_backend() -> str:
    """'native' if the Rust decoder is available, else 'numpy'."""
    return 'native' if _native() is not None else 'numpy'


def _map_file(path: str) -> npt.NDArray[np.uint8]:  # noqa: D401
    """Read-only uint8 view of a memory-mapped file (no upfront copy)."""
    with open(path, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return np.frombuffer(mm, dtype=np.uint8)


def _load_native(lib: ctypes.CDLL, data: npt.NDArray[np.uint8], path: str, threads: int | None) -> GameTable:
    ng, nb = ctypes.c_uint64(), ctypes.c_uint64()
    if lib.kqg_info(data.ctypes.data, len(data), ctypes.byref(ng), ctypes.byref(nb)) != 0:
        _read_v2_directory(memoryview(data), path)  # raises with a specific message
        raise ValueError(f'{path}: corrupt .kqg file')
    if ng.value == 0:
        return GameTable(np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.uint8))
    ids = np.empty(ng.value, np.int64)
    offsets = np.empty(ng.value + 1, np.int64)
    out, ptr = _writable_bytes(nb.value)
    rc = lib.kqg_decode(data.ctypes.data, len(data), ids.ctypes.data, offsets.ctypes.data, ptr, nb.value, threads or 0)
    if rc != 0:
        raise ValueError(f'{path}: corrupt .kqg file (native decoder error {rc})')
    blob = bytes(out)
    return GameTable(ids, offsets, np.frombuffer(blob, np.uint8), blob)


_new_bytes = ctypes.pythonapi.PyBytes_FromStringAndSize
_new_bytes.restype = ctypes.py_object
_new_bytes.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]


def _writable_bytes(n: int) -> tuple[bytes | bytearray, int | None]:
    """A fresh, unshared buffer for the native decoder to fill, and its address.

    For n >= 2 this is a new bytes object filled in place before anything else
    sees it (the documented PyBytes_FromStringAndSize(NULL, n) idiom), so games
    can later be sliced straight out of it.  Sizes 0/1 may be cached singletons,
    so they get a bytearray (copied to bytes by the caller).
    """
    if n < 2:
        out = bytearray(n)
        return out, (ctypes.addressof(ctypes.c_char.from_buffer(out)) if n else None)
    out = _new_bytes(None, n)
    return out, ctypes.cast(ctypes.c_char_p(out), ctypes.c_void_p).value


def _decode_chunk_native(lib: ctypes.CDLL, data: npt.NDArray[np.uint8], path: str, index: int,
                         n_games: int, n_bytes: int) -> GameTable:
    ids = np.empty(n_games, np.int64)
    offsets = np.empty(n_games + 1, np.int64)
    out, ptr = _writable_bytes(n_bytes)
    rc = lib.kqg_decode_chunk(data.ctypes.data, len(data), index, ids.ctypes.data, offsets.ctypes.data, ptr, n_bytes)
    if rc != 0:
        raise ValueError(f'{path}: corrupt .kqg chunk {index} (native decoder error {rc})')
    blob = bytes(out)
    return GameTable(ids, offsets, np.frombuffer(blob, np.uint8), blob)


def _decode_chunk_numpy(data: npt.NDArray[np.uint8], path: str, start: int, end: int, n_games: int, n_events: int) -> GameTable:
    return _decode_chunk(memoryview(data)[start:end], n_games, n_events)


def iter_tables(path: str, threads: int | None = None,
                backend: str = 'auto') -> collections.abc.Iterator[GameTable]:
    """Yield the file's games as GameTables: one for a v1 file, one per chunk
    for v2.  v2 chunks are decoded on worker threads (native: Rust via ctypes,
    which releases the GIL; else numpy) a few chunks ahead of the consumer, so
    decoding overlaps with whatever the caller does and early exit stays cheap.
    """
    if backend not in ('auto', 'native', 'numpy'):
        raise ValueError(f'unknown backend {backend!r}')
    path = resolve_path(path)
    if file_version(path) == 1:
        yield from _iter_v1_tables(path)
        return
    data = _map_file(path)
    chunks = _read_v2_directory(memoryview(data), path)
    lib = _native() if backend != 'numpy' else None
    if backend == 'native' and lib is None:
        raise RuntimeError('native kqg decoder not built (cargo build --release --workspace in kq-rs)')
    if lib is not None:
        jobs = [(_decode_chunk_native, lib, data, path, i, g, nb) for i, (_s, _e, g, _n, nb) in enumerate(chunks)]
    else:
        jobs = [(_decode_chunk_numpy, data, path, s0, e0, g, n) for s0, e0, g, n, _nb in chunks]
    nt = threads or _n_threads()
    if nt <= 1 or len(jobs) <= 1:
        for fn, *args in jobs:
            yield fn(*args)
        return
    with ThreadPoolExecutor(nt) as ex:
        pending: collections.deque = collections.deque()
        it = iter(jobs)
        for fn, *args in itertools.islice(it, nt):
            pending.append(ex.submit(fn, *args))
        while pending:
            t = pending.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(ex.submit(nxt[0], *nxt[1:]))
            yield t


def load_games(path: str, threads: int | None = None, backend: str = 'auto') -> GameTable:
    """Load a whole packed games file (v1 or v2) as one GameTable (flat arrays)."""
    path = resolve_path(path)
    if backend != 'numpy' and file_version(path) == VERSION:
        lib = _native()
        if lib is not None:
            return _load_native(lib, _map_file(path), path, threads)
        if backend == 'native':
            raise RuntimeError('native kqg decoder not built (cargo build --release --workspace in kq-rs)')
    return GameTable.concat(list(iter_tables(path, threads, backend)))


def read_packed_games(path: str) -> collections.abc.Iterator[tuple[int, bytes]]:
    """Iterate (game_id, payload bytes) over every game in a v1 or v2 packed file."""
    return itertools.chain.from_iterable(iter_tables(path))


def read_game_ids(path: str) -> npt.NDArray[np.int64]:
    """Game ids in file order (v2: only the id columns are decompressed)."""
    path = resolve_path(path)
    if file_version(path) == 1:
        return load_games(path).game_ids
    mv = memoryview(_map_file(path))
    decompress = _zstd()[1]
    out = []
    for off, _end, g, _e, _nb in _read_v2_directory(mv, path):
        raw_len, comp_len = _COLLEN.unpack_from(mv, off)
        p = off + _NCOLS * _COLLEN.size
        out.append(_unplanes(decompress(bytes(mv[p:p + comp_len]), raw_len), 4, g).astype(np.int64))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def write_packed_games(entries: collections.abc.Iterable[tuple[int, bytes]], path: str,
                       level: int = ZSTD_LEVEL, chunk_games: int = CHUNK_GAMES,
                       threads: int | None = None) -> None:
    """Write (game_id, payload) pairs as a v2 (.kqg) file.

    Games with payloads over 65535 bytes are skipped with a warning (as the v1
    writer did), so both formats hold the same games.
    """
    skipped: list[int] = []

    def kept() -> collections.abc.Iterator[tuple[int, bytes]]:
        for g, d in entries:
            if len(d) > MAX_GAME_BYTES:
                skipped.append(g)
                continue
            if not 0 <= g <= 0xFFFFFFFF:
                raise ValueError(f'game id {g} does not fit in uint32')
            yield g, d

    table = GameTable.from_entries(kept())
    parts = [GameTable(table.game_ids[a:b], table.offsets[a:b + 1], table.buf)
             for a, b in ((i, min(i + chunk_games, len(table))) for i in range(0, len(table), chunk_games))]
    nt = threads or _n_threads()
    with ThreadPoolExecutor(nt) as ex:
        encoded = list(ex.map(lambda p: _encode_chunk(_rebase(p), level), parts))
    n_games = sum(c[1] for c in encoded)
    n_events = sum(c[2] for c in encoded)
    pos = _HDR.size + _DIR.size * len(encoded)
    directory = b''
    for blob, g, e, nb in encoded:
        directory += _DIR.pack(pos, g, e, nb)
        pos += len(blob)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(_HDR.pack(MAGIC, VERSION, 0, len(encoded), n_games, n_events))
        f.write(directory)
        for blob, *_ in encoded:
            f.write(blob)
    os.replace(tmp, path)
    if skipped:
        print(f'  Warning: {len(skipped)} games skipped (payload > {MAX_GAME_BYTES} bytes): '
              f'{skipped}', file=sys.stderr)


def _rebase(t: GameTable) -> GameTable:
    a, b = int(t.offsets[0]), int(t.offsets[-1])
    return GameTable(t.game_ids, t.offsets - a, t.buf[a:b])


def write_packed_games_v1(entries: collections.abc.Iterable[tuple[int, bytes]], path: str) -> None:
    """Legacy v1 writer, kept for tests and for tools that still need .bin."""
    skipped_ids: list[int] = []
    with open(path, 'wb') as f:
        f.write(_V1_HEADER.pack(0))
        written = 0
        for game_id, data in entries:
            if len(data) > MAX_GAME_BYTES:
                skipped_ids.append(game_id)
                continue
            f.write(_V1_ENTRY.pack(game_id, len(data)))
            f.write(data)
            written += 1
        f.seek(0)
        f.write(_V1_HEADER.pack(written))
    if skipped_ids:
        print(f'  Warning: {len(skipped_ids)} games skipped (payload > {MAX_GAME_BYTES} bytes): '
              f'{skipped_ids}', file=sys.stderr)


def resolve_path(path: str) -> str:
    """The file to read for ``path``: itself if it exists, else (for a ``.kqg``
    path) its legacy ``.bin`` sibling, so caches written before v2 keep working.
    The format is still checked by magic when the file is read."""
    if not os.path.exists(path) and path.endswith(V2_SUFFIX):
        legacy = path[:-len(V2_SUFFIX)] + '.bin'
        if os.path.exists(legacy):
            return legacy
    return path


def main(argv: list[str] | None = None) -> None:
    """python packed_games.py convert IN.bin [OUT.kqg] | info FILE"""
    import argparse
    import time
    ap = argparse.ArgumentParser(description=main.__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('convert', help='re-encode a packed file (v1 or v2) as v2')
    c.add_argument('src')
    c.add_argument('dst', nargs='?')
    i = sub.add_parser('info', help='print format, games, events, size')
    i.add_argument('path')
    args = ap.parse_args(argv)
    if args.cmd == 'convert':
        dst = args.dst or (args.src[:-4] if args.src.endswith('.bin') else args.src) + V2_SUFFIX
        t0 = time.perf_counter()
        table = load_games(args.src)
        write_packed_games(table, dst)
        back = load_games(dst)
        if not (np.array_equal(back.game_ids, table.game_ids) and np.array_equal(back.offsets, table.offsets)
                and np.array_equal(back.buf, table.buf)):
            os.remove(dst)
            raise SystemExit(f'round-trip mismatch for {args.src}; {dst} removed')
        print(f'{args.src} ({os.path.getsize(args.src):,} B) -> {dst} ({os.path.getsize(dst):,} B), '
              f'{len(table):,} games, verified, {time.perf_counter() - t0:.1f}s')
    else:
        v = file_version(args.path)
        t = load_games(args.path)
        n_ev = int(_parse_payloads(t).op.size) if len(t) else 0
        print(f'{args.path}: v{v}, {len(t):,} games, {n_ev:,} events, {os.path.getsize(args.path):,} bytes')


if __name__ == '__main__':
    main()
