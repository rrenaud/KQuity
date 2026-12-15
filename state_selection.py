"""Game-state selection for win-probability training data.

The default pipeline keeps each event's state (after 5 s) with a fixed
probability, so a game's share of the training set grows with its event
count: long games and bursts of events (gate-tag trades, kill trades) are
over-represented. This module holds alternative selectors, all of which run
on the full per-event state matrix of a chunk of games (rows contiguous per
game, as ``materialize_entries`` and ``fast_materialize`` produce them):

- ``select_bernoulli``      (A) the current scheme: keep each state w.p. p.
- ``select_per_game``       (B) k states per game, evenly spaced by event index;
                            with ``alpha`` > 0 (Bp), about c * n_g**alpha states.
- ``select_time_grid``      (C) the state in force every dt seconds.
  ``per_game_weights``      (D) applied to C: every game gets equal total weight
                            (or, with ``alpha``, total weight proportional to n_g**alpha).
- ``select_novelty``        (E, E') keep a state only if a trial model sees it as
  different from each of the last ``window`` kept states of the same game.

Novelty distances come from a trained LightGBM "trial" model. For each tree a
table ``D[t, a, b]`` gives the distance between leaves a and b, so the distance
between two states is ``sum_t D[t, leaf_t(s), leaf_t(s')]``
(see ``build_distance_tables``):

- ``leaf``  (E)   |value(a) - value(b)|: L1 distance of the trees' additive
                  contributions.
- ``frac``        1 if a != b: number of trees whose leaves differ (the "c% of
                  trees disagree" rule).
- ``gain``  (E')  split gain of the node where the two root-to-leaf paths part.
                  Paths that split at the root of an important tree are far
                  apart; paths that part just above the leaves are close.
- ``value`` (E')  |value(child_a) - value(child_b)| at the node where the paths
                  part: the gap between the two subtrees' mean outputs, which
                  is less noisy than the leaf values themselves.
- ``edges`` (E')  number of edges between the two leaves in the tree (how many
                  split decisions differ), unweighted.

Comparing against a window of recent kept states, not just the last one, is
what stops an A -> B -> A oscillation (a gate traded back and forth) from
being kept at every flip.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    import numba
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    _HAVE_NUMBA = False

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

DISTANCE_KINDS = ('leaf', 'frac', 'gain', 'value', 'edges')


# --- Game boundaries and weights ---

def game_starts(game_ids: npt.NDArray[np.int64]) -> IntArray:
    """Start offsets of each game's rows, plus a final offset len(game_ids).

    Rows must be contiguous per game.
    """
    n = len(game_ids)
    if n == 0:
        return np.zeros(1, dtype=np.int64)
    change = np.flatnonzero(game_ids[1:] != game_ids[:-1]) + 1
    return np.concatenate([[0], change, [n]]).astype(np.int64)


def per_game_weights(game_ids: npt.NDArray[np.int64],
                     base: FloatArray | None = None,
                     sizes: npt.NDArray[np.floating[Any]] | None = None,
                     alpha: float = 0.0) -> FloatArray:
    """Rescale ``base`` weights (default 1) so each game's total is fixed.

    With ``alpha`` = 0 every game gets the same total. Otherwise each game's
    total is proportional to n_g**alpha, where ``sizes`` gives n_g for every
    row (the size of the row's game, e.g. its full event count, which after
    a selection differs from the number of rows kept). alpha = 1 with sizes =
    event counts restores the length-proportional share of the current scheme.
    The result has mean 1 over all rows.
    """
    n = len(game_ids)
    w = np.ones(n) if base is None else base.astype(np.float64).copy()
    _, inverse = np.unique(game_ids, return_inverse=True)
    totals = np.bincount(inverse, weights=w)
    w = w / totals[inverse]
    if alpha != 0.0:
        if sizes is None:
            raise ValueError('alpha != 0 needs per-row game sizes')
        w = w * np.power(sizes.astype(np.float64), alpha)
    return w * (n / w.sum()) if n else w


def time_gap_weights(game_ids: npt.NDArray[np.int64],
                     timestamps: npt.NDArray[np.floating[Any]],
                     cap: float = 10.0) -> FloatArray:
    """Seconds each state is in force (until the next state of its game).

    Weighting by this samples states uniformly in game time. The last state
    of each game gets weight 0; gaps are capped at ``cap`` seconds.
    """
    ts = timestamps.astype(np.float64)
    gap = np.zeros(len(ts))
    if len(ts) > 1:
        same = game_ids[1:] == game_ids[:-1]
        gap[:-1] = np.where(same, np.clip(ts[1:] - ts[:-1], 0.0, cap), 0.0)
    return gap


# --- Selectors (A-D) ---
# Each returns (row indices, weights) for one chunk.

def select_bernoulli(n: int, p: float,
                     rng: np.random.Generator) -> tuple[IntArray, FloatArray]:
    """(A) Keep each state independently with probability p."""
    idx = np.flatnonzero(rng.random(n) < p)
    return idx, np.ones(len(idx))


def select_per_game(starts: IntArray, k: float, rng: np.random.Generator,
                    alpha: float = 0.0) -> tuple[IntArray, FloatArray]:
    """(B, Bp) About k * n_g**alpha states per game, evenly spaced by event index.

    n_g is the game's state count. alpha = 0 (B) keeps about k per game
    whatever its length; alpha = 1 keeps a fixed fraction k of every game,
    like the current scheme but evenly spaced. A fractional target rounds up
    or down at random per game; a game with fewer states than its target
    keeps all of them.
    """
    out: list[IntArray] = []
    lengths = np.diff(starts)
    for g, n_g in enumerate(lengths):
        if n_g == 0:
            continue
        target = k if alpha == 0.0 else k * float(n_g) ** alpha
        t_floor = int(np.floor(target))
        k_g = t_floor + int(rng.random() < target - t_floor)
        if k_g <= 0:
            continue
        if k_g >= n_g:
            out.append(np.arange(starts[g], starts[g + 1], dtype=np.int64))
            continue
        step = n_g / k_g
        pos = (rng.random() * step + step * np.arange(k_g)).astype(np.int64)
        out.append(starts[g] + np.minimum(pos, n_g - 1))
    idx = np.concatenate(out) if out else np.zeros(0, dtype=np.int64)
    return idx, np.ones(len(idx))


def select_time_grid(starts: IntArray,
                     timestamps: npt.NDArray[np.floating[Any]],
                     dt: float,
                     rng: np.random.Generator) -> tuple[IntArray, FloatArray]:
    """(C) The state in force at each point of a dt-second grid (random phase).

    A state that covers several grid points is kept once, with weight equal
    to the number of points it covers, so the weighted set is uniform in time.
    """
    ts = timestamps.astype(np.float64)
    idx_out: list[IntArray] = []
    w_out: list[FloatArray] = []
    for g in range(len(starts) - 1):
        s, e = int(starts[g]), int(starts[g + 1])
        if e <= s:
            continue
        t_g = ts[s:e]
        first = t_g[0] + rng.random() * dt
        if first > t_g[-1]:
            continue
        grid = np.arange(first, t_g[-1] + 1e-9, dt)
        pos = np.searchsorted(t_g, grid, side='right') - 1
        uniq, counts = np.unique(pos, return_counts=True)
        idx_out.append(s + uniq.astype(np.int64))
        w_out.append(counts.astype(np.float64))
    if not idx_out:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    return np.concatenate(idx_out), np.concatenate(w_out)


# --- Novelty selection (E, E') ---

def _walk(node: dict[str, Any], path: list[tuple[dict[str, Any], int]],
          leaves: dict[int, list[tuple[dict[str, Any], int]]]) -> None:
    """Record, for each leaf, its root-to-leaf path as (node, branch) pairs.

    The leaf itself is appended last with branch -1.
    """
    if 'leaf_index' in node:
        leaves[int(node['leaf_index'])] = path + [(node, -1)]
        return
    _walk(node['left_child'], path + [(node, 0)], leaves)
    _walk(node['right_child'], path + [(node, 1)], leaves)


def _node_value(node: dict[str, Any]) -> float:
    return float(node['leaf_value'] if 'leaf_index' in node else node['internal_value'])


def build_distance_tables(model_dump: dict[str, Any], kind: str,
                          num_trees: int | None = None) -> npt.NDArray[np.float32]:
    """Per-tree leaf-pair distance tables, shape (T, L, L), L = max leaves.

    Args:
        model_dump: ``booster.dump_model()``.
        kind: one of DISTANCE_KINDS (see module docstring).
        num_trees: use only the first num_trees trees.
    """
    if kind not in DISTANCE_KINDS:
        raise ValueError(f'unknown distance kind {kind!r}')
    trees = model_dump['tree_info']
    if num_trees is not None:
        trees = trees[:num_trees]
    max_leaves = max(int(t['num_leaves']) for t in trees)
    table = np.zeros((len(trees), max_leaves, max_leaves), dtype=np.float32)
    for t, info in enumerate(trees):
        root = info['tree_structure']
        if 'leaf_index' in root:  # a single-leaf tree: every state agrees
            continue
        paths: dict[int, list[tuple[dict[str, Any], int]]] = {}
        _walk(root, [], paths)
        ids = sorted(paths)
        for i, a in enumerate(ids):
            pa = paths[a]
            for b in ids[i + 1:]:
                pb = paths[b]
                d = 0  # first position where the branches differ
                while pa[d][1] == pb[d][1]:
                    d += 1
                lca = pa[d][0]
                if kind == 'leaf':
                    v = abs(_node_value(pa[-1][0]) - _node_value(pb[-1][0]))
                elif kind == 'frac':
                    v = 1.0
                elif kind == 'gain':
                    v = float(lca['split_gain'])
                elif kind == 'value':
                    v = abs(_node_value(pa[d + 1][0]) - _node_value(pb[d + 1][0]))
                else:  # edges
                    v = float((len(pa) - 1 - d) + (len(pb) - 1 - d))
                table[t, a, b] = table[t, b, a] = v
    return table


def _novelty_python(leaves: npt.NDArray[np.integer[Any]], starts: IntArray,
                    table: npt.NDArray[np.float32], tau: float, window: int,
                    floor_u: FloatArray, floor_p: float) -> BoolArray:
    n, n_trees = leaves.shape
    keep = np.zeros(n, dtype=np.bool_)
    buf = np.zeros(max(window, 1), dtype=np.int64)
    for g in range(len(starts) - 1):
        count = 0
        head = 0
        for i in range(int(starts[g]), int(starts[g + 1])):
            novel = floor_u[i] < floor_p
            if not novel:
                novel = True
                for j in range(min(count, window)):
                    k = buf[j]
                    d = 0.0
                    for t in range(n_trees):
                        d += table[t, leaves[i, t], leaves[k, t]]
                        if d > tau:
                            break
                    if d <= tau:
                        novel = False
                        break
            if novel:
                keep[i] = True
                if window > 0:
                    buf[head] = i
                    head = (head + 1) % window
                    count += 1
    return keep


if _HAVE_NUMBA:
    _novelty_kernel: Callable[..., BoolArray] = numba.njit(cache=True)(_novelty_python)
else:  # pragma: no cover
    _novelty_kernel = _novelty_python


def select_novelty(leaves: npt.NDArray[np.integer[Any]], starts: IntArray,
                   table: npt.NDArray[np.float32], tau: float, window: int,
                   rng: np.random.Generator,
                   floor_p: float = 0.0) -> tuple[IntArray, FloatArray]:
    """(E, E') Keep a state only if it is novel to the trial model.

    A state is novel when its distance to each of the last ``window`` kept
    states of its game exceeds ``tau`` (the first state of a game is always
    novel). Independently, each state is kept with probability ``floor_p``, so
    regions the trial model cannot tell apart are never dropped entirely.

    Args:
        leaves: (N, T) leaf indices from ``booster.predict(X, pred_leaf=True)``.
        starts: game_starts() of the chunk.
        table: build_distance_tables() output for the same T trees.
    """
    floor_u = rng.random(len(leaves))
    keep = _novelty_kernel(np.ascontiguousarray(leaves), starts, table,
                           float(tau), int(window), floor_u, float(floor_p))
    idx = np.flatnonzero(keep)
    return idx, np.ones(len(idx))


def novelty_distance_bound(table: npt.NDArray[np.float32]) -> float:
    """Largest possible distance between two states (sum of per-tree maxima)."""
    return float(table.reshape(len(table), -1).max(axis=1).sum())


# --- Budget matching ---

def bisect_param(count_fn: Callable[[float], int], target: int, lo: float,
                 hi: float, increasing: bool, iters: int = 30) -> float:
    """Find x in [lo, hi] with count_fn(x) closest to target.

    ``increasing`` says whether count_fn grows with x. Returns the best x seen.
    """
    best_x, best_err = lo, abs(count_fn(lo) - target)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c = count_fn(mid)
        err = abs(c - target)
        if err < best_err:
            best_x, best_err = mid, err
        if err == 0:
            break
        if (c < target) == increasing:
            lo = mid
        else:
            hi = mid
    return best_x
