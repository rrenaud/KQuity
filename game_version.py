"""Game version ids: the version string from `mapstart`/`gamestart` packed into the per-game header.

The first byte of every encoded game is the header:

    bit 0      gold_on_left
    bits 1-2   map_idx          (event_codec.MAP_NAMES)
    bits 3-7   version id       (0 = unknown / encoded before versions existed)

Ids index `game_versions.json` (append-only; Rust twin: kq-rs/src/game_version.rs).  The version
matters because some game constants changed between versions, e.g. Dusk has 60 berries from
20.11 on and 66 before (`total_berries`).  Always go through this module; never mask the
header yourself.
"""
from __future__ import annotations

import json
import os
import re

MAX_VERSION_ID = 31
UNKNOWN_VERSION = 0

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'game_versions.json')) as _f:
    _CFG = json.load(_f)

VERSIONS: tuple[str, ...] = tuple(_CFG['versions'])
FAMINE_RESPAWN_S: float = float(_CFG['famine_respawn_seconds'])
assert len(VERSIONS) <= MAX_VERSION_ID, 'game_versions.json: more versions than the header has bits for'

_NUM = re.compile(r'^\d+(\.\d+)*$')


def _key(s: str) -> tuple[int, ...] | None:
    """Numeric sort key of a normalized version string, None if it is not dotted numbers."""
    return tuple(int(p) for p in s.split('.')) if _NUM.match(s) else None


def normalize_version(raw: str) -> str:
    """'"17.28 (BETA)"' -> '17.28'; '', 'VERSION UNKNOWN' and other junk pass through unchanged."""
    s = raw.strip().strip('"').strip()
    if s.endswith('(BETA)'):
        s = s[:-len('(BETA)')].strip()
    return s


_KEYS: list[tuple[tuple[int, ...], int]] = sorted(
    (_key(v), i + 1) for i, v in enumerate(VERSIONS))  # type: ignore[misc]
_ID_CACHE: dict[str, int] = {}


def version_id(raw: str) -> int:
    """Id for a raw version string: exact match, else the greatest listed version <= it, else 0."""
    vid = _ID_CACHE.get(raw)
    if vid is None:
        k = _key(normalize_version(raw))
        vid = UNKNOWN_VERSION
        if k is not None:
            for kk, i in _KEYS:
                if kk <= k:
                    vid = i
                else:
                    break
        _ID_CACHE[raw] = vid
    return vid


def version_name(vid: int) -> str | None:
    """Listed version for an id; None for 0 (unknown) or an id not in the table."""
    return VERSIONS[vid - 1] if 1 <= vid <= len(VERSIONS) else None


def total_berries(map_name: str, vid: int, default: int) -> int:
    """Berries on the map at game start: the per-version rule if one applies, else `default`
    (map_structure_info.json).  Id 0 (unknown) keeps the default."""
    name = version_name(vid)
    if name is not None:
        k = _key(name)
        assert k is not None
        for rule in _CFG['total_berries'].get(map_name, []):
            if k >= _key(rule['min_version']):  # type: ignore[operator]
                default = rule['total']
    return default


def pack_header(map_idx: int, gold_on_left: bool, vid: int) -> int:
    assert 0 <= map_idx < 4 and 0 <= vid <= MAX_VERSION_ID
    return (vid << 3) | (map_idx << 1) | int(gold_on_left)


def unpack_header(header: int) -> tuple[int, bool, int]:
    """(map_idx, gold_on_left, version_id)."""
    return (header >> 1) & 0x3, bool(header & 1), header >> 3
