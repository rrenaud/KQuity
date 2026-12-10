//! Compact binary game codec, byte-compatible with event_codec.py.
//!
//! Game payload: [header=(map_idx<<1)|gold_on_left] then per event
//! [ts delta in centiseconds: 1 or 2 bytes][opcode<<4 | payload: 1-3 bytes].
//! Packed file: [u32 num_games] then per game [u32 game_id][u16 len][payload].

use crate::events::{game_header, py_int, split_vals, EType, RawEvent};
use crate::maps::{map_index, maps, MaidenType};
use crate::pyrand::PyRandom;
use crate::state::*;
use crate::Materialized;
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use std::io::{Read, Write};

pub const OP_GAMESTART: u8 = 0;
pub const OP_MAPSTART: u8 = 1;
pub const OP_SPAWN: u8 = 2;
pub const OP_CARRY_FOOD: u8 = 3;
pub const OP_BERRY_DEPOSIT: u8 = 4;
pub const OP_BERRY_KICK_IN: u8 = 5;
pub const OP_BLESS_MAIDEN: u8 = 6;
pub const OP_USE_MAIDEN: u8 = 7;
pub const OP_GET_ON_SNAIL: u8 = 8;
pub const OP_SNAIL_EAT: u8 = 9;
pub const OP_GET_OFF_SNAIL: u8 = 10;
pub const OP_SNAIL_ESCAPE: u8 = 11;
pub const OP_PLAYER_KILL: u8 = 12;
pub const OP_VICTORY: u8 = 13;
const OPCODE_SIZES: [usize; 14] = [1, 1, 2, 1, 2, 2, 1, 2, 3, 3, 3, 3, 2, 1];

fn opcode_of(t: EType) -> Option<u8> {
    Some(match t {
        EType::GameStart => OP_GAMESTART,
        EType::MapStart => OP_MAPSTART,
        EType::Spawn => OP_SPAWN,
        EType::CarryFood => OP_CARRY_FOOD,
        EType::BerryDeposit => OP_BERRY_DEPOSIT,
        EType::BerryKickIn => OP_BERRY_KICK_IN,
        EType::BlessMaiden => OP_BLESS_MAIDEN,
        EType::UseMaiden => OP_USE_MAIDEN,
        EType::GetOnSnail => OP_GET_ON_SNAIL,
        EType::SnailEat => OP_SNAIL_EAT,
        EType::GetOffSnail => OP_GET_OFF_SNAIL,
        EType::SnailEscape => OP_SNAIL_ESCAPE,
        EType::PlayerKill => OP_PLAYER_KILL,
        EType::Victory => OP_VICTORY,
        EType::Other => return None,
    })
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// Encode one game (event_codec.encode_game). None = rejected.
pub fn encode_game(raw: &[RawEvent]) -> Option<Vec<u8>> {
    let mut events: Vec<&RawEvent> = raw.iter().collect();
    events.sort_by_key(|e| e.ts_us);
    let (gs, map_name, gol) = game_header(&events)?;
    let map_idx = map_index(&map_name)?;
    let info = maps().get(map_idx, gol);
    encode_events(&events, gs, map_idx as i64, gol, info).ok().flatten()
}

fn encode_events(
    events: &[&RawEvent],
    gs_us: i64,
    map_idx: i64,
    gol: bool,
    info: &crate::maps::MapInfo,
) -> Result<Option<Vec<u8>>> {
    let hdr = ((map_idx << 1) | gol as i64) as u8;
    let mut buf = vec![hdr];
    let mut last_cs: i64 = 0;
    let b = |x: i64| -> u8 { (x & 0xFF) as u8 };
    for e in events {
        let Some(op) = opcode_of(e.etype) else { continue };
        let op = op as i64;
        let rel_ts = crate::ts::delta_seconds(e.ts_us, gs_us);
        let cs = ((rel_ts * 100.0).round_ties_even() as i64).max(0);
        let delta = (cs - last_cs).max(0);
        last_cs = cs;
        if delta > 6000 {
            return Ok(None);
        }
        if delta < 128 {
            buf.push(delta as u8);
        } else {
            buf.push(0x80 | (delta >> 8) as u8);
            buf.push(b(delta));
        }
        let v: Vec<&str> = if e.values.len() > 2 { split_vals(&e.values) } else { Vec::new() };
        let gi = |i: usize| -> Result<i64> { py_int(v.get(i).ok_or_else(|| anyhow!("missing {i}"))?) };
        let gs = |i: usize| -> Result<&str> { v.get(i).copied().ok_or_else(|| anyhow!("missing {i}")) };
        let two = |buf: &mut Vec<u8>, payload: i64| {
            buf.push(b((op << 4) | ((payload >> 8) & 0xF)));
            buf.push(b(payload));
        };
        let three = |buf: &mut Vec<u8>, payload: i64| {
            buf.push(b((op << 4) | ((payload >> 16) & 0xF)));
            buf.push(b(payload >> 8));
            buf.push(b(payload));
        };
        match op as u8 {
            OP_GAMESTART | OP_MAPSTART => buf.push(b((op << 4) | (((map_idx << 1) | gol as i64) & 0xF))),
            OP_SPAWN => {
                let payload = (gi(0)? << 1) | (gs(1)? == "True") as i64;
                two(&mut buf, payload);
            }
            OP_CARRY_FOOD => buf.push(b((op << 4) | (gi(0)? & 0xF))),
            OP_BERRY_DEPOSIT => {
                let (hx, hy, pid) = (gi(0)?, gi(1)?, gi(2)?);
                let Some(bi) = info.berry_index(hx, hy) else { return Ok(None) };
                two(&mut buf, ((bi as i64) << 4) | pid);
            }
            OP_BERRY_KICK_IN => {
                let (hx, hy, pid) = (gi(0)?, gi(1)?, gi(2)?);
                let own = (gs(3)? == "True") as i64;
                let Some(bi) = info.berry_index(hx, hy) else { return Ok(None) };
                two(&mut buf, ((bi as i64) << 5) | (pid << 1) | own);
            }
            OP_BLESS_MAIDEN => {
                let (mx, my) = (gi(0)?, gi(1)?);
                let color = (gs(2)? == "Blue") as i64;
                let Some((_, midx)) = info.maiden(mx, my) else { return Ok(None) };
                buf.push(b((op << 4) | ((((midx as i64) << 1) | color) & 0xF)));
            }
            OP_USE_MAIDEN => {
                let pid = gi(3)?;
                let (mx, my) = (gi(0)?, gi(1)?);
                let Some((_, midx)) = info.maiden(mx, my) else { return Ok(None) };
                two(&mut buf, ((midx as i64) << 4) | pid);
            }
            OP_GET_ON_SNAIL => three(&mut buf, (gi(0)? << 4) | gi(2)?),
            OP_SNAIL_EAT => three(&mut buf, (gi(0)? << 8) | (gi(2)? << 4) | gi(3)?),
            OP_GET_OFF_SNAIL => three(&mut buf, (gi(0)? << 4) | gi(3)?),
            OP_SNAIL_ESCAPE => three(&mut buf, (gi(0)? << 4) | gi(2)?),
            OP_PLAYER_KILL => two(&mut buf, (gi(2)? << 4) | gi(3)?),
            OP_VICTORY => {
                let team = (gs(0)? == "Gold") as i64;
                let cond = match gs(1)? {
                    "military" => 0,
                    "economic" => 1,
                    "snail" => 2,
                    _ => return Ok(None),
                };
                buf.push(b((op << 4) | (((team << 2) | cond) & 0xF)));
            }
            _ => unreachable!(),
        }
    }
    Ok(Some(buf))
}

// ---------------------------------------------------------------------------
// Decoder / walker
// ---------------------------------------------------------------------------

/// Result of walking a game: final state and winner (0 blue, 1 gold).
pub struct WalkEnd {
    pub state: State,
    pub winner: Option<u8>,
    pub victory_cond: Option<u8>,
}

/// Decode and replay (event_codec.walk_game_events). `on_event(rel_ts, opcode, payload, &state)`
/// is called BEFORE each event's mutation. Errors where Python would raise; events
/// already visited have been reported to `on_event` (matters for RNG consumption).
pub fn walk(data: &[u8], mut on_event: impl FnMut(f64, u8, u32, &State)) -> Result<WalkEnd> {
    let hdr = *data.first().context("empty game")?;
    let map_idx = ((hdr >> 1) & 3) as usize;
    let gol = hdr & 1 == 1;
    let info = maps().get(map_idx, gol);
    let mut st = State::new(map_idx, gol, info.total_berries);
    let mut winner = None;
    let mut cond = None;
    let mut pos = 1usize;
    let mut cs: i64 = 0;
    let at = |p: usize| -> Result<u8> { data.get(p).copied().ok_or_else(|| anyhow!("truncated game")) };
    while pos < data.len() {
        let b = at(pos)?;
        pos += 1;
        let delta = if b & 0x80 != 0 {
            let b2 = at(pos)?;
            pos += 1;
            (((b & 0x7F) as i64) << 8) | b2 as i64
        } else {
            b as i64
        };
        cs += delta;
        let rel_ts = cs as f64 / 100.0;
        let b0 = at(pos)?;
        pos += 1;
        let op = b0 >> 4;
        if op as usize >= OPCODE_SIZES.len() {
            bail!("invalid opcode {op}");
        }
        let payload: u32 = match OPCODE_SIZES[op as usize] {
            1 => (b0 & 0xF) as u32,
            2 => {
                let b1 = at(pos)?;
                pos += 1;
                (((b0 & 0xF) as u32) << 8) | b1 as u32
            }
            _ => {
                let b1 = at(pos)?;
                let b2 = at(pos + 1)?;
                pos += 2;
                (((b0 & 0xF) as u32) << 16) | ((b1 as u32) << 8) | b2 as u32
            }
        };
        on_event(rel_ts, op, payload, &st);
        let p = payload as i64;
        match op {
            OP_SPAWN => {
                let (t, wi) = team_and_worker(p >> 1)?;
                st.w[t][wi][IS_BOT] = p & 1 == 1;
            }
            OP_CARRY_FOOD => {
                let (t, wi) = team_and_worker(p)?;
                st.w[t][wi][HAS_FOOD] = true;
            }
            OP_BERRY_DEPOSIT => {
                let (t, wi) = team_and_worker(p & 0xF)?;
                st.w[t][wi][HAS_FOOD] = false;
                st.deposit(t, p >> 4)?;
            }
            OP_BERRY_KICK_IN => {
                let pid = (p >> 1) & 0xF;
                let mut t = (pid % 2) as usize;
                if p & 1 == 0 {
                    t = 1 - t;
                }
                st.deposit(t, p >> 5)?;
            }
            OP_BLESS_MAIDEN => {
                let m = py_index(p >> 1, 5)?;
                st.maidens[m] = if p & 1 == 1 { 1 } else { -1 };
            }
            OP_USE_MAIDEN => {
                let (t, wi) = team_and_worker(p & 0xF)?;
                let m = py_index(p >> 4, info.maiden_types.len())?;
                if info.maiden_types[m] == MaidenType::Speed {
                    st.w[t][wi][HAS_SPEED] = true;
                } else {
                    st.w[t][wi][HAS_WINGS] = true;
                }
                st.w[t][wi][HAS_FOOD] = false;
            }
            OP_GET_ON_SNAIL => st.start_snail(p >> 4, p & 0xF, rel_ts)?,
            OP_SNAIL_EAT => st.start_snail(p >> 8, (p >> 4) & 0xF, rel_ts)?,
            OP_GET_OFF_SNAIL | OP_SNAIL_ESCAPE => st.stop_snail(p >> 4, rel_ts),
            OP_PLAYER_KILL => {
                let killed = p & 0xF;
                let t = (killed % 2) as usize;
                if killed <= 2 {
                    st.eggs[t] -= 1;
                } else {
                    let wi = py_index((killed - 3).div_euclid(2), 4)?;
                    st.kill_worker(t, wi);
                }
            }
            OP_VICTORY => {
                let c = (p & 3) as u8;
                if c == 3 {
                    bail!("invalid victory condition");
                }
                winner = Some(if p >> 2 != 0 { 1 } else { 0 });
                cond = Some(c);
            }
            _ => {}
        }
    }
    Ok(WalkEnd { state: st, winner, victory_cond: cond })
}

// ---------------------------------------------------------------------------
// Packed file I/O
// ---------------------------------------------------------------------------

pub type Entry = (u32, Vec<u8>);

pub fn read_packed(path: &str) -> Result<Vec<Entry>> {
    let mut data = Vec::new();
    std::fs::File::open(path).with_context(|| format!("open {path}"))?.read_to_end(&mut data)?;
    let n = u32::from_le_bytes(data.get(0..4).context("short file")?.try_into()?) as usize;
    let mut out = Vec::with_capacity(n);
    let mut pos = 4;
    for _ in 0..n {
        let gid = u32::from_le_bytes(data.get(pos..pos + 4).context("truncated")?.try_into()?);
        let len = u16::from_le_bytes(data.get(pos + 4..pos + 6).context("truncated")?.try_into()?) as usize;
        pos += 6;
        let end = (pos + len).min(data.len()); // Python f.read(length) tolerates short reads
        out.push((gid, data[pos..end].to_vec()));
        pos = end;
    }
    Ok(out)
}

/// Write entries; payloads > 65535 bytes are skipped (as in Python). Returns skipped ids.
pub fn write_packed(entries: &[Entry], path: &str) -> Result<Vec<u32>> {
    let mut skipped = Vec::new();
    let mut buf: Vec<u8> = Vec::with_capacity(4 + entries.iter().map(|e| 6 + e.1.len()).sum::<usize>());
    buf.extend_from_slice(&0u32.to_le_bytes());
    let mut written = 0u32;
    for (gid, data) in entries {
        if data.len() > 65535 {
            skipped.push(*gid);
            continue;
        }
        buf.extend_from_slice(&gid.to_le_bytes());
        buf.extend_from_slice(&(data.len() as u16).to_le_bytes());
        buf.extend_from_slice(data);
        written += 1;
    }
    buf[0..4].copy_from_slice(&written.to_le_bytes());
    std::fs::File::create(path).with_context(|| format!("create {path}"))?.write_all(&buf)?;
    Ok(skipped)
}

/// Encode grouped CSV games in parallel, preserving first-seen order.
/// Returns (entries, rejected_count).
pub fn encode_grouped(g: &crate::events::GroupedGames) -> (Vec<Entry>, usize) {
    let encoded: Vec<Option<Entry>> = g
        .order
        .par_iter()
        .map(|gid| {
            let gid32 = u32::try_from(*gid).ok()?;
            encode_game(&g.games[gid]).map(|b| (gid32, b))
        })
        .collect();
    let rejected = encoded.iter().filter(|e| e.is_none()).count();
    (encoded.into_iter().flatten().collect(), rejected)
}

// ---------------------------------------------------------------------------
// Materialization from codec (event_codec.materialize_entries)
// ---------------------------------------------------------------------------

struct Scan {
    /// number of eligible (rel_ts > 5) states visited, i.e. RNG draws Python makes
    eligible: usize,
    /// game yields rows (walk succeeded and a winner exists)
    usable: bool,
}

fn scan(data: &[u8]) -> Scan {
    let mut eligible = 0usize;
    let r = walk(data, |ts, _, _, _| {
        if ts > 5.0 {
            eligible += 1;
        }
    });
    let usable = matches!(&r, Ok(end) if end.winner.is_some());
    Scan { eligible, usable }
}

/// Parallel, bit-exact equivalent of `materialize_entries(entries, drop_prob, seed)`.
/// `berry_difficulty` appends the 2 difficulty-adjusted berry counts (54 columns).
pub fn materialize_entries(entries: &[(u32, &[u8])], drop_prob: f64, seed: u64, berry_difficulty: bool) -> Materialized {
    let nf = num_features(berry_difficulty);
    let scans: Vec<Scan> = entries.par_iter().map(|(_, d)| scan(d)).collect();

    // Sequential RNG pass: Python draws once per eligible state, in game order,
    // including games that later fail or lack a winner.
    let no_drop = drop_prob == 0.0;
    let mut rng = PyRandom::new(seed);
    let mut keep: Vec<Option<Vec<bool>>> = Vec::with_capacity(entries.len());
    let mut counts: Vec<usize> = Vec::with_capacity(entries.len());
    for s in &scans {
        if no_drop {
            keep.push(None);
            counts.push(if s.usable { s.eligible } else { 0 });
        } else {
            let mask: Vec<bool> = (0..s.eligible).map(|_| rng.random() > drop_prob).collect();
            counts.push(if s.usable { mask.iter().filter(|k| **k).count() } else { 0 });
            keep.push(Some(mask));
        }
    }
    let total: usize = counts.iter().sum();
    let mut m = Materialized {
        features: vec![0f32; total * nf],
        labels: vec![0i8; total],
        game_ids: vec![0i64; total],
        timestamps: vec![0f32; total],
        nf,
    };

    // Carve disjoint output slices per game, then fill in parallel.
    let mut jobs = Vec::with_capacity(entries.len());
    {
        let (mut f, mut l, mut g, mut t) =
            (&mut m.features[..], &mut m.labels[..], &mut m.game_ids[..], &mut m.timestamps[..]);
        for (i, &c) in counts.iter().enumerate() {
            let (f0, f1) = std::mem::take(&mut f).split_at_mut(c * nf);
            let (l0, l1) = std::mem::take(&mut l).split_at_mut(c);
            let (g0, g1) = std::mem::take(&mut g).split_at_mut(c);
            let (t0, t1) = std::mem::take(&mut t).split_at_mut(c);
            f = f1;
            l = l1;
            g = g1;
            t = t1;
            if c > 0 {
                jobs.push((i, f0, l0, g0, t0));
            }
        }
    }
    jobs.into_par_iter().for_each(|(i, f, l, g, t)| {
        let (gid, data) = entries[i];
        let mask = keep[i].as_deref();
        let mut k = 0usize; // eligible index
        let mut w = 0usize; // write index
        let end = walk(data, |ts, _, _, st| {
            if ts > 5.0 {
                if mask.map(|mk| mk[k]).unwrap_or(true) {
                    st.vectorize(ts, &mut f[w * nf..(w + 1) * nf]);
                    t[w] = ts as f32;
                    w += 1;
                }
                k += 1;
            }
        })
        .expect("scan said usable");
        let label: i8 = if end.winner == Some(0) { 1 } else { 0 };
        l.fill(label);
        g.fill(gid as i64);
        debug_assert_eq!(w, l.len());
    });
    m
}
