//! KQuity packed game files. Format spec: `packed_games.py` (the Python reference).
//!
//! A game's payload is the compact event encoding from `event_codec.py`
//! (`[header][ts delta 1-2 B][opcode+payload 1-3 B]...`). Files are either
//! legacy v1 (`[u32 n] {u32 id, u16 len, payload}*`) or v2 (`.kqg`): magic,
//! a chunk directory, and per chunk 17 zstd-compressed columns from which the
//! exact v1 payload bytes are rebuilt.
//!
//! Also exported as a C ABI (`kqg_info`, `kqg_decode`) so Python can decode
//! with this code instead of the numpy fallback.

use rayon::prelude::*;
use std::fmt;

pub const MAGIC: &[u8; 8] = b"KQGAMES\0";
pub const VERSION: u16 = 2;
pub const CHUNK_GAMES: usize = 4096;
pub const ZSTD_LEVEL: i32 = 19;
pub const MAX_GAME_BYTES: usize = 65535;

const OPCODE_SIZES: [u8; 14] = [1, 1, 2, 1, 2, 2, 1, 2, 3, 3, 3, 3, 2, 1];
const SNAIL_CLASS: usize = 8;
/// payload classes in column order; snail opcodes 8..=11 share class 8
const CLASSES: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13];
const NCOLS: usize = 5 + CLASSES.len() + 1;
const HDR_LEN: usize = 32;
const DIR_LEN: usize = 24;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

fn op_class(op: u8) -> usize {
    if (8..=11).contains(&op) {
        SNAIL_CLASS
    } else {
        op as usize
    }
}

fn class_col(class: usize) -> usize {
    CLASS_COL[class]
}

fn class_width(class: usize) -> usize {
    if OPCODE_SIZES[class] == 1 {
        1
    } else {
        2
    }
}

/// Games as one flat buffer of v1 payloads; game i is `buf[offsets[i]..offsets[i+1]]`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Games {
    pub ids: Vec<u32>,
    pub offsets: Vec<usize>,
    pub buf: Vec<u8>,
}

impl Games {
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    pub fn payload(&self, i: usize) -> &[u8] {
        &self.buf[self.offsets[i]..self.offsets[i + 1]]
    }
    pub fn into_entries(self) -> Vec<(u32, Vec<u8>)> {
        (0..self.len()).map(|i| (self.ids[i], self.payload(i).to_vec())).collect()
    }
}

pub fn is_v2(data: &[u8]) -> bool {
    data.len() >= 8 && &data[..8] == MAGIC
}

fn u16_at(d: &[u8], p: usize) -> Result<u16> {
    d.get(p..p + 2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).ok_or_else(|| Error("truncated".into()))
}
fn u32_at(d: &[u8], p: usize) -> Result<u32> {
    d.get(p..p + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or_else(|| Error("truncated".into()))
}
fn u64_at(d: &[u8], p: usize) -> Result<u64> {
    d.get(p..p + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).ok_or_else(|| Error("truncated".into()))
}

// ---------------------------------------------------------------------------
// v1
// ---------------------------------------------------------------------------

/// Parse a legacy v1 file. Strict: the entries must account for every byte.
pub fn read_v1(data: &[u8]) -> Result<Games> {
    let n = u32_at(data, 0).map_err(|_| Error("too short for a packed games file".into()))? as usize;
    let mut g = Games { ids: Vec::with_capacity(n), offsets: Vec::with_capacity(n + 1), buf: Vec::with_capacity(data.len()) };
    g.offsets.push(0);
    let mut pos = 4;
    for i in 0..n {
        let id = u32_at(data, pos).map_err(|_| Error(format!("truncated v1 file (game {i} of {n})")))?;
        let len = u16_at(data, pos + 4).map_err(|_| Error(format!("truncated v1 file (game {i} of {n})")))? as usize;
        pos += 6;
        let p = data.get(pos..pos + len).ok_or_else(|| Error(format!("truncated v1 file (game {i} of {n})")))?;
        g.ids.push(id);
        g.buf.extend_from_slice(p);
        g.offsets.push(g.buf.len());
        pos += len;
    }
    if pos != data.len() {
        return err(format!("not a valid v1 packed games file ({n} games parse to {pos} bytes, file has {})", data.len()));
    }
    Ok(g)
}

pub fn write_v1(entries: &[(u32, &[u8])]) -> Vec<u8> {
    let mut out = vec![0u8; 4];
    let mut n = 0u32;
    for (id, d) in entries {
        if d.len() > MAX_GAME_BYTES {
            continue;
        }
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(d.len() as u16).to_le_bytes());
        out.extend_from_slice(d);
        n += 1;
    }
    out[..4].copy_from_slice(&n.to_le_bytes());
    out
}

// ---------------------------------------------------------------------------
// v2 encode
// ---------------------------------------------------------------------------

struct Event {
    ts: u16,
    op: u8,
    payload: u32,
}

/// Parse one game's v1 payload; None if invalid (bad opcode, truncated).
fn parse_game(d: &[u8], out: &mut Vec<Event>) -> Option<()> {
    let mut pos = 1;
    while pos < d.len() {
        let b = d[pos];
        pos += 1;
        let ts = if b & 0x80 != 0 {
            let b2 = *d.get(pos)?;
            pos += 1;
            (((b & 0x7F) as u16) << 8) | b2 as u16
        } else {
            b as u16
        };
        let b0 = *d.get(pos)?;
        let op = b0 >> 4;
        let sz = *OPCODE_SIZES.get(op as usize)? as usize;
        let rest = d.get(pos + 1..pos + sz)?;
        let mut payload = (b0 & 0xF) as u32;
        for &x in rest {
            payload = (payload << 8) | x as u32;
        }
        pos += sz;
        out.push(Event { ts, op, payload });
    }
    Some(())
}

fn push_planes(col: &mut [Vec<u8>], v: u64, width: usize) {
    for (k, plane) in col.iter_mut().enumerate().take(width) {
        plane.push((v >> (8 * k)) as u8);
    }
}

fn join_planes(planes: Vec<Vec<u8>>) -> Vec<u8> {
    planes.concat()
}

fn encode_chunk(ids: &[u32], payloads: &[&[u8]], level: i32) -> Result<(Vec<u8>, u32, u32, u64)> {
    let mut gid = vec![Vec::new(); 4];
    let mut hdr = Vec::with_capacity(ids.len());
    let mut nev = vec![Vec::new(); 2];
    let mut ops = Vec::new();
    let mut ts = vec![Vec::new(); 2];
    let mut cls: Vec<Vec<Vec<u8>>> = CLASSES.iter().map(|&c| vec![Vec::new(); if c == SNAIL_CLASS { 2 } else { class_width(c) }]).collect();
    let mut snail_low = Vec::new();
    let mut events = Vec::new();
    let mut n_bytes = 0u64;
    for (&id, &d) in ids.iter().zip(payloads) {
        if d.is_empty() {
            return err(format!("game {id}: empty payload"));
        }
        events.clear();
        if parse_game(d, &mut events).is_none() {
            return err(format!("game {id}: invalid payload (bad opcode or truncated event)"));
        }
        if events.len() > 0xFFFF {
            return err(format!("game {id}: more than 65535 events"));
        }
        push_planes(&mut gid, id as u64, 4);
        hdr.push(d[0]);
        push_planes(&mut nev, events.len() as u64, 2);
        let mut prev_x: u32 = 0;
        for e in &events {
            ops.push(e.op);
            push_planes(&mut ts, e.ts as u64, 2);
            let c = op_class(e.op);
            let j = class_col(c) - 5;
            if c == SNAIL_CLASS {
                let shift = if e.op == 9 { 8 } else { 4 };
                let x = e.payload >> shift;
                push_planes(&mut cls[j], (x.wrapping_sub(prev_x) & 0xFFFF) as u64, 2);
                snail_low.push((e.payload & ((1 << shift) - 1)) as u8);
                prev_x = x;
            } else {
                push_planes(&mut cls[j], e.payload as u64, class_width(c));
            }
        }
        n_bytes += d.len() as u64;
    }
    let mut cols: Vec<Vec<u8>> = vec![join_planes(gid), hdr, join_planes(nev), ops, join_planes(ts)];
    cols.extend(cls.into_iter().map(join_planes));
    cols.push(snail_low);
    debug_assert_eq!(cols.len(), NCOLS);
    let mut table = Vec::with_capacity(NCOLS * 8);
    let mut frames = Vec::new();
    for c in &cols {
        let comp = if c.is_empty() { Vec::new() } else { zstd::bulk::compress(c, level).map_err(|e| Error(format!("zstd: {e}")))? };
        table.extend_from_slice(&(c.len() as u32).to_le_bytes());
        table.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        frames.extend_from_slice(&comp);
    }
    table.extend_from_slice(&frames);
    let n_events = (cols[3].len()) as u32;
    // Lossless check: the columns must rebuild exactly these payloads.
    let mut back = vec![0u8; n_bytes as usize];
    let mut ends = vec![0usize; ids.len()];
    let mut ids_back = vec![0u32; ids.len()];
    let mismatch = || Error("payload does not round-trip (non-canonical encoding?)".into());
    decode_chunk(&table, ids.len(), n_events as usize, &mut back, |i, id, end| {
        ids_back[i] = id;
        ends[i] = end;
    })
    .map_err(|_| mismatch())?;
    let mut start = 0;
    for (i, d) in payloads.iter().enumerate() {
        if &back[start..ends[i]] != *d || ids_back[i] != ids[i] {
            return err(format!("game {}: payload does not round-trip (non-canonical encoding?)", ids[i]));
        }
        start = ends[i];
    }
    Ok((table, ids.len() as u32, n_events, n_bytes))
}

/// Encode games as a v2 file. Games over 65535 bytes are skipped (returned), as in v1.
pub fn encode(entries: &[(u32, &[u8])], level: i32, chunk_games: usize) -> Result<(Vec<u8>, Vec<u32>)> {
    let skipped: Vec<u32> = entries.iter().filter(|e| e.1.len() > MAX_GAME_BYTES).map(|e| e.0).collect();
    let kept: Vec<&(u32, &[u8])> = entries.iter().filter(|e| e.1.len() <= MAX_GAME_BYTES).collect();
    let chunks: Vec<Result<(Vec<u8>, u32, u32, u64)>> = kept
        .par_chunks(chunk_games.max(1))
        .map(|ch| {
            let ids: Vec<u32> = ch.iter().map(|e| e.0).collect();
            let ps: Vec<&[u8]> = ch.iter().map(|e| e.1).collect();
            encode_chunk(&ids, &ps, level)
        })
        .collect();
    let chunks = chunks.into_iter().collect::<Result<Vec<_>>>()?;
    let n_games: u64 = chunks.iter().map(|c| c.1 as u64).sum();
    let n_events: u64 = chunks.iter().map(|c| c.2 as u64).sum();
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    out.extend_from_slice(&n_games.to_le_bytes());
    out.extend_from_slice(&n_events.to_le_bytes());
    let mut pos = (HDR_LEN + DIR_LEN * chunks.len()) as u64;
    for c in &chunks {
        out.extend_from_slice(&pos.to_le_bytes());
        out.extend_from_slice(&c.1.to_le_bytes());
        out.extend_from_slice(&c.2.to_le_bytes());
        out.extend_from_slice(&c.3.to_le_bytes());
        pos += c.0.len() as u64;
    }
    for c in chunks {
        out.extend_from_slice(&c.0);
    }
    Ok((out, skipped))
}

// ---------------------------------------------------------------------------
// v2 decode
// ---------------------------------------------------------------------------

struct Chunk {
    start: usize,
    end: usize,
    n_games: usize,
    n_events: usize,
    n_bytes: usize,
}

fn directory(data: &[u8]) -> Result<Vec<Chunk>> {
    if !is_v2(data) {
        return err("not a .kqg file");
    }
    let ver = u16_at(data, 8)?;
    if ver != VERSION {
        return err(format!("unsupported packed-games version {ver} (this code reads v1 and v{VERSION})"));
    }
    let n_chunks = u32_at(data, 12)? as usize;
    let n_games = u64_at(data, 16)?;
    let n_events = u64_at(data, 24)?;
    let mut out: Vec<Chunk> = Vec::with_capacity(n_chunks);
    for i in 0..n_chunks {
        let p = HDR_LEN + i * DIR_LEN;
        out.push(Chunk {
            start: u64_at(data, p)? as usize,
            end: 0,
            n_games: u32_at(data, p + 8)? as usize,
            n_events: u32_at(data, p + 12)? as usize,
            n_bytes: u64_at(data, p + 16)? as usize,
        });
    }
    for i in 0..n_chunks {
        out[i].end = if i + 1 < n_chunks { out[i + 1].start } else { data.len() };
        if out[i].start > out[i].end || out[i].end > data.len() {
            return err("corrupt .kqg directory");
        }
    }
    if out.iter().map(|c| c.n_games as u64).sum::<u64>() != n_games || out.iter().map(|c| c.n_events as u64).sum::<u64>() != n_events {
        return err("corrupt .kqg directory");
    }
    Ok(out)
}

/// (n_games, total payload bytes) of a v2 file.
pub fn info(data: &[u8]) -> Result<(usize, usize)> {
    let d = directory(data)?;
    Ok((d.iter().map(|c| c.n_games).sum(), d.iter().map(|c| c.n_bytes).sum()))
}

/// class -> column index (classes not in CLASSES map to 0, never used)
const CLASS_COL: [usize; 16] = {
    let mut t = [0usize; 16];
    let mut j = 0;
    while j < CLASSES.len() {
        t[CLASSES[j]] = 5 + j;
        j += 1;
    }
    t
};
const OP_CLASS: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 12, 13, 255, 255];

/// Decode one chunk into `out` (exactly the chunk's payload bytes). For each game
/// calls `on_game(index, game_id, end_offset_in_out)`.
fn decode_chunk(
    data: &[u8],
    n_games: usize,
    n_events: usize,
    out: &mut [u8],
    mut on_game: impl FnMut(usize, u32, usize),
) -> Result<()> {
    let corrupt = || Error("corrupt .kqg chunk".into());
    let mut cols: Vec<Vec<u8>> = Vec::with_capacity(NCOLS);
    let mut dctx = zstd::bulk::Decompressor::new().map_err(|e| Error(format!("zstd: {e}")))?;
    let mut pos = NCOLS * 8;
    for i in 0..NCOLS {
        let raw = u32_at(data, i * 8)? as usize;
        let comp = u32_at(data, i * 8 + 4)? as usize;
        let src = data.get(pos..pos + comp).ok_or_else(corrupt)?;
        let mut col = vec![0u8; raw];
        if raw > 0 {
            let n = dctx.decompress_to_buffer(src, &mut col[..]).map_err(|e| Error(format!("zstd: {e}")))?;
            if n != raw {
                return Err(corrupt());
            }
        }
        cols.push(col);
        pos += comp;
    }
    let (g, n) = (n_games, n_events);
    if cols[0].len() != 4 * g || cols[1].len() != g || cols[2].len() != 2 * g || cols[3].len() != n || cols[4].len() != 2 * n {
        return Err(corrupt());
    }
    let mut counts = [0usize; 16];
    for &op in &cols[3] {
        let c = OP_CLASS[(op & 0xF) as usize];
        if op > 13 || c == 255 {
            return Err(corrupt());
        }
        counts[c as usize] += 1;
    }
    for &c in &CLASSES {
        let w = if c == SNAIL_CLASS { 2 } else { class_width(c) };
        if cols[CLASS_COL[c]].len() != w * counts[c] {
            return Err(corrupt());
        }
    }
    if cols[NCOLS - 1].len() != counts[SNAIL_CLASS] {
        return Err(corrupt());
    }
    // Per-class (lo, hi) byte planes; 1-byte classes get a zero hi plane so every
    // class decodes the same way (no per-class branches in the event loop).
    let zeros = vec![0u8; n + 1];
    let mut lo: [&[u8]; 16] = [&zeros[..]; 16];
    let mut hi: [&[u8]; 16] = [&zeros[..]; 16];
    for &c in &CLASSES {
        let col = &cols[CLASS_COL[c]][..];
        let m = counts[c];
        lo[c] = &col[..m];
        hi[c] = if col.len() == 2 * m { &col[m..] } else { &zeros[..m] };
    }
    // snail low field, padded so non-snail events can read index 0 harmlessly
    let mut snail_low = cols[NCOLS - 1].clone();
    snail_low.push(0);
    let (gidc, hdr, nevc, ops) = (&cols[0][..], &cols[1][..], &cols[2][..], &cols[3][..]);
    let (ts_lo, ts_hi) = cols[4].split_at(n);
    let mut cursor = [0usize; 16];
    let cap = out.len();
    // Each event is assembled into one u64 and stored unaligned straight into
    // `out` while 8 bytes remain; the last few events of the chunk go through a
    // small stack buffer and a bounds-checked copy.
    let op_ptr = out.as_mut_ptr();
    let mut w = 0usize;
    let mut e = 0usize;
    for i in 0..g {
        let id = u32::from_le_bytes([gidc[i], gidc[g + i], gidc[2 * g + i], gidc[3 * g + i]]);
        let ne = nevc[i] as usize | (nevc[g + i] as usize) << 8;
        if e + ne > n || w >= cap {
            return Err(corrupt());
        }
        // SAFETY: w < cap checked just above.
        unsafe { *op_ptr.add(w) = hdr[i] };
        w += 1;
        let mut prev_x: u32 = 0;
        for _ in 0..ne {
            if w > cap {
                return Err(corrupt());
            }
            // SAFETY: e < n (checked per game); cursor[c] < counts[c] because the
            // per-class counts came from this same opcode column and every plane
            // was checked to hold counts[c] items; the u64 store happens only when
            // w + 8 <= cap.
            unsafe {
                let ts = *ts_lo.get_unchecked(e) as u64 | (*ts_hi.get_unchecked(e) as u64) << 8;
                let op = *ops.get_unchecked(e);
                let c = *OP_CLASS.get_unchecked(op as usize) as usize;
                let k = *cursor.get_unchecked(c);
                *cursor.get_unchecked_mut(c) = k + 1;
                let v = *lo.get_unchecked(c).get_unchecked(k) as u32 | (*hi.get_unchecked(c).get_unchecked(k) as u32) << 8;
                let snail = c == SNAIL_CLASS;
                let x = (prev_x + v) & 0xFFFF;
                let shift = if op == 9 { 8 } else { 4 };
                let low = *snail_low.get_unchecked(if snail { k } else { 0 }) as u32;
                let payload = (if snail { (x << shift) | low } else { v }) as u64;
                prev_x = if snail { x } else { prev_x };
                let sz = *OPCODE_SIZES.get_unchecked(op as usize) as u64;
                let long = (ts >= 128) as u64;
                // payload bytes big-endian after the opcode nibble: sz=1 [p], 2 [p>>8, p], 3 [p>>16, p>>8, p]
                let pb = payload.swap_bytes() >> (64 - 8 * sz); // payload's low sz bytes, reversed
                let opw = pb | ((op as u64) << 4);
                let tsw = if long == 1 { (0x80 | (ts >> 8)) | ((ts & 0xFF) << 8) } else { ts };
                let word = tsw | (opw << (8 + 8 * long));
                let need = (1 + long + sz) as usize;
                if w + 8 <= cap {
                    std::ptr::write_unaligned(op_ptr.add(w) as *mut u64, word.to_le());
                } else {
                    if w + need > cap {
                        return Err(corrupt());
                    }
                    let bytes = word.to_le_bytes();
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), op_ptr.add(w), need);
                }
                w += need;
                e += 1;
            }
        }
        on_game(i, id, w);
    }
    if w > cap {
        return Err(corrupt());
    }
    if e != n || w != cap {
        return Err(corrupt());
    }
    Ok(())
}

/// Decode a whole v2 file (chunks in parallel).
pub fn decode(data: &[u8]) -> Result<Games> {
    let dir = directory(data)?;
    let n_games: usize = dir.iter().map(|c| c.n_games).sum();
    let n_bytes: usize = dir.iter().map(|c| c.n_bytes).sum();
    let mut g = Games { ids: vec![0; n_games], offsets: vec![0; n_games + 1], buf: vec![0; n_bytes] };
    let mut ids = vec![0i64; n_games];
    let mut offs = vec![0i64; n_games + 1];
    decode_into(data, &dir, &mut ids, &mut offs, &mut g.buf)?;
    for i in 0..n_games {
        g.ids[i] = ids[i] as u32;
        g.offsets[i + 1] = offs[i + 1] as usize;
    }
    Ok(g)
}

/// Decode every chunk in parallel into disjoint slices of the outputs
/// (ids[n_games], offsets[n_games+1], buf[n_bytes], sizes from the directory).
fn decode_into(data: &[u8], dir: &[Chunk], ids: &mut [i64], offsets: &mut [i64], buf: &mut [u8]) -> Result<()> {
    offsets[0] = 0;
    let mut jobs = Vec::with_capacity(dir.len());
    {
        let (mut ir, mut or, mut br) = (&mut ids[..], &mut offsets[1..], &mut buf[..]);
        let mut byte0 = 0usize;
        for c in dir {
            let (i0, i1) = std::mem::take(&mut ir).split_at_mut(c.n_games);
            let (o0, o1) = std::mem::take(&mut or).split_at_mut(c.n_games);
            let (b0, b1) = std::mem::take(&mut br).split_at_mut(c.n_bytes);
            ir = i1;
            or = o1;
            br = b1;
            jobs.push((c, i0, o0, b0, byte0));
            byte0 += c.n_bytes;
        }
    }
    jobs.into_par_iter()
        .map(|(c, ids, offs, out, base)| {
            decode_chunk(&data[c.start..c.end], c.n_games, c.n_events, out, |i, id, end| {
                ids[i] = id as i64;
                offs[i] = (base + end) as i64;
            })
        })
        .collect::<Result<Vec<()>>>()?;
    Ok(())
}

/// Read either format.
pub fn read(data: &[u8]) -> Result<Games> {
    if is_v2(data) {
        decode(data)
    } else {
        read_v1(data)
    }
}

/// The file to read for `path`: itself if it exists, else (for a `.kqg` path)
/// its legacy `.bin` sibling, so caches written before v2 keep working.
pub fn resolve_path(path: &str) -> String {
    if !std::path::Path::new(path).exists() {
        if let Some(stem) = path.strip_suffix(".kqg") {
            let legacy = format!("{stem}.bin");
            if std::path::Path::new(&legacy).exists() {
                return legacy;
            }
        }
    }
    path.to_string()
}

pub fn read_file(path: &str) -> Result<Games> {
    let path = &resolve_path(path);
    let data = std::fs::read(path).map_err(|e| Error(format!("open {path}: {e}")))?;
    read(&data).map_err(|e| Error(format!("{path}: {e}")))
}

/// Read either format as (game_id, payload) entries. v2 chunks are decoded and
/// split into entries in parallel.
pub fn read_entries(path: &str) -> Result<Vec<(u32, Vec<u8>)>> {
    let path = &resolve_path(path);
    let data = std::fs::read(path).map_err(|e| Error(format!("open {path}: {e}")))?;
    if !is_v2(&data) {
        return Ok(read_v1(&data).map_err(|e| Error(format!("{path}: {e}")))?.into_entries());
    }
    let dir = directory(&data).map_err(|e| Error(format!("{path}: {e}")))?;
    let parts: Vec<Result<Vec<(u32, Vec<u8>)>>> = dir
        .par_iter()
        .map(|c| {
            let mut buf = vec![0u8; c.n_bytes];
            let mut meta = Vec::with_capacity(c.n_games);
            decode_chunk(&data[c.start..c.end], c.n_games, c.n_events, &mut buf, |_, id, end| meta.push((id, end)))?;
            let mut start = 0;
            Ok(meta
                .into_iter()
                .map(|(id, end)| {
                    let e = (id, buf[start..end].to_vec());
                    start = end;
                    e
                })
                .collect())
        })
        .collect();
    let mut out = Vec::with_capacity(dir.iter().map(|c| c.n_games).sum());
    for p in parts {
        out.extend(p.map_err(|e| Error(format!("{path}: {e}")))?);
    }
    Ok(out)
}

/// Write games as v2; returns ids of skipped (> 65535 byte) games.
pub fn write_file(entries: &[(u32, &[u8])], path: &str) -> Result<Vec<u32>> {
    let (bytes, skipped) = encode(entries, ZSTD_LEVEL, CHUNK_GAMES)?;
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, &bytes).map_err(|e| Error(format!("create {path}: {e}")))?;
    std::fs::rename(&tmp, path).map_err(|e| Error(format!("rename {tmp}: {e}")))?;
    Ok(skipped)
}

// ---------------------------------------------------------------------------
// C ABI (used by packed_games.py through ctypes)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn kqg_format_version() -> u32 {
    VERSION as u32
}

/// # Safety
/// `data` must point to `len` readable bytes; out pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn kqg_info(data: *const u8, len: usize, n_games: *mut u64, n_bytes: *mut u64) -> i32 {
    let d = std::slice::from_raw_parts(data, len);
    match info(d) {
        Ok((g, b)) => {
            *n_games = g as u64;
            *n_bytes = b as u64;
            0
        }
        Err(_) => -1,
    }
}

/// Decode into caller buffers: ids[n_games], offsets[n_games+1], buf[n_bytes] (sizes from kqg_info).
/// Returns 0 on success, -1 on a corrupt/unsupported file, -2 on a size mismatch.
///
/// # Safety
/// Pointers must be valid for the sizes given by kqg_info.
#[no_mangle]
pub unsafe extern "C" fn kqg_decode(
    data: *const u8,
    len: usize,
    ids: *mut i64,
    offsets: *mut i64,
    buf: *mut u8,
    buf_len: u64,
    threads: i32,
) -> i32 {
    let d = std::slice::from_raw_parts(data, len);
    let Ok(dir) = directory(d) else { return -1 };
    let n_games: usize = dir.iter().map(|c| c.n_games).sum();
    let n_bytes: usize = dir.iter().map(|c| c.n_bytes).sum();
    if n_bytes as u64 != buf_len {
        return -2;
    }
    let ids = std::slice::from_raw_parts_mut(ids, n_games);
    let offsets = std::slice::from_raw_parts_mut(offsets, n_games + 1);
    let out = std::slice::from_raw_parts_mut(buf, n_bytes);
    // A per-call pool, not rayon's global one: Python callers may fork (multiprocessing)
    // after decoding, and a forked child would inherit a global pool with no threads.
    let n = if threads > 0 { threads as usize } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16) };
    let res = match rayon::ThreadPoolBuilder::new().num_threads(n).build() {
        Ok(p) => p.install(|| decode_into(d, &dir, ids, offsets, out)),
        Err(_) => return -1,
    };
    if res.is_err() {
        -1
    } else {
        0
    }
}

/// Decode chunk `index` of a v2 file into caller buffers sized from the chunk
/// directory: ids[n_games], offsets[n_games+1] (relative to the chunk), buf[payload_bytes].
/// Returns 0 on success, -1 on a corrupt file or bad index, -2 on a size mismatch.
///
/// # Safety
/// Pointers must be valid for the chunk's sizes.
#[no_mangle]
pub unsafe extern "C" fn kqg_decode_chunk(
    data: *const u8,
    len: usize,
    index: u32,
    ids: *mut i64,
    offsets: *mut i64,
    buf: *mut u8,
    buf_len: u64,
) -> i32 {
    let d = std::slice::from_raw_parts(data, len);
    let Ok(dir) = directory(d) else { return -1 };
    let Some(c) = dir.get(index as usize) else { return -1 };
    if c.n_bytes as u64 != buf_len {
        return -2;
    }
    let ids = std::slice::from_raw_parts_mut(ids, c.n_games);
    let offsets = std::slice::from_raw_parts_mut(offsets, c.n_games + 1);
    let out = std::slice::from_raw_parts_mut(buf, c.n_bytes);
    offsets[0] = 0;
    let r = decode_chunk(&d[c.start..c.end], c.n_games, c.n_events, out, |i, id, end| {
        ids[i] = id as i64;
        offsets[i + 1] = end as i64;
    });
    if r.is_err() {
        -1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(events: &[(u16, u8, u32)]) -> Vec<u8> {
        let mut b = vec![0b11u8];
        for &(ts, op, p) in events {
            if ts < 128 {
                b.push(ts as u8);
            } else {
                b.push(0x80 | (ts >> 8) as u8);
                b.push(ts as u8);
            }
            let sz = OPCODE_SIZES[op as usize] as u32;
            b.push((op << 4) | ((p >> (8 * (sz - 1))) & 0xF) as u8);
            if sz >= 2 {
                b.push((p >> (8 * (sz - 2))) as u8);
            }
            if sz == 3 {
                b.push(p as u8);
            }
        }
        b
    }

    #[test]
    fn roundtrip_all_opcodes() {
        let g1 = game(&[(0, 0, 3), (0, 1, 3), (5, 2, 7), (200, 8, (960 << 4) | 3), (3, 9, (900 << 8) | 0x35), (6000, 10, (1800 << 4) | 4), (1, 11, (5 << 4) | 9), (7, 12, 0x34), (0, 13, 5), (1, 4, 0x123), (2, 5, 0xABC), (3, 6, 9), (4, 7, 0x45), (5, 3, 4)]);
        let g2 = vec![0u8]; // header only
        let g3 = game(&[(32767, 8, 0xFFFFF), (0, 8, 0)]);
        let entries: Vec<(u32, &[u8])> = vec![(1, &g1), (u32::MAX, &g2), (7, &g3)];
        for chunk in [1, 2, 4096] {
            let (bytes, skipped) = encode(&entries, 3, chunk).unwrap();
            assert!(skipped.is_empty());
            let g = read(&bytes).unwrap();
            assert_eq!(g.ids, vec![1, u32::MAX, 7]);
            assert_eq!(g.payload(0), &g1[..]);
            assert_eq!(g.payload(1), &g2[..]);
            assert_eq!(g.payload(2), &g3[..]);
        }
        let v1 = write_v1(&entries);
        assert_eq!(read(&v1).unwrap(), read(&encode(&entries, 3, 4096).unwrap().0).unwrap());
    }

    #[test]
    fn rejects_noncanonical_and_corrupt() {
        let bad = vec![0u8, 0x80, 0x05, 0x30]; // ts 5 written in 2-byte form
        assert!(encode(&[(1, &bad[..])], 3, 16).is_err());
        let badop = vec![0u8, 0, 0xE0];
        assert!(encode(&[(1, &badop[..])], 3, 16).is_err());
        let mut v1 = write_v1(&[(1, &[0u8, 0, 0x30][..])]);
        v1.push(0);
        assert!(read(&v1).is_err());
        let mut v2 = encode(&[(1, &[0u8, 0, 0x30][..])], 3, 16).unwrap().0;
        v2[8] = 3;
        assert!(read(&v2).is_err());
    }
}
