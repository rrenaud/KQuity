//! ISO-8601 timestamp parsing to UTC microseconds, matching what
//! `datetime.fromisoformat` / `dateutil.parser.isoparse` produce for the
//! HiveMind export format (e.g. `2024-05-31 20:24:54.439+00`).

use anyhow::{bail, Result};

fn num(b: &[u8]) -> Result<i64> {
    if b.is_empty() {
        bail!("empty number");
    }
    let mut v: i64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            bail!("bad digit");
        }
        v = v * 10 + (c - b'0') as i64;
    }
    Ok(v)
}

/// Days since 1970-01-01 for a proleptic Gregorian date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Parse to microseconds since the Unix epoch (UTC). Naive timestamps are treated as UTC.
pub fn parse_iso_micros(s: &str) -> Result<i64> {
    let b = s.trim().as_bytes();
    if b.len() < 16 || b[4] != b'-' || b[7] != b'-' || b[13] != b':' {
        bail!("bad timestamp: {s}");
    }
    let year = num(&b[0..4])?;
    let month = num(&b[5..7])?;
    let day = num(&b[8..10])?;
    let hour = num(&b[11..13])?;
    let minute = num(&b[14..16])?;
    let mut pos = 16;
    let mut second = 0;
    let mut micros = 0;
    if pos < b.len() && b[pos] == b':' {
        second = num(&b[pos + 1..pos + 3])?;
        pos += 3;
        if pos < b.len() && (b[pos] == b'.' || b[pos] == b',') {
            pos += 1;
            let start = pos;
            while pos < b.len() && b[pos].is_ascii_digit() {
                pos += 1;
            }
            let frac = &b[start..pos];
            if frac.is_empty() {
                bail!("empty fraction: {s}");
            }
            // Pad/truncate to 6 digits (microseconds).
            let mut us = 0i64;
            for i in 0..6 {
                us = us * 10 + if i < frac.len() { (frac[i] - b'0') as i64 } else { 0 };
            }
            micros = us;
        }
    }
    let mut offset_secs = 0i64;
    if pos < b.len() {
        match b[pos] {
            b'Z' | b'z' => {}
            sign @ (b'+' | b'-') => {
                let rest: Vec<u8> = b[pos + 1..].iter().copied().filter(|&c| c != b':').collect();
                if rest.len() < 2 {
                    bail!("bad tz: {s}");
                }
                let oh = num(&rest[0..2])?;
                let om = if rest.len() >= 4 { num(&rest[2..4])? } else { 0 };
                let os = if rest.len() >= 6 { num(&rest[4..6])? } else { 0 };
                offset_secs = oh * 3600 + om * 60 + os;
                if sign == b'-' {
                    offset_secs = -offset_secs;
                }
            }
            _ => bail!("bad timestamp suffix: {s}"),
        }
    }
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || minute > 59 || second > 59 {
        bail!("timestamp out of range: {s}");
    }
    let days = days_from_civil(year, month, day);
    let secs = days * 86400 + hour * 3600 + minute * 60 + second - offset_secs;
    Ok(secs * 1_000_000 + micros)
}

/// `(a - b).total_seconds()` in Python: integer microseconds divided by 1e6.
#[inline]
pub fn delta_seconds(a_us: i64, b_us: i64) -> f64 {
    (a_us - b_us) as f64 / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_hivemind_format() {
        let a = parse_iso_micros("2024-05-31 20:24:54.439+00").unwrap();
        let b = parse_iso_micros("2024-05-31T20:24:54.439000+00:00").unwrap();
        assert_eq!(a, b);
        assert_eq!(a, 1717187094439000);
        let c = parse_iso_micros("2024-05-31 22:24:54.439+02").unwrap();
        assert_eq!(a, c);
    }
}
