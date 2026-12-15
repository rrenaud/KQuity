//! Every engine vs the LightGBM C API, bit for bit: on real states from the
//! benchmark CSVs, and on adversarial rows built from split thresholds and
//! their f32 neighbours, ±0, NaN, ±inf and values around kZeroThreshold.

use forest::engines::{Order, Quant4, Reference, Wide};
use forest::Forest;
use forest_compiled as fc;
use kq::lgb::Booster;

fn check(name: &str, got: &[f64], want: &[f64]) {
    let bad: Vec<usize> = (0..want.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
    assert!(bad.is_empty(), "{name}: {} of {} differ, first row {} ({} vs {})", bad.len(), want.len(), bad[0], got[bad[0]], want[bad[0]]);
}

fn all_engines(f: &Forest, x: &[f32], want: &[f64]) {
    let nf = f.num_features;
    let n = x.len() / nf;
    let mut o = vec![0f64; n];
    let r = Reference { f };
    for (i, row) in x.chunks_exact(nf).enumerate() {
        o[i] = r.predict_raw_row(row);
    }
    check("reference", &o, want);
    for order in [Order::Native, Order::HotDfs, Order::Bfs] {
        let w = Wide::new(f, order).unwrap();
        w.predict_raw(x, &mut o);
        check("wide", &o, want);
        let q = Quant4::new(f, order).unwrap();
        q.predict_raw(x, &mut o);
        check("quant4", &o, want);
        q.predict_raw_blocked::<64>(x, &mut o);
        check("quant4 blocked", &o, want);
        q.predict_raw_lockstep::<64, 8>(x, &mut o);
        check("quant4 lockstep", &o, want);
        q.predict_raw_lockstep_early::<64, 8>(x, &mut o);
        check("quant4 lockstep early", &o, want);
        q.predict_raw_avx512::<64>(x, &mut o);
        check("quant4 avx512", &o, want);
    }
    for (i, row) in x.chunks_exact(nf).enumerate() {
        o[i] = fc::hot::predict_raw_row(row);
    }
    check("codegen hot row", &o, want);
    for (i, row) in x.chunks_exact(nf).enumerate() {
        o[i] = fc::plain::predict_raw_row(row);
    }
    check("codegen plain row", &o, want);
    for (name, row, block) in [
        ("hybrid0", fc::hybrid0::predict_raw_row as fn(&[f32]) -> f64, fc::hybrid0::predict_raw_block as fn(&[f32], &mut [f64])),
        ("hybrid2", fc::hybrid2::predict_raw_row, fc::hybrid2::predict_raw_block),
        ("hybrid4", fc::hybrid4::predict_raw_row, fc::hybrid4::predict_raw_block),
        ("hybrid6", fc::hybrid6::predict_raw_row, fc::hybrid6::predict_raw_block),
        ("hybrid8", fc::hybrid8::predict_raw_row, fc::hybrid8::predict_raw_block),
    ] {
        for (i, r) in x.chunks_exact(nf).enumerate() {
            o[i] = row(r);
        }
        check(name, &o, want);
        block(x, &mut o);
        check(name, &o, want);
    }
    fc::hot::predict_raw_block(x, &mut o);
    check("codegen hot block", &o, want);
    fc::plain::predict_raw_block(x, &mut o);
    check("codegen plain block", &o, want);
}

fn load() -> (Forest, Booster) {
    let f = Forest::from_file(fc::MODEL_PATH).unwrap();
    assert!(fc::matches(&f));
    (f, Booster::from_file(fc::MODEL_PATH).unwrap())
}

#[test]
fn real_states() {
    let (f, b) = load();
    let glob = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/benchmark_events_00[0-3].csv.gz");
    let mut m = kq::materialize_csv::fast_materialize(glob, 0.0, None, false).unwrap();
    m.symmetry_augment();
    assert!(m.len() > 10_000);
    let want = b.predict_with(&m.features, f.num_features, true, "").unwrap();
    all_engines(&f, &m.features, &want);
    let p = b.predict(&m.features, f.num_features).unwrap();
    let mine: Vec<f64> = want.iter().map(|&r| f.transform(r)).collect();
    check("sigmoid", &mine, &p);
}

#[test]
fn threshold_edges() {
    let (f, b) = load();
    let nf = f.num_features;
    let mut per_feat: Vec<Vec<f32>> = vec![vec![0.0, -0.0, f32::NAN, 1e-35, -1e-35, 1e-36, -1e-36, 1e-34, -1e-34, f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY]; nf];
    for t in &f.trees {
        for i in 0..t.num_internal() {
            let v = forest::model::f32_floor(t.threshold[i]);
            let up = f32::from_bits(if v >= 0.0 { v.to_bits() + 1 } else { v.to_bits() - 1 });
            let down = f32::from_bits(if v > 0.0 { v.to_bits() - 1 } else { v.to_bits() + 1 });
            per_feat[t.split_feature[i] as usize].extend([v, up, down, t.threshold[i] as f32]);
        }
    }
    let mut s: u64 = 0x9e3779b97f4a7c15;
    let mut x = Vec::new();
    for _ in 0..50_000 {
        for c in &per_feat {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            x.push(c[(s % c.len() as u64) as usize]);
        }
    }
    let want = b.predict_with(&x, nf, true, "").unwrap();
    all_engines(&f, &x, &want);
}
