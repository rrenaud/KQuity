//! Benchmarks the tree-inference engines against LightGBM's C API on real
//! states, after checking every engine is bit-identical to LightGBM.
//!
//!   cargo run --release -p forest-compiled --bin forest-bench -- \
//!       --csv '../tests/benchmark_events_*.csv.gz' --symmetry-augment

use anyhow::{bail, Result};
use clap::Parser;
use forest::engines::{Order, Quant4, Reference, Wide};
use forest::Forest;
use forest_compiled as fc;
use kq::lgb::Booster;
use rayon::prelude::*;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = fc::MODEL_PATH)]
    model: String,
    #[arg(long, default_value = "../tests/benchmark_events_*.csv.gz")]
    csv: String,
    #[arg(long)]
    symmetry_augment: bool,
    /// timing repetitions (best is reported)
    #[arg(long, default_value_t = 3)]
    reps: usize,
    /// only LightGBM, codegen, hybrid and the best lockstep engine
    #[arg(long)]
    only_codegen: bool,
    /// also time the slow reference interpreter
    #[arg(long)]
    reference: bool,
}

type Engine<'a> = Box<dyn Fn(&[f32], &mut [f64]) + Sync + 'a>;

fn best<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn shuffled(x: &[f32], nf: usize, seed: u64) -> Vec<f32> {
    let n = x.len() / nf;
    let mut idx: Vec<usize> = (0..n).collect();
    let mut s = seed;
    for i in (1..n).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        idx.swap(i, (s % (i as u64 + 1)) as usize);
    }
    idx.iter().flat_map(|&i| x[i * nf..(i + 1) * nf].iter().copied()).collect()
}

fn main() -> Result<()> {
    let a = Args::parse();
    let f = Forest::from_file(&a.model)?;
    if !fc::matches(&f) {
        bail!("{} is not the model compiled into forest-compiled ({}); rebuild with KQ_FOREST_MODEL", a.model, fc::MODEL_PATH);
    }
    let lgb = Booster::from_file(&a.model)?;
    let mut m = kq::materialize_csv::fast_materialize(&a.csv, 0.0, None, false)?;
    if a.symmetry_augment {
        m.symmetry_augment();
    }
    let nf = m.nf;
    assert_eq!(nf, f.num_features);
    let n = m.len();
    let q4n = Quant4::new(&f, Order::Native)?;
    let q4h = Quant4::new(&f, Order::HotDfs)?;
    let q4b = Quant4::new(&f, Order::Bfs)?;
    let wn = Wide::new(&f, Order::Native)?;
    let wh = Wide::new(&f, Order::HotDfs)?;
    let (nb, lb) = q4h.bytes();
    let depth_mean: f64 = f.trees.iter().map(|t| t.max_depth() as f64).sum::<f64>() / f.trees.len() as f64;
    eprintln!(
        "model: {} trees, {} internal nodes, mean max depth {:.1}; quant4 nodes {} KB + leaves {} KB; wide nodes {} KB; {} states x {} features",
        f.trees.len(), f.num_nodes(), depth_mean, nb / 1024, lb / 1024, wh.nodes.len() * 16 / 1024, n, nf
    );

    let reference = Reference { f: &f };
    let mut engines: Vec<(&'static str, Engine)> = vec![
        ("lightgbm C API (1 thread)", Box::new(|x: &[f32], o: &mut [f64]| o.copy_from_slice(&lgb.predict_with(x, nf, true, "num_threads=1").unwrap()))),
        ("wide f32 nodes, native order", Box::new(|x: &[f32], o: &mut [f64]| wn.predict_raw(x, o))),
        ("wide f32 nodes, hot-DFS order", Box::new(|x: &[f32], o: &mut [f64]| wh.predict_raw(x, o))),
        ("quant4, native order, row-major", Box::new(|x: &[f32], o: &mut [f64]| q4n.predict_raw(x, o))),
        ("quant4, hot-DFS, row-major", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw(x, o))),
        ("quant4, BFS, row-major", Box::new(|x: &[f32], o: &mut [f64]| q4b.predict_raw(x, o))),
        ("quant4, hot-DFS, tree-major B=64", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_blocked::<64>(x, o))),
        ("quant4, hot-DFS, tree-major B=256", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_blocked::<256>(x, o))),
        ("quant4, lockstep B=64 K=4", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_lockstep::<64, 4>(x, o))),
        ("quant4, lockstep B=64 K=8", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_lockstep::<64, 8>(x, o))),
        ("quant4, lockstep B=256 K=8", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_lockstep::<256, 8>(x, o))),
        ("quant4, lockstep B=64 K=16", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_lockstep::<64, 16>(x, o))),
        ("quant4, lockstep+early-exit B=64 K=8", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_lockstep_early::<64, 8>(x, o))),
        ("quant4, AVX-512 16 lanes B=64", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_avx512::<64>(x, o))),
        ("quant4, AVX-512 16 lanes B=256", Box::new(|x: &[f32], o: &mut [f64]| q4h.predict_raw_avx512::<256>(x, o))),
        ("codegen plain, row-major", Box::new(|x: &[f32], o: &mut [f64]| {
            for (r, o) in x.chunks_exact(nf).zip(o.iter_mut()) { *o = fc::plain::predict_raw_row(r) }
        })),
        ("codegen hot+cold, row-major", Box::new(|x: &[f32], o: &mut [f64]| {
            for (r, o) in x.chunks_exact(nf).zip(o.iter_mut()) { *o = fc::hot::predict_raw_row(r) }
        })),
        ("codegen plain, tree-major B=128", Box::new(|x: &[f32], o: &mut [f64]| fc::plain::predict_raw_block(x, o))),
        ("codegen hot+cold, tree-major B=128", Box::new(|x: &[f32], o: &mut [f64]| fc::hot::predict_raw_block(x, o))),
    ];
    macro_rules! hybrid {
        ($m:ident, $d:expr) => {
            engines.push((concat!("hybrid D=", $d, ", row-major"), Box::new(|x: &[f32], o: &mut [f64]| {
                for (r, o) in x.chunks_exact(nf).zip(o.iter_mut()) { *o = fc::$m::predict_raw_row(r) }
            })));
            engines.push((concat!("hybrid D=", $d, ", tree-major B=128"), Box::new(|x: &[f32], o: &mut [f64]| fc::$m::predict_raw_block(x, o))));
        };
    }
    hybrid!(hybrid0, 0);
    hybrid!(hybrid2, 2);
    hybrid!(hybrid4, 4);
    hybrid!(hybrid6, 6);
    hybrid!(hybrid8, 8);
    if a.only_codegen {
        engines.retain(|(n, _)| n.contains("1 thread") || n.contains("codegen") || n.contains("hybrid") || n.contains("lockstep+early"));
    }
    if a.reference {
        engines.insert(1, ("reference interpreter (LightGBM logic)", Box::new(|x: &[f32], o: &mut [f64]| {
            for (r, o) in x.chunks_exact(nf).zip(o.iter_mut()) { *o = reference.predict_raw_row(r) }
        })));
    }

    // ---- correctness: raw scores and probabilities, bit for bit
    let want_raw = lgb.predict_with(&m.features, nf, true, "")?;
    let want_p = lgb.predict(&m.features, nf)?;
    let mut got = vec![0f64; n];
    for x in [&m.features, &shuffled(&m.features, nf, 1)] {
        let want_raw = if std::ptr::eq(x, &m.features) { want_raw.clone() } else { lgb.predict_with(x, nf, true, "")? };
        for (name, e) in engines.iter().chain(std::iter::once(&("reference interpreter (LightGBM logic)", Box::new(|x: &[f32], o: &mut [f64]| {
            for (r, o) in x.chunks_exact(nf).zip(o.iter_mut()) { *o = reference.predict_raw_row(r) }
        }) as Engine))) {
            got.fill(f64::NAN);
            e(x, &mut got);
            let bad = got.iter().zip(&want_raw).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            if bad > 0 {
                bail!("{name}: {bad} of {n} raw scores differ from LightGBM");
            }
        }
    }
    let p: Vec<f64> = want_raw.iter().map(|&r| f.transform(r)).collect();
    let bad = p.iter().zip(&want_p).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    if bad > 0 {
        bail!("{bad} probabilities differ from LightGBM after the sigmoid");
    }
    eprintln!("avx512f: {}", forest::simd::available());
    eprintln!("all engines bit-identical to LightGBM (raw scores, game order + shuffled; probabilities)\n");

    // ---- single-thread batch throughput
    let xs = shuffled(&m.features, nf, 2);
    println!("## Single thread, whole batch ({n} rows), ns/row\n");
    println!("| engine | game order | shuffled | speedup vs LightGBM (game order) |");
    println!("|---|---:|---:|---:|");
    let mut base = 0.0;
    for (i, (name, e)) in engines.iter().enumerate() {
        let t1 = best(a.reps, || e(&m.features, &mut got)) * 1e9 / n as f64;
        let t2 = best(a.reps, || e(&xs, &mut got)) * 1e9 / n as f64;
        if i == 0 {
            base = t1;
        }
        println!("| {name} | {t1:.0} | {t2:.0} | {:.1}x |", base / t1);
    }

    // ---- multi-thread
    let nt = rayon::current_num_threads();
    println!("\n## {nt} threads, whole batch, ns/row (game order)\n");
    println!("| engine | ns/row | speedup vs LightGBM |");
    println!("|---|---:|---:|");
    let t_lgb = best(a.reps, || got.copy_from_slice(&lgb.predict_with(&m.features, nf, true, "").unwrap())) * 1e9 / n as f64;
    println!("| lightgbm C API (OpenMP, {nt} threads) | {t_lgb:.0} | 1.0x |");
    let par = |e: &(dyn Fn(&[f32], &mut [f64]) + Sync), got: &mut [f64]| {
        m.features.par_chunks(4096 * nf).zip(got.par_chunks_mut(4096)).for_each(|(x, o)| e(x, o));
    };
    for (name, e) in engines.iter().skip(1) {
        if !(name.contains("tree-major") || name.contains("hot-DFS, row-major") || name.contains("B=64 K=8") || name.contains("AVX-512") || name.contains("early")) {
            continue;
        }
        let t = best(a.reps, || par(e.as_ref(), &mut got)) * 1e9 / n as f64;
        println!("| {name} (rayon) | {t:.0} | {:.1}x |", t_lgb / t);
    }

    // ---- per-game calls (export-like small batches)
    let mut bounds = vec![0usize];
    for i in 1..n {
        if m.game_ids[i] != m.game_ids[i - 1] {
            bounds.push(i);
        }
    }
    bounds.push(n);
    let ng = bounds.len() - 1;
    println!("\n## One call per game ({ng} calls, {:.0} rows each on average), us/call\n", n as f64 / ng as f64);
    println!("| engine | us/call | speedup vs LightGBM |");
    println!("|---|---:|---:|");
    let per_game = |e: &dyn Fn(&[f32], &mut [f64]), got: &mut [f64]| {
        for w in bounds.windows(2) {
            e(&m.features[w[0] * nf..w[1] * nf], &mut got[w[0]..w[1]]);
        }
    };
    let t_lgb_g = best(a.reps, || {
        for w in bounds.windows(2) {
            let p = lgb.predict_with(&m.features[w[0] * nf..w[1] * nf], nf, true, "").unwrap();
            got[w[0]..w[1]].copy_from_slice(&p);
        }
    }) * 1e6 / ng as f64;
    println!("| lightgbm C API (default threads) | {t_lgb_g:.1} | 1.0x |");
    for (name, e) in engines.iter() {
        if !(name.contains("1 thread") || name.contains("tree-major") || name.contains("hot-DFS, row-major") || name.contains("B=64 K=8") || name.contains("AVX-512 16 lanes B=64") || name.contains("row-major") && name.contains("codegen")) {
            continue;
        }
        let t = best(a.reps, || per_game(e.as_ref(), &mut got)) * 1e6 / ng as f64;
        println!("| {name} | {t:.1} | {:.1}x |", t_lgb_g / t);
    }

    // ---- single-row latency
    let k = n.min(20000);
    println!("\n## Single-row calls ({k} rows, shuffled), ns/row\n");
    println!("| engine | ns/row |");
    println!("|---|---:|");
    let mut one = [0f64; 1];
    let t = best(a.reps.min(3), || {
        for r in xs[..k * nf].chunks_exact(nf) {
            one.copy_from_slice(&lgb.predict_with(r, nf, true, "num_threads=1").unwrap());
        }
    }) * 1e9 / k as f64;
    println!("| lightgbm C API (PredictForMat, 1 row) | {t:.0} |");
    for (name, e) in engines.iter().skip(1) {
        if !(name.contains("hot-DFS, row-major") || name.contains("AVX-512 16 lanes B=64") || name.contains("codegen") && name.contains("row-major")) {
            continue;
        }
        let t = best(a.reps, || {
            for r in xs[..k * nf].chunks_exact(nf) {
                e(r, &mut one);
                std::hint::black_box(&one);
            }
        }) * 1e9 / k as f64;
        println!("| {name} | {t:.0} |");
    }
    Ok(())
}
