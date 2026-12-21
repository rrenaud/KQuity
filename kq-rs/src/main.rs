use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use kq::lgb::{Booster, Dataset, Params};
use kq::winmodel::WinModel;
use kq::{codec, events, export, materialize_csv, metrics, npy, quality, Materialized};
use rayon::prelude::*;
use std::collections::HashSet;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "kq", about = "KQuity pipeline in Rust: codec, features, LightGBM train/predict")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct Source {
    /// CSV(.gz) glob (fast_materialize path)
    #[arg(long, conflicts_with = "bin")]
    csv: Option<String>,
    /// packed games file(s), .kqg or legacy .bin (codec path); several are round-robin interleaved + deduped
    #[arg(long, num_args = 1..)]
    bin: Vec<String>,
    /// probability of dropping each eligible state
    #[arg(long, default_value_t = 0.0)]
    drop: f64,
    /// RNG seed for state dropping (codec path; the CSV path always uses 42)
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// use at most this many games (after holdout exclusion)
    #[arg(long)]
    max_games: Option<usize>,
    /// append Blue/Gold-swapped copies of every state
    #[arg(long)]
    symmetry_augment: bool,
    /// append the 2 difficulty-adjusted berry counts (blue, gold): 54 features
    #[arg(long)]
    berry_difficulty: bool,
    /// per-map hole weights for --berry-difficulty ({"map_day": [12 numbers], ...}); default is the
    /// generic berry_difficulty_weights.json.  A CatBoost --model brings its own weights.
    #[arg(long)]
    berry_weights: Option<String>,
    /// append the 6 game-history columns (60 features); set from the model, not a flag
    #[arg(skip)]
    history: bool,
}

/// Make the source match a model's feature layout (CatBoost models take 54 or 60 features).
fn prepare_source(src: &mut Source, model: Option<&WinModel>) -> Result<()> {
    if let Some(m) = model {
        src.history = m.history()?;
        let wants = m.berry_difficulty()?;
        if wants && !src.berry_difficulty {
            src.berry_difficulty = true;
        } else if !wants && src.berry_difficulty {
            bail!("--berry-difficulty gives 54 features, but this model takes {}", m.num_features()?);
        }
    }
    Ok(())
}

#[derive(Subcommand)]
enum Cmd {
    /// CSV(.gz) events -> packed games file (.kqg, v2), optionally round-robin sharded
    Encode {
        #[arg(long)]
        csv: String,
        #[arg(long)]
        out: String,
        /// write N shards as OUT/shard_NNN.kqg instead of a single file
        #[arg(long)]
        shards: Option<usize>,
    },
    /// Events -> feature matrix as .npy (OUT_{states,labels,game_ids,timestamps}.npy)
    Materialize {
        #[command(flatten)]
        src: Source,
        #[arg(long)]
        out: String,
    },
    /// Train the win-probability model (LightGBM binary, as in combined_scaling_experiment)
    Train {
        #[command(flatten)]
        src: Source,
        /// tournament holdout (.kqg/.bin): its games are excluded from training and it is evaluated (symmetry-augmented)
        #[arg(long)]
        holdout: Option<String>,
        #[arg(long, default_value_t = 100)]
        leaves: usize,
        #[arg(long, default_value_t = 100)]
        trees: usize,
        #[arg(long)]
        threads: Option<usize>,
        /// extra LightGBM params, e.g. --param learning_rate=0.05
        #[arg(long = "param")]
        params: Vec<String>,
        #[arg(long)]
        out: String,
        #[arg(long)]
        metrics_json: Option<String>,
    },
    /// Evaluate a model (eval_metrics suites) on materialized data
    Eval {
        #[arg(long)]
        model: String,
        #[command(flatten)]
        src: Source,
        #[arg(long)]
        json: Option<String>,
    },
    /// Predict P(blue wins) for every state; writes OUT_pred.npy plus game_ids/timestamps/labels
    Predict {
        #[arg(long)]
        model: String,
        #[command(flatten)]
        src: Source,
        #[arg(long)]
        out: String,
    },
    /// Export per-game prediction timelines (export_predictions.py JSON format)
    Export {
        #[arg(long)]
        model: String,
        /// CSV partitions glob
        #[arg(long, default_value = "unfiltered_partitioned/gameevents_*.csv.gz")]
        csv: String,
        #[arg(long, num_args = 1..)]
        game_ids: Vec<i64>,
        /// chapter JSON file ({"chapters": [{"game_id": ...}]})
        #[arg(long)]
        chapters: Option<String>,
        #[arg(long)]
        counterfactuals: bool,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, short)]
        output: String,
    },
    /// CSV(.gz) events -> 69 game-quality features (OUT_quality_{features,game_ids}.npy)
    QualityFeatures {
        #[arg(long)]
        csv: String,
        #[arg(long)]
        out: String,
    },
    /// Score games with quality model(s) (averaged if several); one CSV line per game
    QualityScore {
        #[arg(long, num_args = 1..)]
        model: Vec<String>,
        /// CSV glob; files are scored in parallel
        #[arg(long)]
        csv: String,
        #[arg(long)]
        out: String,
        /// threshold.json from train-quality / train_quality_classifier.py
        #[arg(long)]
        thresholds: Option<String>,
        #[arg(long, default_value_t = 99)]
        threshold_pct: u32,
    },
    /// Train the game-quality classifier (train_quality_classifier.py single run)
    TrainQuality {
        /// negatives: unfiltered CSV glob (training)
        #[arg(long)]
        unfiltered: String,
        /// unfiltered CSV glob for pass-rate evaluation
        #[arg(long)]
        unfiltered_eval: String,
        /// positives: logged-in CSV glob
        #[arg(long)]
        logged_in: String,
        /// tournament CSV glob (anchors the thresholds)
        #[arg(long)]
        tournament: String,
        #[arg(long, default_value_t = 16000)]
        size: usize,
        /// train N bootstrap-bagged models (80% samples, seeds 0..N); 0 = single model
        #[arg(long, default_value_t = 0)]
        bags: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// output directory for quality_model*.mdl and threshold.json
        #[arg(long, default_value = "quality_cache")]
        out_dir: String,
    },
}

fn threads(t: Option<usize>) -> usize {
    t.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16))
}

fn load_entries(bins: &[String]) -> Result<Vec<codec::Entry>> {
    let sources = bins.iter().map(|b| codec::read_packed(b)).collect::<Result<Vec<_>>>()?;
    Ok(if sources.len() == 1 { sources.into_iter().next().unwrap() } else { kq::interleave_dedup(&sources) })
}

fn materialize(src: &Source, exclude: &HashSet<i64>) -> Result<Materialized> {
    if let Some(p) = &src.berry_weights {
        kq::state::set_berry_difficulty_weights(kq::state::parse_berry_weights(&std::fs::read_to_string(p)?)?);
    }
    let mut m = if let Some(csv) = &src.csv {
        if src.seed != 42 {
            bail!("the CSV path always uses seed 42 (as fast_materialize does)");
        }
        if !exclude.is_empty() {
            bail!("--holdout exclusion is only supported with --bin");
        }
        if src.history {
            bail!("this model takes the game-history columns, which only the --bin (codec) path computes");
        }
        materialize_csv::fast_materialize(csv, src.drop, src.max_games, src.berry_difficulty)?
    } else {
        if src.bin.is_empty() {
            bail!("need --csv or --bin");
        }
        let mut all = load_entries(&src.bin)?;
        all.retain(|(g, _)| !exclude.contains(&(*g as i64)));
        if let Some(mg) = src.max_games {
            all.truncate(mg);
        }
        let refs: Vec<(u32, &[u8])> = all.iter().map(|(g, d)| (*g, d.as_slice())).collect();
        codec::materialize_entries(&refs, src.drop, src.seed, src.berry_difficulty, src.history)
    };
    if src.symmetry_augment {
        m.symmetry_augment();
    }
    Ok(m)
}

fn save_materialized(m: &Materialized, prefix: &str) -> Result<()> {
    npy::write(&format!("{prefix}_states.npy"), &m.features, &[m.len(), m.nf])?;
    npy::write(&format!("{prefix}_labels.npy"), &m.labels, &[m.len()])?;
    npy::write(&format!("{prefix}_game_ids.npy"), &m.game_ids, &[m.len()])?;
    npy::write(&format!("{prefix}_timestamps.npy"), &m.timestamps, &[m.len()])?;
    Ok(())
}

fn n_games(ids: &[i64]) -> usize {
    ids.iter().collect::<HashSet<_>>().len()
}

fn print_metrics(m: &metrics::AllMetrics) {
    let s = &m.standard;
    eprintln!(
        "  log_loss={:.4} brier={:.4} auc={:.4} acc={:.4} ece={:.4} egg_inv={:.4} sym_dev={:.4} ({} states, {} games)",
        s.log_loss, s.brier_score, s.auc_roc, s.accuracy, m.calibration.ece, m.kq.egg_inversion_rate, m.kq.symmetry_deviation, m.n_samples, m.n_games
    );
}

fn quality_feats(name: &str, glob: &str) -> Result<quality::QualityFeatures> {
    let t = Instant::now();
    let q = quality::compute_quality_features(glob)?;
    eprintln!("  {name}: {} games ({:.1}s)", q.game_ids.len(), t.elapsed().as_secs_f64());
    Ok(q)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Encode { csv, out, shards } => {
            let t = Instant::now();
            let g = events::read_csv_games(&csv, None)?;
            let (entries, rejected) = codec::encode_grouped(&g);
            match shards {
                None => {
                    let skipped = codec::write_packed(&entries, &out)?;
                    if !skipped.is_empty() {
                        eprintln!("  Warning: {} games skipped (payload > 65535 bytes)", skipped.len());
                    }
                }
                Some(n) => {
                    std::fs::create_dir_all(&out)?;
                    let mut buckets: Vec<Vec<codec::Entry>> = (0..n).map(|_| Vec::new()).collect();
                    for (i, e) in entries.iter().enumerate() {
                        buckets[i % n].push(e.clone());
                    }
                    for (i, b) in buckets.iter().enumerate() {
                        if !b.is_empty() {
                            codec::write_packed(b, &format!("{out}/shard_{i:03}.kqg"))?;
                        }
                    }
                }
            }
            eprintln!("encoded {} games, rejected {} in {:.2}s", entries.len(), rejected, t.elapsed().as_secs_f64());
        }
        Cmd::Materialize { src, out } => {
            let t = Instant::now();
            let m = materialize(&src, &HashSet::new())?;
            save_materialized(&m, &out)?;
            eprintln!("materialized {} states from {} games in {:.2}s", m.len(), n_games(&m.game_ids), t.elapsed().as_secs_f64());
        }
        Cmd::Train { src, holdout, leaves, trees, threads: th, params: extra, out, metrics_json } => {
            let t0 = Instant::now();
            let hold = match &holdout {
                Some(h) => {
                    let e = codec::read_packed(h)?;
                    let refs: Vec<(u32, &[u8])> = e.iter().map(|(g, d)| (*g, d.as_slice())).collect();
                    let mut m = codec::materialize_entries(&refs, 0.0, 42, src.berry_difficulty, src.history);
                    m.symmetry_augment();
                    eprintln!("holdout: {} states (symmetry-augmented) from {} games", m.len(), n_games(&m.game_ids));
                    Some(m)
                }
                None => None,
            };
            let exclude: HashSet<i64> = hold.as_ref().map(|m| m.game_ids.iter().copied().collect()).unwrap_or_default();
            let t = Instant::now();
            let m = materialize(&src, &exclude)?;
            eprintln!("train: {} states from {} games, materialized in {:.2}s", m.len(), n_games(&m.game_ids), t.elapsed().as_secs_f64());
            let mut params = Params::new()
                .set("num_leaves", leaves)
                .set("objective", "binary")
                .set("metric", "binary_logloss")
                .set("boosting", "gbdt")
                .set("verbose", -1)
                .set("num_threads", threads(th));
            for kv in &extra {
                let (k, v) = kv.split_once('=').context("--param expects key=value")?;
                params = params.set(k, v);
            }
            let t = Instant::now();
            let labels: Vec<f32> = m.labels.iter().map(|&l| l as f32).collect();
            let ds = Dataset::from_mat(&m.features, m.nf, &labels, &params, None)?;
            let booster = Booster::train(&params, &ds, trees, None, None)?;
            drop(ds);
            eprintln!("trained {leaves} leaves x {trees} trees in {:.2}s", t.elapsed().as_secs_f64());
            booster.save(&out)?;
            eprintln!("saved {out}");
            if let Some(h) = hold {
                let pred = |x: &[f32]| booster.predict(x, h.nf).unwrap();
                let mt = metrics::evaluate(&pred, &h.features, &h.labels, &h.timestamps, &h.game_ids);
                print_metrics(&mt);
                if let Some(p) = metrics_json {
                    std::fs::write(&p, serde_json::to_string_pretty(&serde_json::json!({
                        "n_games": n_games(&m.game_ids), "n_states": m.len(), "num_leaves": leaves, "num_trees": trees,
                        "seed": src.seed, "drop": src.drop, "elapsed_s": t0.elapsed().as_secs_f64(), "metrics": mt,
                    }))?)?;
                }
            }
        }
        Cmd::Eval { model, mut src, json } => {
            let b = WinModel::from_file(&model)?;
            prepare_source(&mut src, Some(&b))?;
            let m = materialize(&src, &HashSet::new())?;
            let pred = |x: &[f32]| b.predict(x, m.nf).unwrap();
            let mt = metrics::evaluate(&pred, &m.features, &m.labels, &m.timestamps, &m.game_ids);
            print_metrics(&mt);
            if let Some(p) = json {
                std::fs::write(&p, serde_json::to_string_pretty(&mt)?)?;
            }
        }
        Cmd::Predict { model, mut src, out } => {
            let b = WinModel::from_file(&model)?;
            prepare_source(&mut src, Some(&b))?;
            let m = materialize(&src, &HashSet::new())?;
            let t = Instant::now();
            let p = b.predict(&m.features, m.nf)?;
            eprintln!("predicted {} states in {:.2}s", p.len(), t.elapsed().as_secs_f64());
            npy::write(&format!("{out}_pred.npy"), &p, &[p.len()])?;
            npy::write(&format!("{out}_labels.npy"), &m.labels, &[m.len()])?;
            npy::write(&format!("{out}_game_ids.npy"), &m.game_ids, &[m.len()])?;
            npy::write(&format!("{out}_timestamps.npy"), &m.timestamps, &[m.len()])?;
        }
        Cmd::Export { model, csv, mut game_ids, chapters, counterfactuals, name, output } => {
            if let Some(ch) = &chapters {
                let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(ch)?)?;
                for c in v["chapters"].as_array().context("chapters")? {
                    game_ids.push(c["game_id"].as_i64().context("game_id")?);
                }
            }
            let wanted: HashSet<i64> = game_ids.iter().copied().collect();
            if wanted.is_empty() {
                bail!("need --game-ids or --chapters");
            }
            let b = WinModel::from_file(&model)?;
            let g = events::read_csv_games_filtered(&csv, &wanted)?;
            let missing = wanted.len() - g.order.len();
            if missing > 0 {
                eprintln!("Warning: {missing} games not found");
            }
            let mut ids = g.order.clone();
            ids.sort_unstable();
            let results: Vec<_> = ids
                .par_iter()
                .map(|gid| (gid, export::export_game(&g.games[gid], &b, counterfactuals)))
                .collect();
            let mut games = serde_json::Map::new();
            let mut gol = serde_json::Map::new();
            for (gid, r) in results {
                match r {
                    Ok(Some((preds, g_on_l))) => {
                        games.insert(gid.to_string(), serde_json::Value::Array(preds));
                        gol.insert(gid.to_string(), serde_json::Value::Bool(g_on_l));
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("Warning: game {gid} failed: {e}"),
                }
            }
            eprintln!("Generated predictions for {} games", games.len());
            let model_name = name.unwrap_or_else(|| std::path::Path::new(&model).file_stem().unwrap().to_string_lossy().into_owned());
            let out = serde_json::json!({
                "name": model_name, "model_path": model,
                "exported_at": format!("{:?}", std::time::SystemTime::now()),
                "games": games, "gold_on_left": gol,
            });
            if let Some(d) = std::path::Path::new(&output).parent() {
                if !d.as_os_str().is_empty() {
                    std::fs::create_dir_all(d)?;
                }
            }
            std::fs::write(&output, serde_json::to_string_pretty(&out)?)?;
            eprintln!("Saved to {output}");
        }
        Cmd::QualityFeatures { csv, out } => {
            let t = Instant::now();
            let q = quality::compute_quality_features(&csv)?;
            let n = q.game_ids.len();
            npy::write(&format!("{out}_quality_features.npy"), &q.features, &[n, quality::NUM_QUALITY_FEATURES])?;
            npy::write(&format!("{out}_quality_game_ids.npy"), &q.game_ids, &[n])?;
            eprintln!("{csv}: {} games streamed, {n} with gamestart+victory ({:.2}s)", q.games_streamed, t.elapsed().as_secs_f64());
        }
        Cmd::QualityScore { model, csv, out, thresholds, threshold_pct } => {
            let t = Instant::now();
            let boosters = model.iter().map(|m| Booster::from_file(m)).collect::<Result<Vec<_>>>()?;
            let files = events::glob_sorted(&csv)?;
            let per_file: Vec<Result<(Vec<i64>, Vec<f64>)>> = files
                .par_iter()
                .map(|f| {
                    let q = quality::compute_quality_features(&f.to_string_lossy())?;
                    let mut s = vec![0f64; q.game_ids.len()];
                    for b in &boosters {
                        for (acc, p) in s.iter_mut().zip(b.predict(&q.features, quality::NUM_QUALITY_FEATURES)?) {
                            *acc += p / boosters.len() as f64;
                        }
                    }
                    Ok((q.game_ids, s))
                })
                .collect();
            let mut w = String::from("game_id,quality_score\n");
            let mut all = Vec::new();
            for r in per_file {
                let (ids, s) = r?;
                for (g, p) in ids.iter().zip(&s) {
                    w.push_str(&format!("{g},{p}\n"));
                }
                all.extend(s);
            }
            std::fs::write(&out, w)?;
            eprintln!("scored {} games from {} files in {:.1}s -> {out}", all.len(), files.len(), t.elapsed().as_secs_f64());
            if let Some(tp) = thresholds {
                let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tp)?)?;
                let th = v[format!("threshold_{threshold_pct}")].as_f64().context("threshold key")?;
                let pass = all.iter().filter(|&&s| s >= th).count();
                eprintln!("pass rate at threshold {th:.4}: {:.1}% ({pass} games)", 100.0 * pass as f64 / all.len().max(1) as f64);
            }
        }
        Cmd::TrainQuality { unfiltered, unfiltered_eval, logged_in, tournament, size, bags, seed, out_dir } => {
            const NQ: usize = quality::NUM_QUALITY_FEATURES;
            eprintln!("computing quality features...");
            let (unf, unf_eval, li, tour) = (
                quality_feats("unfiltered", &unfiltered)?, quality_feats("unfiltered_eval", &unfiltered_eval)?,
                quality_feats("logged_in", &logged_in)?, quality_feats("tournament", &tournament)?,
            );
            let tids: HashSet<i64> = tour.game_ids.iter().copied().collect();
            let take = |q: &quality::QualityFeatures| -> Vec<f64> {
                let mut v = Vec::new();
                for (i, g) in q.game_ids.iter().enumerate() {
                    if v.len() / NQ >= size {
                        break;
                    }
                    if !tids.contains(g) {
                        v.extend_from_slice(&q.features[i * NQ..(i + 1) * NQ]);
                    }
                }
                v
            };
            let (neg, pos) = (take(&unf), take(&li));
            let (nn, np_) = (neg.len() / NQ, pos.len() / NQ);
            eprintln!("training sets: unfiltered={nn} logged-in={np_}");
            // Stratified 80/20 split (seeded shuffle per class; not sklearn's exact permutation).
            let mut rng = kq::pyrand::PyRandom::numpy_legacy(seed as u32);
            let split = |n: usize, rng: &mut kq::pyrand::PyRandom| {
                let p = rng.numpy_permutation(n);
                let nval = (n as f64 * 0.2).ceil() as usize;
                (p[nval..].to_vec(), p[..nval].to_vec())
            };
            let (ntr, nva) = split(nn, &mut rng);
            let (ptr, pva) = split(np_, &mut rng);
            let gather = |idx: &[usize], src: &[f64], y: f32, x: &mut Vec<f64>, l: &mut Vec<f32>| {
                for &i in idx {
                    x.extend_from_slice(&src[i * NQ..(i + 1) * NQ]);
                    l.push(y);
                }
            };
            let (mut xtr, mut ytr, mut xva, mut yva) = (vec![], vec![], vec![], vec![]);
            gather(&ntr, &neg, 0.0, &mut xtr, &mut ytr);
            gather(&ptr, &pos, 1.0, &mut xtr, &mut ytr);
            gather(&nva, &neg, 0.0, &mut xva, &mut yva);
            gather(&pva, &pos, 1.0, &mut xva, &mut yva);
            let params = Params::new()
                .set("objective", "binary").set("metric", "auc").set("num_leaves", 127)
                .set("min_child_samples", 75).set("learning_rate", 0.05).set("verbose", -1);
            std::fs::create_dir_all(&out_dir)?;
            let n_models = bags.max(1);
            let mut models = Vec::new();
            for b in 0..n_models {
                let (bx, by) = if bags > 0 {
                    // External bagging: 80% bootstrap sample, seed-derived like the Python script.
                    let mut r = kq::pyrand::PyRandom::new(seed + b as u64 + 1_000_000);
                    let n = ytr.len();
                    let k = (n as f64 * 0.8) as usize;
                    let (mut bx, mut by) = (Vec::with_capacity(k * NQ), Vec::with_capacity(k));
                    for _ in 0..k {
                        let i = ((r.random() * n as f64) as usize).min(n - 1);
                        bx.extend_from_slice(&xtr[i * NQ..(i + 1) * NQ]);
                        by.push(ytr[i]);
                    }
                    (bx, by)
                } else {
                    (xtr.clone(), ytr.clone())
                };
                let p = params.clone().set("seed", seed + b as u64);
                let dtr = Dataset::from_mat(&bx, NQ, &by, &p, None)?;
                let dva = Dataset::from_mat(&xva, NQ, &yva, &p, Some(&dtr))?;
                let m = Booster::train(&p, &dtr, 500, Some(&dva), Some(20))?;
                let path = if bags > 0 { format!("{out_dir}/quality_model_bag{b}.mdl") } else { format!("{out_dir}/quality_model.mdl") };
                m.save(&path)?;
                eprintln!("  model {b}: best_iteration={} -> {path}", m.best_iteration);
                models.push(m);
            }
            let score = |x: &[f64]| -> Vec<f64> {
                let mut s = vec![0f64; x.len() / NQ];
                for m in &models {
                    for (a, p) in s.iter_mut().zip(m.predict(x, NQ).unwrap()) {
                        *a += p / models.len() as f64;
                    }
                }
                s
            };
            let yv: Vec<f64> = yva.iter().map(|&v| v as f64).collect();
            let pv = score(&xva);
            eprintln!("validation: auc={:.4} log_loss={:.4}", metrics::auc(&pv, &yv), metrics::log_loss(&pv, &yv));
            let (ts, us, ls) = (score(&tour.features), score(&unf_eval.features), score(&li.features));
            let mut th = serde_json::Map::new();
            for recall in [0.99, 0.95] {
                let t = kq::percentile(&ts, 100.0 * (1.0 - recall));
                let pct = (recall * 100.0).round() as i64;
                let rate = |s: &[f64]| s.iter().filter(|&&v| v >= t).count() as f64 / s.len().max(1) as f64;
                eprintln!("at {pct}% tournament recall: threshold={t:.4}  unfiltered pass {:.1}%  logged-in pass {:.1}%", 100.0 * rate(&us), 100.0 * rate(&ls));
                th.insert(format!("threshold_{pct}"), serde_json::json!(t));
            }
            std::fs::write(format!("{out_dir}/threshold.json"), serde_json::to_string(&th)?)?;
            eprintln!("saved {out_dir}/threshold.json");
        }
    }
    Ok(())
}
