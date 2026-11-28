//! Self-play. Several games run at once and share one batched evaluator.
//!
//! A quarter of the moves (DESIGN) get a full noisy search and policy weight 1.
//! The rest get a short quiet search and weight 0, so the short playouts do not
//! train the policy. The recorded policy is [`crate::mcts::policy_target`]:
//! the root visit distribution with Dirichlet noise reweighted back out.
//! Eyes of the side to move are pruned. Temperature is 1 for the first N²/8
//! moves and 0 after that.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::board::{Board, Score, BLACK};
use crate::cli::{self, Args};
use crate::eval::{self, Batcher, Evaluator};
use crate::features::{self, pack_planes};
use crate::gtd::{self, Record, Writer};
use crate::mcts::{self, SearchOpts, Searcher};
use crate::rng::Rng;
use crate::GLOBALS;

pub struct Config {
    pub size: usize,
    pub games: usize,
    pub komi: f32,
    pub evaluator: String,
    pub threads: usize,
    pub parallel_games: usize,
    pub full_visits: u32,
    pub fast_visits: u32,
    pub out_dir: PathBuf,
    pub run: String,
    pub seed: u64,
    pub chunk: usize,
}

pub struct Report {
    pub games: usize,
    pub positions: usize,
    pub black_wins: usize,
    pub white_wins: usize,
    pub draws: usize,
    pub seconds: f64,
    pub files: Vec<PathBuf>,
}

struct Pending {
    planes: Vec<u8>,
    globals: [f32; GLOBALS],
    policy: Vec<f32>,
    stm: u8,
    weight: f32,
}

struct Finished {
    records: Vec<Record>,
    winner: i8,
}

struct Totals {
    games: usize,
    positions: usize,
    black_wins: usize,
    white_wins: usize,
    draws: usize,
}

pub fn config_from_args(argv: &[String]) -> Result<Config, String> {
    let a = Args::parse(argv)?;
    let seed = if a.has("seed") {
        a.u64("seed", 1)?
    } else {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1)
    };
    Ok(Config {
        size: a.usize("size", 9)?,
        games: a.usize("games", 1)?,
        komi: a.f32("komi", 7.5)?,
        evaluator: a.opt("evaluator").unwrap_or("uniform").to_string(),
        threads: cli::clamp_threads(a.usize("threads", 1)?),
        parallel_games: a.usize("parallel-games", 1)?.clamp(1, 512),
        full_visits: a.u32("full-visits", 400)?,
        fast_visits: a.u32("fast-visits", 80)?,
        out_dir: PathBuf::from(a.opt("out").unwrap_or("out")),
        run: a.opt("run").unwrap_or("run").to_string(),
        seed,
        chunk: a.usize("chunk", 8192)?,
    })
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let cfg = config_from_args(argv)?;
    let report = run(&cfg)?;
    print_report(&report);
    Ok(())
}

pub fn run(cfg: &Config) -> Result<Report, String> {
    if !(2..=crate::MAX_BOARD).contains(&cfg.size) {
        return Err("size must be 2..=19".into());
    }
    let threads = cli::clamp_threads(cfg.threads);
    // Game workers mostly wait on the evaluator. With the GPU server many concurrent games
    // are needed to fill a batch, so allow up to 512; with a CPU/uniform evaluator the game
    // threads do the inference themselves, so keep them at the CPU thread cap.
    let gpu = cfg.evaluator.starts_with("server:");
    let cap = if gpu { 512 } else { threads.max(cli::clamp_threads(cfg.parallel_games)) };
    let parallel = cfg.parallel_games.clamp(1, cap).min(cfg.games.max(1));
    let search_threads = if parallel > 1 { 1 } else { threads };
    // One forward at a time per caller. Game workers (or search workers) are
    // the parallelism; nesting more threads here would blow the cap of 8.
    let inner = eval::open_evaluator(&cfg.evaluator, 1)?;
    let eval: Arc<dyn Evaluator> = if parallel > 1 {
        // GPU: several smaller batches in flight (the server re-merges them) beat one big serial one.
        Arc::new(Batcher::new(inner, parallel, if gpu { (parallel / 4).clamp(8, 128) } else { 32 }))
    } else {
        inner
    };
    let writer = Writer::create(&cfg.out_dir, &cfg.run, cfg.size, cfg.chunk)?;
    let writer = Mutex::new(writer);
    let totals = Mutex::new(Totals {
        games: 0,
        positions: 0,
        black_wins: 0,
        white_wins: 0,
        draws: 0,
    });
    let error: Mutex<Option<String>> = Mutex::new(None);
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    let games = cfg.games;
    std::thread::scope(|scope| {
        for _ in 0..parallel {
            let eval = Arc::clone(&eval);
            let writer = &writer;
            let totals = &totals;
            let error = &error;
            let next = &next;
            scope.spawn(move || {
                loop {
                    if error.lock().ok().and_then(|e| e.clone()).is_some() {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= games {
                        break;
                    }
                    let seed = cfg
                        .seed
                        .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    match play_game(eval.as_ref(), cfg, seed, search_threads) {
                        Ok(done) => {
                            let nrec = done.records.len();
                            let write = (|| {
                                let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                                for rec in &done.records {
                                    w.write_record(rec)?;
                                }
                                Ok::<(), String>(())
                            })();
                            if let Err(e) = write {
                                if let Ok(mut slot) = error.lock() {
                                    if slot.is_none() {
                                        *slot = Some(e);
                                    }
                                }
                                break;
                            }
                            if let Ok(mut t) = totals.lock() {
                                t.games += 1;
                                t.positions += nrec;
                                match done.winner {
                                    1 => t.black_wins += 1,
                                    -1 => t.white_wins += 1,
                                    _ => t.draws += 1,
                                }
                            }
                        }
                        Err(e) => {
                            if let Ok(mut slot) = error.lock() {
                                if slot.is_none() {
                                    *slot = Some(e);
                                }
                            }
                            break;
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = error.lock().ok().and_then(|e| e.clone()) {
        return Err(e);
    }
    let mut writer = writer.into_inner().map_err(|_| "writer lock".to_string())?;
    writer.flush()?;
    let totals = totals.into_inner().map_err(|_| "totals lock".to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    Ok(Report {
        games: totals.games,
        positions: totals.positions,
        black_wins: totals.black_wins,
        white_wins: totals.white_wins,
        draws: totals.draws,
        seconds,
        files: writer.files.clone(),
    })
}

fn play_game(
    eval: &dyn Evaluator,
    cfg: &Config,
    seed: u64,
    search_threads: usize,
) -> Result<Finished, String> {
    let mut board = Board::new(cfg.size, cfg.komi);
    let mut searcher = Searcher::new();
    let mut rng = Rng::new(seed);
    let mut pending = Vec::new();
    let full_visits = cfg.full_visits.max(1);
    let fast_visits = cfg.fast_visits.max(1);
    let temp_plies = board.n2() / 8;
    while !board.game_over() {
        let full = rng.uniform() < 0.25;
        let opts = SearchOpts {
            visits: if full { full_visits } else { fast_visits },
            noise: full,
            prune_eyes: true,
            min_pass_ply: (board.n2() / 2) as u16,
            threads: search_threads,
            batch: 8,
            ..SearchOpts::default()
        };
        let result = searcher.search(&board, eval, &opts, &mut rng)?;
        let feat = features::encode(&board);
        pending.push(Pending {
            planes: pack_planes(&feat.planes),
            globals: feat.globals,
            policy: mcts::policy_target(&result.moves, board.n2()),
            stm: board.to_move(),
            weight: if full { 1.0 } else { 0.0 },
        });
        let temp = if (board.moves_played() as usize) < temp_plies {
            1.0
        } else {
            0.0
        };
        let mv = mcts::select_move(&result.moves, temp, &mut rng);
        board
            .play(mv)
            .map_err(|e| format!("self-play played illegal move: {}", e.reason()))?;
        searcher.advance(mv);
        if result.nodes > 150_000 {
            searcher.clear();
        }
    }
    let score = board.score();
    let winner = if score.margin_black > 0.0 {
        1
    } else if score.margin_black < 0.0 {
        -1
    } else {
        0
    };
    let records = pending
        .into_iter()
        .map(|p| finish_record(&score, p))
        .collect();
    Ok(Finished { records, winner })
}

fn finish_record(score: &Score, p: Pending) -> Record {
    let margin = score.margin_for(p.stm);
    let value = if margin > 0.0 {
        1.0
    } else if margin < 0.0 {
        -1.0
    } else {
        0.0
    };
    let ownership = score
        .owner
        .iter()
        .map(|&o| if p.stm == BLACK { o } else { -o })
        .collect();
    Record {
        planes: p.planes,
        globals: p.globals,
        policy: p.policy,
        value,
        score: margin,
        ownership,
        weight: p.weight,
    }
}

pub fn print_report(r: &Report) {
    let secs = r.seconds.max(1e-9);
    let games_s = r.games as f64 / secs;
    let pos_s = r.positions as f64 / secs;
    let avg = if r.games == 0 {
        0.0
    } else {
        r.positions as f64 / r.games as f64
    };
    let decided = (r.black_wins + r.white_wins) as f64;
    let b_rate = if r.games == 0 {
        0.0
    } else {
        100.0 * r.black_wins as f64 / r.games as f64
    };
    let w_rate = if r.games == 0 {
        0.0
    } else {
        100.0 * r.white_wins as f64 / r.games as f64
    };
    println!(
        "games {}  positions {}  seconds {secs:.2}",
        r.games, r.positions
    );
    println!("games/s {games_s:.3}  positions/s {pos_s:.1}  avg_length {avg:.2}");
    println!(
        "black {0} ({b_rate:.1}%)  white {1} ({w_rate:.1}%)  draws {2}",
        r.black_wins, r.white_wins, r.draws
    );
    let _ = decided;
    for f in &r.files {
        println!("wrote {}", f.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::unpack_planes;
    use crate::gtd;

    fn tiny(dir: &std::path::Path, parallel: usize) -> Report {
        run(&Config {
            size: 5,
            games: 2,
            komi: 7.5,
            evaluator: "uniform".into(),
            threads: 1,
            parallel_games: parallel,
            full_visits: 6,
            fast_visits: 2,
            out_dir: dir.to_path_buf(),
            run: "smoke".into(),
            seed: 11,
            chunk: 10_000,
        })
        .unwrap()
    }

    fn assert_chunk(report: &Report) {
        assert_eq!(report.games, 2);
        assert!(report.positions > 0);
        let mut n = 0usize;
        for f in &report.files {
            let loaded = gtd::load(f).unwrap();
            assert_eq!(loaded.n, 5);
            assert_eq!(loaded.c, 12);
            assert_eq!(loaded.g, 5);
            for rec in &loaded.records {
                n += 1;
                assert_eq!(rec.planes.len(), gtd::plane_bytes(5));
                assert_eq!(rec.policy.len(), 26);
                assert_eq!(rec.ownership.len(), 25);
                let sum: f32 = rec.policy.iter().sum();
                assert!((sum - 1.0).abs() < 1e-3, "policy sum {sum}");
                assert!(rec.weight == 0.0 || rec.weight == 1.0);
                assert!(rec.value == 1.0 || rec.value == -1.0 || rec.value == 0.0);
                assert!(rec.ownership.iter().all(|o| *o == -1 || *o == 0 || *o == 1));
                let planes = unpack_planes(&rec.planes, 5);
                assert!(planes.iter().all(|v| *v == 0.0 || *v == 1.0));
                assert!(planes[..25].iter().all(|v| *v == 1.0));
                assert!(rec.globals.iter().all(|g| g.is_finite()));
                assert!((rec.globals[4] - 1.0).abs() < 1e-6);
            }
        }
        assert_eq!(n, report.positions);
    }

    #[test]
    fn uniform_selfplay_roundtrip() {
        let dir = std::env::temp_dir().join(format!("gontrain-sp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let report = tiny(&dir, 1);
        assert_chunk(&report);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_games_batch_across_games() {
        let dir = std::env::temp_dir().join(format!("gontrain-sp-par-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let report = tiny(&dir, 2);
        assert_chunk(&report);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
