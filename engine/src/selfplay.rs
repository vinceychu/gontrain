//! Self-play. Many games run at once and share one evaluator.
//!
//! A quarter of the moves (DESIGN) get a full noisy search and policy weight 1.
//! The rest get a short quiet search and weight 0, so the short playouts do not
//! train the policy. Full searches also use KataGo's root forced playouts
//! (`k = 2`), root policy temperature 1.03, and policy target pruning: the recorded
//! policy is the root visit distribution minus the forced visits PUCT would not have
//! chosen, with 1-visit children dropped ([`crate::mcts::Searcher::pruned_visits`]).
//! With pruning off the recorded policy is [`crate::mcts::policy_target`] (noise
//! reweighted back out). Fast searches count the visits already in the reused
//! subtree toward their budget (KataGo's visit limit; `--fast-reuse off` restores
//! "add `fast-visits` more"); full searches always add `full-visits` fresh visits.
//! Eyes of the side to move are pruned. Temperature is 1 for
//! the first N²/8 moves and 0 after that.
//!
//! With `--parallel-games` > 1, at most `--threads` worker threads each drive several
//! games: one round gathers a batch of leaves from every game of the worker, sends
//! them in one evaluator call (one socket round trip for `server:`), and hands the
//! heads back. Every record also stores the root's search value and score (GTD1 v2).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::board::{Board, Score, BLACK};
use crate::cli::{self, Args};
use crate::eval::{self, Evaluator};
use crate::features::{self, pack_planes};
use crate::gtd::{self, Record, Writer};
use crate::mcts::{self, SearchOpts, SearchResult, Searcher};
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
    /// Root forced-playout coefficient on full searches (0 = off).
    pub forced_k: f32,
    /// Policy target pruning on full searches (needs `forced_k > 0`).
    pub prune_policy: bool,
    /// Root policy softmax temperature on full searches.
    pub policy_temp: f32,
    /// Fast searches count the reused subtree's visits toward their budget.
    pub fast_reuse: bool,
    /// GTD1 version to write (1 or 2).
    pub gtd_version: u32,
    /// Print a time breakdown.
    pub profile: bool,
}

impl Config {
    /// Defaults of the CLI for a size / game count / evaluator.
    pub fn new(size: usize, games: usize, evaluator: &str) -> Self {
        Self {
            size,
            games,
            komi: 7.5,
            evaluator: evaluator.to_string(),
            threads: 1,
            parallel_games: 1,
            full_visits: 400,
            fast_visits: 80,
            out_dir: PathBuf::from("out"),
            run: "run".into(),
            seed: 1,
            chunk: 8192,
            forced_k: mcts::FORCED_PLAYOUTS_K,
            prune_policy: true,
            policy_temp: mcts::ROOT_POLICY_TEMP,
            fast_reuse: true,
            gtd_version: gtd::VERSION,
            profile: false,
        }
    }
}

pub struct Report {
    pub games: usize,
    pub positions: usize,
    pub black_wins: usize,
    pub white_wins: usize,
    pub draws: usize,
    pub seconds: f64,
    pub files: Vec<PathBuf>,
    /// Positions sent to the evaluator.
    pub evals: u64,
    /// Summed over workers: seconds in tree work (gather + finish + move bookkeeping)
    /// and seconds waiting on the evaluator.
    pub tree_seconds: f64,
    pub eval_seconds: f64,
}

struct Pending {
    planes: Vec<u8>,
    globals: [f32; GLOBALS],
    policy: Vec<f32>,
    stm: u8,
    weight: f32,
    q_value: f32,
    q_score: f32,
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

fn parse_forced(v: Option<&str>) -> Result<f32, String> {
    match v {
        None => Ok(mcts::FORCED_PLAYOUTS_K),
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "on" | "true" | "yes" => Ok(mcts::FORCED_PLAYOUTS_K),
            "off" | "false" | "no" => Ok(0.0),
            x => x
                .parse::<f32>()
                .ok()
                .filter(|k| k.is_finite() && *k >= 0.0)
                .ok_or_else(|| format!("--forced-playouts expects on|off|K, got '{s}'")),
        },
    }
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
    let gtd_version = a.u32("gtd-version", gtd::VERSION)?;
    if !(1..=2).contains(&gtd_version) {
        return Err("--gtd-version must be 1 or 2".into());
    }
    let policy_temp = a.f32("policy-temp", mcts::ROOT_POLICY_TEMP)?;
    if !(policy_temp > 0.0) {
        return Err("--policy-temp must be > 0".into());
    }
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
        forced_k: parse_forced(a.opt("forced-playouts"))?,
        prune_policy: a.bool("prune-policy", true)?,
        policy_temp,
        fast_reuse: a.bool("fast-reuse", true)?,
        gtd_version,
        profile: a.bool("profile", false)?,
    })
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let cfg = config_from_args(argv)?;
    let report = run(&cfg)?;
    print_report(&report);
    if cfg.profile {
        print_profile(&report);
    }
    Ok(())
}

/// One game in progress.
struct GameState {
    board: Board,
    searcher: Searcher,
    rng: Rng,
    pending: Vec<Pending>,
    full: bool,
    opts: SearchOpts,
    searching: bool,
}

impl GameState {
    fn new(cfg: &Config, index: usize) -> Self {
        let seed = cfg
            .seed
            .wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self {
            board: Board::new(cfg.size, cfg.komi),
            searcher: Searcher::new(),
            rng: Rng::new(seed),
            pending: Vec::new(),
            full: false,
            opts: SearchOpts::default(),
            searching: false,
        }
    }

    /// Draw full/fast for the next move and set its search options.
    fn plan_move(&mut self, cfg: &Config, search_threads: usize) {
        self.full = self.rng.uniform() < 0.25;
        let full = self.full;
        self.opts = SearchOpts {
            visits: if full { cfg.full_visits.max(1) } else { cfg.fast_visits.max(1) },
            noise: full,
            prune_eyes: true,
            min_pass_ply: (cfg.size * cfg.size / 2) as u16,
            threads: search_threads,
            batch: 8,
            forced_k: if full { cfg.forced_k } else { 0.0 },
            root_policy_temp: if full { cfg.policy_temp } else { 1.0 },
            count_reused: !full && cfg.fast_reuse,
            ..SearchOpts::default()
        };
    }

    /// Record the position with its search result, then play the chosen move.
    fn complete_move(&mut self, cfg: &Config, result: &SearchResult) -> Result<(), String> {
        let n2 = self.board.n2();
        let pruned = if self.full && cfg.prune_policy && self.opts.forced_k > 0.0 {
            Some(self.searcher.pruned_visits(&self.opts))
        } else {
            None
        };
        let policy = match &pruned {
            Some(v) => mcts::policy_target_from_visits(&result.moves, v, n2),
            None => mcts::policy_target(&result.moves, n2),
        };
        let feat = features::encode(&self.board);
        self.pending.push(Pending {
            planes: pack_planes(&feat.planes),
            globals: feat.globals,
            policy,
            stm: self.board.to_move(),
            weight: if self.full { 1.0 } else { 0.0 },
            q_value: (2.0 * result.winrate - 1.0).clamp(-1.0, 1.0),
            q_score: result.score_lead,
        });
        let temp = if (self.board.moves_played() as usize) < n2 / 8 { 1.0 } else { 0.0 };
        let mv = match pruned {
            Some(v) => {
                let mut moves = result.moves.clone();
                for (m, c) in moves.iter_mut().zip(v) {
                    m.visits = c;
                }
                mcts::select_move(&moves, temp, &mut self.rng)
            }
            None => mcts::select_move(&result.moves, temp, &mut self.rng),
        };
        self.board
            .play(mv)
            .map_err(|e| format!("self-play played illegal move: {}", e.reason()))?;
        self.searcher.advance(mv);
        if result.nodes > 150_000 {
            self.searcher.clear();
        }
        self.searching = false;
        Ok(())
    }

    fn finish(self) -> Finished {
        let score = self.board.score();
        let winner = if score.margin_black > 0.0 {
            1
        } else if score.margin_black < 0.0 {
            -1
        } else {
            0
        };
        let records = self
            .pending
            .into_iter()
            .map(|p| finish_record(&score, p))
            .collect();
        Finished { records, winner }
    }
}

#[derive(Default)]
struct Prof {
    tree_ns: AtomicU64,
    eval_ns: AtomicU64,
    evals: AtomicU64,
}

pub fn run(cfg: &Config) -> Result<Report, String> {
    if !(2..=crate::MAX_BOARD).contains(&cfg.size) {
        return Err("size must be 2..=19".into());
    }
    let threads = cli::clamp_threads(cfg.threads);
    let parallel = cfg.parallel_games.clamp(1, 512).min(cfg.games.max(1));
    // One forward at a time per caller; the workers are the parallelism.
    let eval = eval::open_evaluator(&cfg.evaluator, 1)?;
    let writer = Writer::create_version(&cfg.out_dir, &cfg.run, cfg.size, cfg.chunk, cfg.gtd_version)?;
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
    let prof = Prof::default();
    let started = Instant::now();
    let deliver = |done: Finished| -> Result<(), String> {
        let nrec = done.records.len();
        {
            let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
            for rec in &done.records {
                w.write_record(rec)?;
            }
        }
        let mut t = totals.lock().map_err(|_| "totals lock".to_string())?;
        t.games += 1;
        t.positions += nrec;
        match done.winner {
            1 => t.black_wins += 1,
            -1 => t.white_wins += 1,
            _ => t.draws += 1,
        }
        Ok(())
    };
    let fail = |e: String| {
        if let Ok(mut slot) = error.lock() {
            if slot.is_none() {
                *slot = Some(e);
            }
        }
    };
    if parallel == 1 {
        // One game at a time; the search itself may use several threads.
        let eval = Arc::clone(&eval);
        let r = (|| {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= cfg.games {
                    return Ok(());
                }
                let done = play_game(eval.as_ref(), cfg, i, threads, &prof)?;
                deliver(done)?;
            }
        })();
        if let Err(e) = r {
            fail(e);
        }
    } else {
        let workers = threads.min(parallel);
        std::thread::scope(|scope| {
            for w in 0..workers {
                let slots = parallel / workers + usize::from(w < parallel % workers);
                let eval = Arc::clone(&eval);
                let (next, error, prof, deliver, fail) = (&next, &error, &prof, &deliver, &fail);
                scope.spawn(move || {
                    if let Err(e) = mux_worker(cfg, eval.as_ref(), slots, next, error, prof, deliver) {
                        fail(e);
                    }
                });
            }
        });
    }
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
        evals: prof.evals.load(Ordering::Relaxed),
        tree_seconds: prof.tree_ns.load(Ordering::Relaxed) as f64 * 1e-9,
        eval_seconds: prof.eval_ns.load(Ordering::Relaxed) as f64 * 1e-9,
    })
}

/// Counts every position a search sends to the evaluator.
struct CountingEval<'a> {
    inner: &'a dyn Evaluator,
    prof: &'a Prof,
}

impl Evaluator for CountingEval<'_> {
    fn evaluate(&self, n: usize, planes: &[f32], globals: &[f32]) -> Result<Vec<crate::nn::HeadOut>, String> {
        let t = Instant::now();
        let r = self.inner.evaluate(n, planes, globals);
        self.prof.eval_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.prof.evals.fetch_add((globals.len() / GLOBALS) as u64, Ordering::Relaxed);
        r
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
}

fn play_game(
    eval: &dyn Evaluator,
    cfg: &Config,
    index: usize,
    search_threads: usize,
    prof: &Prof,
) -> Result<Finished, String> {
    let counting = CountingEval { inner: eval, prof };
    let mut g = GameState::new(cfg, index);
    let ev0 = prof.eval_ns.load(Ordering::Relaxed);
    let t = Instant::now();
    while !g.board.game_over() {
        g.plan_move(cfg, search_threads);
        let result = g.searcher.search(&g.board, &counting, &g.opts, &mut g.rng)?;
        g.complete_move(cfg, &result)?;
    }
    let total = t.elapsed().as_nanos() as u64;
    let in_eval = prof.eval_ns.load(Ordering::Relaxed).saturating_sub(ev0);
    prof.tree_ns.fetch_add(total.saturating_sub(in_eval), Ordering::Relaxed);
    Ok(g.finish())
}

fn claim(cfg: &Config, next: &AtomicUsize) -> Option<GameState> {
    let i = next.fetch_add(1, Ordering::Relaxed);
    if i >= cfg.games {
        None
    } else {
        Some(GameState::new(cfg, i))
    }
}

/// Drive `slots` games on this thread. Each round: every game gathers up to one
/// search batch of leaves (finishing moves and games as their searches complete),
/// then all leaves go to the evaluator in one call.
fn mux_worker(
    cfg: &Config,
    eval: &dyn Evaluator,
    slots: usize,
    next: &AtomicUsize,
    error: &Mutex<Option<String>>,
    prof: &Prof,
    deliver: &(dyn Fn(Finished) -> Result<(), String> + Sync),
) -> Result<(), String> {
    let mut games: Vec<Option<GameState>> = (0..slots).map(|_| claim(cfg, next)).collect();
    let mut counts = vec![0usize; slots];
    let mut planes: Vec<f32> = Vec::new();
    let mut globals: Vec<f32> = Vec::new();
    let mut tree_ns = 0u64;
    let mut eval_ns = 0u64;
    let mut evals = 0u64;
    let result = (|| loop {
        if error.lock().map(|e| e.is_some()).unwrap_or(true) {
            return Ok(());
        }
        let t0 = Instant::now();
        planes.clear();
        globals.clear();
        let mut live = false;
        for (slot, count) in games.iter_mut().zip(counts.iter_mut()) {
            *count = 0;
            while let Some(g) = slot.as_mut() {
                if !g.searching {
                    g.plan_move(cfg, 1);
                    g.searcher.begin(&g.board, &g.opts, &mut g.rng);
                    g.searching = true;
                }
                if g.searcher.done() {
                    let r = g.searcher.result(g.board.n());
                    g.complete_move(cfg, &r)?;
                    if g.board.game_over() {
                        let done = slot.take().map(GameState::finish);
                        if let Some(done) = done {
                            deliver(done)?;
                        }
                        *slot = claim(cfg, next);
                    }
                    continue;
                }
                let k = g.searcher.gather(&g.board, &g.opts, &mut planes, &mut globals);
                if k > 0 {
                    *count = k;
                    break;
                }
            }
            live |= slot.is_some();
        }
        if !live {
            return Ok(());
        }
        let t1 = Instant::now();
        tree_ns += (t1 - t0).as_nanos() as u64;
        let total: usize = counts.iter().sum();
        if total == 0 {
            continue;
        }
        let heads = match eval.evaluate(cfg.size, &planes, &globals) {
            Ok(h) if h.len() == total => h,
            Ok(h) => return Err(format!("evaluator returned {} heads for {total}", h.len())),
            Err(e) => return Err(e),
        };
        let t2 = Instant::now();
        eval_ns += (t2 - t1).as_nanos() as u64;
        evals += total as u64;
        let mut off = 0;
        for (slot, &k) in games.iter_mut().zip(counts.iter()) {
            if k == 0 {
                continue;
            }
            if let Some(g) = slot.as_mut() {
                g.searcher.finish(&heads[off..off + k], &g.opts, &mut g.rng);
            }
            off += k;
        }
        tree_ns += t2.elapsed().as_nanos() as u64;
    })();
    prof.tree_ns.fetch_add(tree_ns, Ordering::Relaxed);
    prof.eval_ns.fetch_add(eval_ns, Ordering::Relaxed);
    prof.evals.fetch_add(evals, Ordering::Relaxed);
    result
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
        q_value: p.q_value,
        q_score: p.q_score,
    }
}

fn print_profile(r: &Report) {
    let tot = (r.tree_seconds + r.eval_seconds).max(1e-9);
    println!(
        "profile tree_s {:.2} ({:.0}%)  eval_s {:.2} ({:.0}%)  us_per_eval_tree {:.2}",
        r.tree_seconds,
        100.0 * r.tree_seconds / tot,
        r.eval_seconds,
        100.0 * r.eval_seconds / tot,
        1e6 * r.tree_seconds / (r.evals.max(1) as f64)
    );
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
    println!("evals {}  evals/s {:.1}", r.evals, r.evals as f64 / secs);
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
            parallel_games: parallel,
            full_visits: 6,
            fast_visits: 2,
            out_dir: dir.to_path_buf(),
            run: "smoke".into(),
            seed: 11,
            chunk: 10_000,
            ..Config::new(5, 2, "uniform")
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
    fn v2_records_carry_search_value_and_v1_flag_still_works() {
        let dir = std::env::temp_dir().join(format!("gontrain-sp-v2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = |version: u32, run: &str| Config {
            parallel_games: 3,
            threads: 2,
            full_visits: 12,
            fast_visits: 4,
            out_dir: dir.clone(),
            run: run.into(),
            seed: 21,
            chunk: 10_000,
            gtd_version: version,
            ..Config::new(5, 5, "uniform")
        };
        let r2 = run(&cfg(2, "v2")).unwrap();
        assert_eq!(r2.games, 5, "more games than slots: slots are refilled");
        assert!(r2.evals > 0);
        let mut nonzero = 0;
        for f in &r2.files {
            let l = gtd::load(f).unwrap();
            assert_eq!(l.version, 2);
            for rec in &l.records {
                assert!(rec.q_value.is_finite() && rec.q_value.abs() <= 1.0);
                assert!(rec.q_score.is_finite());
                assert!((rec.policy.iter().sum::<f32>() - 1.0).abs() < 1e-3);
                if rec.q_value != 0.0 || rec.q_score != 0.0 {
                    nonzero += 1;
                }
            }
        }
        assert!(nonzero > 0, "terminal lines move the search value off 0");
        let r1 = run(&cfg(1, "v1")).unwrap();
        let mut pos = 0;
        for f in &r1.files {
            let l = gtd::load(f).unwrap();
            assert_eq!(l.version, 1);
            pos += l.records.len();
            let sz = std::fs::metadata(f).unwrap().len() as usize;
            assert_eq!(sz, 20 + l.records.len() * gtd::record_len(5));
        }
        assert_eq!(pos, r1.positions);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn d_default_fast_reuse() -> bool {
        config_from_args(&[]).unwrap().fast_reuse && !config_from_args(&["--fast-reuse".into(), "off".into()]).unwrap().fast_reuse
    }

    #[test]
    fn cli_flags_parse() {
        let argv: Vec<String> = ["--forced-playouts", "off", "--prune-policy", "off", "--policy-temp", "1.0", "--gtd-version", "1", "--profile"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let c = config_from_args(&argv).unwrap();
        assert_eq!(c.forced_k, 0.0);
        assert!(!c.prune_policy);
        assert_eq!(c.policy_temp, 1.0);
        assert_eq!(c.gtd_version, 1);
        assert!(c.profile);
        assert!(d_default_fast_reuse());
        let d = config_from_args(&[]).unwrap();
        assert_eq!(d.forced_k, mcts::FORCED_PLAYOUTS_K);
        assert!(d.prune_policy);
        assert!((d.policy_temp - 1.03).abs() < 1e-6);
        assert_eq!(d.gtd_version, 2);
        assert!(config_from_args(&["--gtd-version".into(), "3".into()]).is_err());
        assert!(config_from_args(&["--forced-playouts".into(), "x".into()]).is_err());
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
