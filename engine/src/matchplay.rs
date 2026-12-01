//! Match two engines. Colours alternate. The first `--opening-plies` plies
//! (default 2) are sampled from an internal seat's own visit distribution at
//! temperature 1 (a GTP seat never randomises); later plies are the visit argmax.
//!
//! `--paired-openings on` replaces that: the runner itself samples each opening
//! (`--opening-plies` K plies at temperature 1 from a `--opening-visits` search
//! with A's evaluator if A is internal, else B's, else uniformly random legal
//! non-pass non-own-eye moves; an opening with a pass or that ends the game is
//! resampled), and plays it in two games with colours swapped (games 2i and
//! 2i+1; with an odd `--games` the last opening is used once). The opening moves
//! go to both seats through the normal `play` path; no temperature after them.
//! The summary then adds `openings N` and `openings=N` (distinct openings) to the
//! `RESULT` line.
//!
//! `--a` and `--b` are `uniform`, `cpu:net.gtnn`, `server:<socket>` (a GPU eval
//! server, one per net), or `gtp:<command line>`.
//! The summary line is `W-D-L` from A's point of view, then A's score and Elo
//! against B with a 95% normal interval.
//!
//! `--parallel-games P` plays P games at once (one thread each; GTP engines are
//! spawned per thread). It defaults to 32 when a side is `server:` and neither is
//! `gtp:`, else 1. With P = 1 the games are played in order on one shared RNG
//! exactly as before; with P > 1 each game has its own seeded RNG and `game` lines
//! appear in completion order. The summary and `RESULT` line are the same.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::board::{Board, BLACK, PASS};
use crate::cli::{self, Args};
use crate::coord::{self, to_gtp};
use crate::eval::{self, Evaluator};
use crate::mcts::{self, SearchOpts, Searcher};
use crate::rng::Rng;
use crate::VERSION;

pub struct Config {
    pub a: String,
    pub b: String,
    pub size: usize,
    pub games: usize,
    pub visits: u32,
    pub threads: usize,
    pub komi: f32,
    pub seed: u64,
    pub out_dir: PathBuf,
    /// Games played at once (see the module docs).
    pub parallel: usize,
    /// Plies sampled at temperature 1 (by the seat itself; or, with
    /// `paired_openings`, the length of each generated opening).
    pub opening_plies: usize,
    /// Generate each opening in the runner and play it twice, colours swapped.
    pub paired_openings: bool,
    /// Visits of the opening-sampling search (paired openings only).
    pub opening_visits: u32,
}

/// Default `--opening-plies`.
pub const OPENING_PLIES: usize = 2;
/// Default `--opening-visits`.
pub const OPENING_VISITS: u32 = 32;
/// Mixed into `--seed` for the opening generator's own RNG stream.
const OPENING_SEED: u64 = 0x0FE2_11A6_5EED_0001;
/// Resample limit per opening.
const OPENING_TRIES: usize = 200;

/// Default `--parallel-games` for a pair of seat specs.
pub fn default_parallel(a: &str, b: &str) -> usize {
    let gtp = a.starts_with("gtp:") || b.starts_with("gtp:");
    let server = a.starts_with("server:") || b.starts_with("server:");
    if server && !gtp {
        32
    } else {
        1
    }
}

pub struct Report {
    pub games: usize,
    pub a_wins: usize,
    pub b_wins: usize,
    pub draws: usize,
    pub score: f64,
    pub elo: f64,
    pub elo_lo: f64,
    pub elo_hi: f64,
    pub mean_margin_a: f64,
    pub sgfs: Vec<PathBuf>,
    /// Distinct runner-generated openings (0 without `paired_openings`).
    pub openings: usize,
}

enum Choice {
    Move(u16),
    Resign,
}

struct CpuSeat {
    name: String,
    eval: Arc<dyn Evaluator>,
    searcher: Searcher,
}

struct GtpSeat {
    name: String,
    child: Child,
    link: GtpLink<ChildStdout, ChildStdin>,
}

enum Seat {
    Cpu(CpuSeat),
    Gtp(GtpSeat),
}

struct GtpLink<R, W> {
    read: BufReader<R>,
    write: W,
}

impl<R: Read, W: Write> GtpLink<R, W> {
    fn send(&mut self, cmd: &str) -> Result<String, String> {
        writeln!(self.write, "{cmd}").map_err(|e| e.to_string())?;
        self.write.flush().map_err(|e| e.to_string())?;
        read_gtp(&mut self.read)
    }

    fn new_game(&mut self, n: usize, komi: f32) -> Result<(), String> {
        self.send(&format!("boardsize {n}"))?;
        self.send("clear_board")?;
        self.send(&format!("komi {}", fmt_komi(komi)))?;
        Ok(())
    }

    fn play(&mut self, color: u8, n: usize, mv: u16) -> Result<(), String> {
        let c = if color == BLACK { "B" } else { "W" };
        self.send(&format!("play {c} {}", to_gtp(n, mv)))?;
        Ok(())
    }

    fn genmove(&mut self, color: u8, n: usize) -> Result<Choice, String> {
        let c = if color == BLACK { "B" } else { "W" };
        let body = self.send(&format!("genmove {c}"))?;
        let vertex = body.lines().next().unwrap_or("").trim();
        if vertex.eq_ignore_ascii_case("resign") {
            return Ok(Choice::Resign);
        }
        let mv = coord::parse_gtp(n, vertex).ok_or_else(|| format!("gtp: bad vertex '{vertex}'"))?;
        Ok(Choice::Move(mv))
    }
}

impl Seat {
    /// The evaluator of an internal seat.
    fn evaluator(&self) -> Option<Arc<dyn Evaluator>> {
        match self {
            Seat::Cpu(s) => Some(Arc::clone(&s.eval)),
            Seat::Gtp(_) => None,
        }
    }

    fn name(&self) -> &str {
        match self {
            Seat::Cpu(s) => &s.name,
            Seat::Gtp(s) => &s.name,
        }
    }

    fn new_game(&mut self, n: usize, komi: f32) -> Result<(), String> {
        match self {
            Seat::Cpu(s) => {
                s.searcher.clear();
                Ok(())
            }
            Seat::Gtp(s) => s.link.new_game(n, komi),
        }
    }

    fn choose(
        &mut self,
        board: &Board,
        opening: bool,
        visits: u32,
        threads: usize,
        rng: &mut Rng,
    ) -> Result<Choice, String> {
        match self {
            Seat::Cpu(s) => {
                let opts = SearchOpts {
                    visits: visits.max(1),
                    threads: cli::clamp_threads(threads),
                    noise: false,
                    // Same guard rails as self-play: no own-eye filling, no pass in the first half.
                    prune_eyes: true,
                    min_pass_ply: (board.n2() / 2) as u16,
                    batch: mcts::play_batch(),
                    ..SearchOpts::from_env()
                };
                let result = s.searcher.search(board, s.eval.as_ref(), &opts, rng)?;
                let temp = if opening { 1.0 } else { 0.0 };
                let mv = mcts::select_final_move(&result.moves, temp, &opts, rng);
                s.searcher.advance(mv);
                Ok(Choice::Move(mv))
            }
            Seat::Gtp(s) => s.link.genmove(board.to_move(), board.n()),
        }
    }

    fn note(&mut self, color: u8, n: usize, mv: u16) -> Result<(), String> {
        match self {
            Seat::Cpu(s) => {
                s.searcher.advance(mv);
                Ok(())
            }
            Seat::Gtp(s) => s.link.play(color, n, mv),
        }
    }
}

impl Drop for GtpSeat {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn config_from_args(argv: &[String]) -> Result<Config, String> {
    let a = Args::parse(argv)?;
    let sa = a.req("a")?.to_string();
    let sb = a.req("b")?.to_string();
    let parallel = a.usize("parallel-games", default_parallel(&sa, &sb))?.clamp(1, 128);
    Ok(Config {
        a: sa,
        b: sb,
        parallel,
        opening_plies: a.usize("opening-plies", OPENING_PLIES)?,
        paired_openings: a.bool("paired-openings", false)?,
        opening_visits: a.u32("opening-visits", OPENING_VISITS)?,
        size: a.usize("size", 9)?,
        games: a.usize("games", 400)?,
        visits: a.u32("visits", 400)?,
        threads: cli::clamp_threads(a.usize("threads", 1)?),
        komi: a.f32("komi", 7.5)?,
        seed: a.u64("seed", 1)?,
        out_dir: PathBuf::from(a.opt("out").unwrap_or("matches")),
    })
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let cfg = config_from_args(argv)?;
    eprintln!("{}", SearchOpts::from_env().tuning_line());
    let report = run(&cfg)?;
    print_report(&cfg, &report);
    Ok(())
}

pub fn run(cfg: &Config) -> Result<Report, String> {
    if !(2..=crate::MAX_BOARD).contains(&cfg.size) {
        return Err("size must be 2..=19".into());
    }
    if cfg.games == 0 {
        return Err("games must be > 0".into());
    }
    fs::create_dir_all(&cfg.out_dir).map_err(|e| e.to_string())?;
    if cfg.parallel.min(cfg.games) > 1 {
        return run_parallel(cfg);
    }
    let mut a = open_seat(&cfg.a)?;
    let mut b = open_seat(&cfg.b)?;
    let openings = gen_openings(cfg, a.evaluator().or_else(|| b.evaluator()))?;
    let mut rng = Rng::new(cfg.seed);
    let mut a_wins = 0usize;
    let mut b_wins = 0usize;
    let mut draws = 0usize;
    let mut margin_sum = 0.0f64;
    let mut scored = 0usize;
    let mut sgfs = Vec::new();
    for i in 0..cfg.games {
        let a_black = i % 2 == 0;
        let finished = play_one(
            &mut a,
            &mut b,
            cfg,
            cfg.threads,
            a_black,
            openings.get(i / 2).map(Vec::as_slice),
            &mut rng,
        )?;
        match finished.winner {
            Winner::A => a_wins += 1,
            Winner::B => b_wins += 1,
            Winner::Draw => draws += 1,
        }
        if let Some(m) = finished.margin_a {
            margin_sum += m as f64;
            scored += 1;
        }
        let path = cfg.out_dir.join(format!("game_{:03}.sgf", i + 1));
        write_sgf(
            &path,
            cfg.size,
            cfg.komi,
            if a_black { a.name() } else { b.name() },
            if a_black { b.name() } else { a.name() },
            &finished.moves,
            &finished.result_text,
        )?;
        println!(
            "game {} {} {}",
            i + 1,
            finished.result_text,
            winner_char(finished.winner)
        );
        sgfs.push(path);
    }
    Ok(summarize(cfg, a_wins, b_wins, draws, margin_sum, scored, sgfs, &openings))
}

fn summarize(
    cfg: &Config,
    a_wins: usize,
    b_wins: usize,
    draws: usize,
    margin_sum: f64,
    scored: usize,
    sgfs: Vec<PathBuf>,
    openings: &[Vec<u16>],
) -> Report {
    let points = a_wins as f64 + 0.5 * draws as f64;
    let (elo, elo_lo, elo_hi) = elo_interval(points, cfg.games as f64);
    Report {
        games: cfg.games,
        a_wins,
        b_wins,
        draws,
        score: points / cfg.games as f64,
        elo,
        elo_lo,
        elo_hi,
        mean_margin_a: if scored == 0 { 0.0 } else { margin_sum / scored as f64 },
        sgfs,
        openings: openings.iter().collect::<std::collections::BTreeSet<_>>().len(),
    }
}

/// Evaluator shared by every thread for a non-GTP spec. A server gets one
/// connection per game thread so all their batches can be in flight at once.
fn shared_eval(spec: &str, parallel: usize) -> Result<Option<Arc<dyn Evaluator>>, String> {
    if spec.starts_with("gtp:") {
        return Ok(None);
    }
    if let Some(path) = spec.strip_prefix("server:") {
        return Ok(Some(Arc::new(eval::ServerEvaluator::connect_pool(path, parallel)?)));
    }
    Ok(Some(eval::open_evaluator(spec, 1)?))
}

fn seat_for(spec: &str, shared: &Option<Arc<dyn Evaluator>>) -> Result<Seat, String> {
    match shared {
        Some(eval) => Ok(Seat::Cpu(CpuSeat {
            name: eval.name().to_string(),
            eval: Arc::clone(eval),
            searcher: Searcher::new(),
        })),
        None => open_seat(spec),
    }
}

fn run_parallel(cfg: &Config) -> Result<Report, String> {
    let mut parallel = cfg.parallel.min(cfg.games);
    if !cfg.a.starts_with("server:") && !cfg.b.starts_with("server:") {
        // CPU inference runs on the game threads: stay within the thread cap.
        parallel = cli::clamp_threads(parallel);
    }
    let ea = shared_eval(&cfg.a, parallel)?;
    let eb = shared_eval(&cfg.b, parallel)?;
    let openings = gen_openings(cfg, ea.clone().or_else(|| eb.clone()))?;
    let openings = &openings;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Mutex<Vec<Option<(Finished, PathBuf)>>> = Mutex::new((0..cfg.games).map(|_| None).collect());
    let error: Mutex<Option<String>> = Mutex::new(None);
    // A worker's search threads: the game threads are the parallelism.
    let threads = 1;
    std::thread::scope(|scope| {
        for _ in 0..parallel {
            let (ea, eb, next, results, error) = (&ea, &eb, &next, &results, &error);
            scope.spawn(move || {
                let work = || -> Result<(), String> {
                    let mut a = seat_for(&cfg.a, ea)?;
                    let mut b = seat_for(&cfg.b, eb)?;
                    loop {
                        if error.lock().map(|e| e.is_some()).unwrap_or(true) {
                            return Ok(());
                        }
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= cfg.games {
                            return Ok(());
                        }
                        let mut rng = Rng::new(cfg.seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                        let a_black = i % 2 == 0;
                        let opening = openings.get(i / 2).map(Vec::as_slice);
                        let f = play_one(&mut a, &mut b, cfg, threads, a_black, opening, &mut rng)?;
                        let path = cfg.out_dir.join(format!("game_{:03}.sgf", i + 1));
                        write_sgf(
                            &path,
                            cfg.size,
                            cfg.komi,
                            if a_black { a.name() } else { b.name() },
                            if a_black { b.name() } else { a.name() },
                            &f.moves,
                            &f.result_text,
                        )?;
                        {
                            let mut out = std::io::stdout().lock();
                            let _ = writeln!(out, "game {} {} {}", i + 1, f.result_text, winner_char(f.winner));
                        }
                        results.lock().map_err(|_| "results lock".to_string())?[i] = Some((f, path));
                    }
                };
                if let Err(e) = work() {
                    if let Ok(mut slot) = error.lock() {
                        slot.get_or_insert(e);
                    }
                }
            });
        }
    });
    if let Some(e) = error.into_inner().map_err(|_| "error lock".to_string())? {
        return Err(e);
    }
    let (mut a_wins, mut b_wins, mut draws, mut margin_sum, mut scored) = (0, 0, 0, 0.0f64, 0usize);
    let mut sgfs = Vec::with_capacity(cfg.games);
    for r in results.into_inner().map_err(|_| "results lock".to_string())? {
        let (f, path) = r.ok_or_else(|| "a match game did not finish".to_string())?;
        match f.winner {
            Winner::A => a_wins += 1,
            Winner::B => b_wins += 1,
            Winner::Draw => draws += 1,
        }
        if let Some(m) = f.margin_a {
            margin_sum += m as f64;
            scored += 1;
        }
        sgfs.push(path);
    }
    Ok(summarize(cfg, a_wins, b_wins, draws, margin_sum, scored, sgfs, openings))
}

/// The runner-generated openings, one per pair of games (empty unless
/// `paired_openings`). Sampled from `eval` (the first internal seat's evaluator)
/// or, with two GTP seats, uniformly. Its own RNG stream, so the result does not
/// depend on `--parallel-games`.
fn gen_openings(cfg: &Config, eval: Option<Arc<dyn Evaluator>>) -> Result<Vec<Vec<u16>>, String> {
    if !cfg.paired_openings {
        return Ok(Vec::new());
    }
    let mut rng = Rng::new(cfg.seed ^ OPENING_SEED);
    let mut searcher = Searcher::new();
    let mut out = Vec::with_capacity(cfg.games.div_ceil(2));
    for _ in 0..cfg.games.div_ceil(2) {
        let mut tries = 0;
        loop {
            if let Some(o) = sample_opening(cfg, eval.as_deref(), &mut searcher, &mut rng)? {
                out.push(o);
                break;
            }
            tries += 1;
            if tries >= OPENING_TRIES {
                return Err(format!(
                    "paired openings: no {}-ply opening without a pass or game end in {OPENING_TRIES} tries",
                    cfg.opening_plies
                ));
            }
        }
    }
    Ok(out)
}

/// One candidate opening; `None` if it contains a pass or ends the game.
fn sample_opening(
    cfg: &Config,
    eval: Option<&dyn Evaluator>,
    searcher: &mut Searcher,
    rng: &mut Rng,
) -> Result<Option<Vec<u16>>, String> {
    searcher.clear();
    let mut board = Board::new(cfg.size, cfg.komi);
    let mut moves = Vec::with_capacity(cfg.opening_plies);
    for _ in 0..cfg.opening_plies {
        let mv = match eval {
            Some(e) => {
                let opts = SearchOpts {
                    visits: cfg.opening_visits.max(1),
                    threads: 1,
                    noise: false,
                    prune_eyes: true,
                    min_pass_ply: (board.n2() / 2) as u16,
                    batch: mcts::play_batch(),
                    ..SearchOpts::from_env()
                };
                let r = searcher.search(&board, e, &opts, rng)?;
                let mv = mcts::select_move(&r.moves, 1.0, rng);
                searcher.advance(mv);
                mv
            }
            None => {
                let stm = board.to_move();
                let cands: Vec<u16> = (0..board.n2())
                    .filter(|&p| board.is_legal(p as u16) && !board.is_true_eye(p, stm))
                    .map(|p| p as u16)
                    .collect();
                if cands.is_empty() {
                    return Ok(None);
                }
                cands[rng.gen_index(cands.len())]
            }
        };
        if mv == PASS || board.play(mv).is_err() {
            return Ok(None);
        }
        moves.push(mv);
        if board.game_over() {
            return Ok(None);
        }
    }
    Ok(Some(moves))
}

fn winner_char(w: Winner) -> &'static str {
    match w {
        Winner::A => "A",
        Winner::B => "B",
        Winner::Draw => "=",
    }
}

#[derive(Clone, Copy)]
enum Winner {
    A,
    B,
    Draw,
}

struct Finished {
    moves: Vec<u16>,
    result_text: String,
    winner: Winner,
    /// Point margin for A. `None` when the game ended by resignation.
    margin_a: Option<f32>,
}

/// One game. With `opening` (paired openings) its moves are played first, sent to
/// both seats, and no ply is temperature-sampled; otherwise each internal seat
/// samples its own moves among the first `cfg.opening_plies` plies.
fn play_one(
    a: &mut Seat,
    b: &mut Seat,
    cfg: &Config,
    threads: usize,
    a_black: bool,
    opening: Option<&[u16]>,
    rng: &mut Rng,
) -> Result<Finished, String> {
    let (size, komi, visits) = (cfg.size, cfg.komi, cfg.visits);
    a.new_game(size, komi)?;
    b.new_game(size, komi)?;
    let mut board = Board::new(size, komi);
    let mut moves = Vec::new();
    let mut resigned: Option<u8> = None;
    let mut forfeit = false;
    for &mv in opening.unwrap_or(&[]) {
        let color = board.to_move();
        a.note(color, size, mv)?;
        b.note(color, size, mv)?;
        board
            .play(mv)
            .map_err(|e| format!("opening move {} illegal ({})", to_gtp(size, mv), e.reason()))?;
        moves.push(mv);
    }
    let sample_plies = if opening.is_some() { 0 } else { cfg.opening_plies };
    while !board.game_over() {
        let black_turn = board.to_move() == BLACK;
        let (seat, other): (&mut Seat, &mut Seat) = if black_turn == a_black { (a, b) } else { (b, a) };
        let opening = (board.moves_played() as usize) < sample_plies;
        let color = board.to_move();
        match seat.choose(&board, opening, visits, threads, rng)? {
            Choice::Move(mv) if !board.is_legal(mv) => {
                // an engine playing an illegal move (e.g. a different ko rule) forfeits the game
                eprintln!("forfeit: {} played illegal move {}", if color == BLACK { "B" } else { "W" }, to_gtp(size, mv));
                resigned = Some(color);
                forfeit = true;
                break;
            }
            Choice::Move(mv) => {
                other.note(color, size, mv)?;
                board.play(mv).map_err(|e| {
                    format!(
                        "illegal move {} ({})",
                        to_gtp(size, mv),
                        e.reason()
                    )
                })?;
                moves.push(mv);
            }
            Choice::Resign => {
                resigned = Some(color);
                break;
            }
        }
    }
    let (result_text, winner, margin_a) = if let Some(color) = resigned {
        let black_wins = color != BLACK;
        let text = match (black_wins, forfeit) {
            (true, false) => "B+R",
            (false, false) => "W+R",
            (true, true) => "B+F",
            (false, true) => "W+F",
        }
        .to_string();
        let winner = winner_of(a_black, black_wins, false);
        (text, winner, None)
    } else {
        let score = board.score();
        let text = score.gtp_text();
        let black_wins = score.margin_black > 0.0;
        let draw = score.margin_black == 0.0;
        let winner = winner_of(a_black, black_wins, draw);
        let margin_a = if a_black {
            score.margin_black
        } else {
            -score.margin_black
        };
        (text, winner, Some(margin_a))
    };
    Ok(Finished {
        moves,
        result_text,
        winner,
        margin_a,
    })
}

fn winner_of(a_black: bool, black_wins: bool, draw: bool) -> Winner {
    if draw {
        Winner::Draw
    } else if a_black == black_wins {
        Winner::A
    } else {
        Winner::B
    }
}

pub fn print_report(cfg: &Config, r: &Report) {
    let pct = r.score * 100.0;
    let pm = (r.elo - r.elo_lo).abs().max((r.elo_hi - r.elo).abs());
    println!("A {}", cfg.a);
    println!("B {}", cfg.b);
    println!("games {}", r.games);
    println!("W-D-L {}-{}-{}", r.a_wins, r.draws, r.b_wins);
    println!("score {pct:.2}%");
    println!("elo {:.1} ± {:.1}", r.elo, pm);
    println!("elo_ci95 {:.1} {:.1}", r.elo_lo, r.elo_hi);
    println!("mean_margin_a {:.2}", r.mean_margin_a);
    if cfg.paired_openings {
        println!("openings {}", r.openings);
    }
    for p in &r.sgfs {
        println!("sgf {}", p.display());
    }
    // Machine-readable summary (DESIGN.md "Testing protocol"); scripts/loop.sh parses this line.
    let extra = if cfg.paired_openings { format!(" openings={}", r.openings) } else { String::new() };
    println!(
        "RESULT games={} a_wins={} b_wins={} draws={} score={pct:.2} elo={:.1} ci95={pm:.1}{extra}",
        r.games, r.a_wins, r.b_wins, r.draws, r.elo
    );
}

/// Elo of a player who scored `points` (wins + half draws) over `games`, and
/// the 95% normal interval on that Elo. A score of 0 or 1 is clamped so the
/// logit stays finite.
pub fn elo_interval(points: f64, games: f64) -> (f64, f64, f64) {
    if games <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let z = 1.959963984540054;
    let p = (points / games).clamp(1e-6, 1.0 - 1e-6);
    let se = (p * (1.0 - p) / games).sqrt();
    let lo = (p - z * se).clamp(1e-6, 1.0 - 1e-6);
    let hi = (p + z * se).clamp(1e-6, 1.0 - 1e-6);
    (elo_of(p), elo_of(lo), elo_of(hi))
}

fn elo_of(p: f64) -> f64 {
    400.0 * (p / (1.0 - p)).log10()
}

fn open_seat(spec: &str) -> Result<Seat, String> {
    if let Some(cmd) = spec.strip_prefix("gtp:") {
        let (child, link) = spawn_gtp(cmd)?;
        return Ok(Seat::Gtp(GtpSeat {
            name: spec.to_string(),
            child,
            link,
        }));
    }
    let eval = eval::open_evaluator(spec, 1)?;
    let name = eval.name().to_string();
    Ok(Seat::Cpu(CpuSeat {
        name,
        eval,
        searcher: Searcher::new(),
    }))
}

fn spawn_gtp(cmd: &str) -> Result<(Child, GtpLink<ChildStdout, ChildStdin>), String> {
    let argv = split_cmd(cmd);
    if argv.is_empty() {
        return Err("empty gtp command".into());
    }
    let mut child = Command::new(&argv[0])
        .args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", argv[0]))?;
    let stdin = child.stdin.take().ok_or_else(|| "gtp stdin".to_string())?;
    let stdout = child.stdout.take().ok_or_else(|| "gtp stdout".to_string())?;
    Ok((
        child,
        GtpLink {
            read: BufReader::new(stdout),
            write: stdin,
        },
    ))
}

fn read_gtp<R: BufRead>(read: &mut R) -> Result<String, String> {
    let mut first = true;
    let mut ok = true;
    let mut body = String::new();
    loop {
        let mut line = String::new();
        let n = read.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("gtp: unexpected eof".into());
        }
        if line.ends_with('\n') {
            line.pop();
        }
        if line.ends_with('\r') {
            line.pop();
        }
        if line.is_empty() {
            if first {
                continue;
            }
            break;
        }
        if first {
            first = false;
            let (success, rest) = if let Some(rest) = line.strip_prefix('=') {
                (true, rest.trim())
            } else if let Some(rest) = line.strip_prefix('?') {
                (false, rest.trim())
            } else {
                return Err(format!("gtp: bad response '{line}'"));
            };
            ok = success;
            body = strip_id(rest).to_string();
        } else {
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str(&line);
        }
    }
    if ok {
        Ok(body)
    } else if body.is_empty() {
        Err("gtp error".into())
    } else {
        Err(body)
    }
}

fn strip_id(rest: &str) -> &str {
    let rest = rest.trim();
    if let Some((head, tail)) = rest.split_once(|c: char| c.is_whitespace()) {
        if !head.is_empty() && head.bytes().all(|b| b.is_ascii_digit()) {
            return tail.trim();
        }
    }
    rest
}

fn split_cmd(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for c in s.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => cur.push(c),
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn fmt_komi(k: f32) -> String {
    let r = (k * 2.0).round() / 2.0;
    if (r - r.round()).abs() < 1e-4 {
        format!("{}", r.round() as i32)
    } else {
        format!("{r:.1}")
    }
}

fn sgf_escape(s: &str) -> String {
    s.chars().filter(|c| *c != ']' && *c != '\\').collect()
}

fn write_sgf(
    path: &Path,
    size: usize,
    komi: f32,
    black: &str,
    white: &str,
    moves: &[u16],
    result: &str,
) -> Result<(), String> {
    let mut s = format!(
        "(;GM[1]FF[4]CA[UTF-8]AP[gontrain:{VERSION}]SZ[{size}]KM[{}]RU[Chinese]PB[{}]PW[{}]RE[{result}]",
        fmt_komi(komi),
        sgf_escape(black),
        sgf_escape(white),
    );
    for (i, mv) in moves.iter().enumerate() {
        let c = if i % 2 == 0 { 'B' } else { 'W' };
        s.push(';');
        s.push(c);
        s.push('[');
        s.push_str(&coord::to_sgf(size, *mv));
        s.push(']');
    }
    s.push(')');
    s.push('\n');
    fs::write(path, s).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::UniformEvaluator;
    use crate::gtp::{self, Engine};
    use std::os::unix::net::UnixStream;

    #[test]
    fn elo_of_even_match_is_zero() {
        let (e, lo, hi) = elo_interval(20.0, 40.0);
        assert!(e.abs() < 1e-6, "{e}");
        assert!(lo < 0.0 && hi > 0.0, "{lo} {hi}");
        let (e, _, _) = elo_interval(6.0, 10.0);
        let expect = 400.0 * (1.5f64).log10();
        assert!((e - expect).abs() < 1e-6, "{e} vs {expect}");
    }

    #[test]
    fn uniform_match_writes_sgf() {
        let dir = std::env::temp_dir().join(format!("gontrain-match-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let report = run(&Config {
            a: "uniform".into(),
            b: "uniform".into(),
            size: 5,
            games: 2,
            visits: 2,
            threads: 1,
            komi: 7.5,
            seed: 7,
            out_dir: dir.clone(),
            parallel: 1,
            opening_plies: OPENING_PLIES,
            paired_openings: false,
            opening_visits: OPENING_VISITS,
        })
        .unwrap();
        assert_eq!(report.games, 2);
        assert_eq!(report.a_wins + report.b_wins + report.draws, 2);
        assert_eq!(report.sgfs.len(), 2);
        let text = fs::read_to_string(&report.sgfs[0]).unwrap();
        assert!(text.contains("GM[1]"), "{text}");
        assert!(text.contains("SZ[5]"), "{text}");
        assert!(text.contains("RE["), "{text}");
        assert!(text.contains(";B[") || text.contains(";W["), "{text}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gtp_link_plays_our_engine() {
        let (engine_side, client_side) = UnixStream::pair().unwrap();
        let engine_side = engine_side;
        let thr = std::thread::spawn(move || {
            let eval = Arc::new(UniformEvaluator);
            let mut eng = Engine::new(eval, 2, 1, None, 1);
            let reader = BufReader::new(engine_side.try_clone().unwrap());
            gtp::serve(&mut eng, reader, engine_side).unwrap();
        });
        let mut link = GtpLink {
            read: BufReader::new(client_side.try_clone().unwrap()),
            write: client_side,
        };
        link.new_game(5, 7.5).unwrap();
        match link.genmove(BLACK, 5).unwrap() {
            Choice::Move(mv) => {
                assert!(mv == crate::board::PASS || (mv as usize) < 25);
            }
            Choice::Resign => panic!("uniform engine resigned"),
        }
        link.play(crate::board::WHITE, 5, crate::board::PASS).unwrap();
        drop(link);
        thr.join().unwrap();
    }

    #[test]
    fn gpu_gating_two_servers_parallel() {
        use std::os::unix::net::UnixListener;
        let dir = std::env::temp_dir().join(format!("gontrain-match-srv-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sa = dir.join("a.sock");
        let sb = dir.join("b.sock");
        let la = UnixListener::bind(&sa).unwrap();
        let lb = UnixListener::bind(&sb).unwrap();
        std::thread::spawn(move || eval::serve_mock(la, 0.0));
        std::thread::spawn(move || eval::serve_mock(lb, 0.2));
        let a = format!("server:{}", sa.display());
        let b = format!("server:{}", sb.display());
        assert_eq!(default_parallel(&a, &b), 32);
        assert_eq!(default_parallel(&a, "gtp:gnugo"), 1);
        assert_eq!(default_parallel("cpu:x", "cpu:y"), 1);
        let cfg = Config {
            a,
            b,
            size: 5,
            games: 6,
            visits: 16,
            threads: 1,
            komi: 7.5,
            seed: 3,
            out_dir: dir.join("sgf"),
            parallel: 4,
            opening_plies: OPENING_PLIES,
            paired_openings: false,
            opening_visits: OPENING_VISITS,
        };
        let report = run(&cfg).unwrap();
        assert_eq!(report.games, 6);
        assert_eq!(report.a_wins + report.b_wins + report.draws, 6);
        assert_eq!(report.sgfs.len(), 6);
        for (i, p) in report.sgfs.iter().enumerate() {
            assert!(p.ends_with(format!("game_{:03}.sgf", i + 1)));
            let t = fs::read_to_string(p).unwrap();
            assert!(t.contains("PB[server:") && t.contains("SZ[5]"), "{t}");
        }
        // Colours alternate by game index: A is Black in odd-numbered games.
        let g1 = fs::read_to_string(&report.sgfs[0]).unwrap();
        assert!(g1.contains(&format!("PB[server:{}]", sa.display())), "{g1}");
        let _ = fs::remove_dir_all(&dir);
    }

    fn cfg(dir: &Path, a: &str, b: &str, games: usize, parallel: usize) -> Config {
        Config {
            a: a.into(),
            b: b.into(),
            size: 5,
            games,
            visits: 8,
            threads: 1,
            komi: 7.5,
            seed: 11,
            out_dir: dir.to_path_buf(),
            parallel,
            opening_plies: OPENING_PLIES,
            paired_openings: false,
            opening_visits: OPENING_VISITS,
        }
    }

    /// The SGF move list (everything after `RE[...]`).
    fn sgf_moves(p: &Path) -> String {
        let t = fs::read_to_string(p).unwrap();
        let t = t.trim();
        let re = t.find("RE[").unwrap();
        let end = re + t[re..].find(']').unwrap() + 1;
        t[end..].to_string()
    }

    #[test]
    fn default_flags_reproduce_the_games_from_before_paired_openings() {
        // Captured from the engine before --opening-plies / --paired-openings existed
        // (`match --a uniform --b uniform --size 5 --games 3 --visits 8 --seed 11`).
        let seq = [
            ";B[ca];W[ba];B[aa];W[da];B[ea];W[ab];B[bb];W[aa];B[cb];W[db];B[eb];W[ac];B[bc];W[cc];B[dc];W[da];B[db];W[ec];B[ad];W[aa];B[ba];W[ab];B[ac];W[aa];B[ab];W[bd];B[cd];W[dd];B[cc];W[ed];B[ae];W[be];B[ce];W[bd];B[be];W[de];B[];W[])",
            ";B[aa];W[ba];B[ca];W[da];B[ea];W[ab];B[bb];W[aa];B[cb];W[db];B[eb];W[ac];B[bc];W[cc];B[dc];W[da];B[db];W[ec];B[ad];W[aa];B[ba];W[ab];B[ac];W[aa];B[ab];W[bd];B[cd];W[dd];B[cc];W[ed];B[ae];W[be];B[ce];W[bd];B[be];W[de];B[];W[])",
            ";B[ba];W[aa];B[ca];W[da];B[ea];W[ab];B[bb];W[cb];B[db];W[eb];B[da];W[ac];B[bc];W[cc];B[dc];W[ec];B[ad];W[aa];B[ab];W[bd];B[ac];W[cd];B[dd];W[ed];B[ae];W[be];B[ce];W[cb];B[cc];W[bd];B[cd];W[de];B[];W[])",
        ];
        let par = [
            ";B[aa];W[ba];B[ca];W[da];B[ea];W[ab];B[bb];W[aa];B[cb];W[db];B[eb];W[ac];B[bc];W[cc];B[dc];W[da];B[db];W[ec];B[ad];W[aa];B[ba];W[ab];B[ac];W[aa];B[ab];W[bd];B[cd];W[dd];B[cc];W[ed];B[ae];W[be];B[ce];W[bd];B[be];W[de];B[];W[])",
            ";B[aa];W[ba];B[ca];W[da];B[ea];W[ab];B[bb];W[aa];B[cb];W[db];B[eb];W[ac];B[bc];W[cc];B[dc];W[da];B[db];W[ec];B[ad];W[aa];B[ba];W[ab];B[ac];W[aa];B[ab];W[bd];B[cd];W[dd];B[cc];W[ed];B[ae];W[be];B[ce];W[bd];B[be];W[de];B[];W[])",
            ";B[aa];W[ca];B[ba];W[da];B[ea];W[ab];B[bb];W[cb];B[db];W[eb];B[ac];W[ea];B[ab];W[bc];B[cc];W[dc];B[ec];W[db];B[ad];W[bd];B[cd];W[dd];B[ed];W[ae];B[aa];W[ba];B[ab];W[bb];B[ac];W[ad];B[aa];W[ab];B[be];W[ce];B[cc];W[cd];B[de];W[];B[])",
        ];
        let dir = std::env::temp_dir().join(format!("gontrain-match-golden-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for (parallel, want) in [(1usize, &seq), (2, &par)] {
            let out = dir.join(format!("p{parallel}"));
            let r = run(&cfg(&out, "uniform", "uniform", 3, parallel)).unwrap();
            assert_eq!(r.openings, 0);
            for (p, w) in r.sgfs.iter().zip(want.iter()) {
                assert_eq!(sgf_moves(p), *w, "parallel {parallel}: {}", p.display());
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn paired_openings_repeat_with_colours_swapped() {
        use std::os::unix::net::UnixListener;
        let dir = std::env::temp_dir().join(format!("gontrain-match-paired-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("b.sock");
        let l = UnixListener::bind(&sock).unwrap();
        std::thread::spawn(move || eval::serve_mock(l, 0.1));
        let b = format!("server:{}", sock.display());
        let k = 3usize;
        let mut runs = Vec::new();
        for parallel in [1usize, 3] {
            let mut c = cfg(&dir.join(format!("p{parallel}")), "uniform", &b, 5, parallel);
            c.paired_openings = true;
            c.opening_plies = k;
            c.opening_visits = 8;
            let r = run(&c).unwrap();
            assert_eq!(r.games, 5);
            assert!((1..=3).contains(&r.openings), "{}", r.openings);
            let firsts: Vec<Vec<String>> = r
                .sgfs
                .iter()
                .map(|p| {
                    let m = sgf_moves(p);
                    m.split(';').skip(1).take(k).map(str::to_string).collect()
                })
                .collect();
            for (i, f) in firsts.iter().enumerate() {
                assert_eq!(f.len(), k);
                assert!(f.iter().all(|m| !m.ends_with("[]") && !m.ends_with("[])")), "no pass: {f:?}");
                let t = fs::read_to_string(&r.sgfs[i]).unwrap();
                // A is Black in games 2i, B in games 2i + 1.
                let a_black = t.contains("PB[uniform]");
                assert_eq!(a_black, i % 2 == 0, "game {}", i + 1);
            }
            for pair in 0..2 {
                assert_eq!(firsts[2 * pair], firsts[2 * pair + 1], "pair {pair}");
            }
            runs.push(firsts);
        }
        // The openings do not depend on --parallel-games.
        assert_eq!(runs[0], runs[1]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn opening_flags_parse() {
        let argv: Vec<String> = ["--a", "uniform", "--b", "uniform"].iter().map(|s| s.to_string()).collect();
        let c = config_from_args(&argv).unwrap();
        assert_eq!((c.opening_plies, c.paired_openings, c.opening_visits), (2, false, 32));
        let argv: Vec<String> = [
            "--a", "uniform", "--b", "uniform", "--opening-plies", "6", "--paired-openings", "on", "--opening-visits", "64",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let c = config_from_args(&argv).unwrap();
        assert_eq!((c.opening_plies, c.paired_openings, c.opening_visits), (6, true, 64));
    }

    #[test]
    fn split_command_line() {
        assert_eq!(
            split_cmd(r#"gnugo --mode gtp"#),
            vec!["gnugo", "--mode", "gtp"]
        );
        assert_eq!(split_cmd(r#""my engine" --x"#), vec!["my engine", "--x"]);
    }
}
