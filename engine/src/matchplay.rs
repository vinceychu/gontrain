//! Match two engines. Colours alternate. The first two plies are sampled from
//! the visit distribution at temperature 1; later plies are the visit argmax.
//!
//! `--a` and `--b` are `uniform`, `cpu:net.gtnn`, or `gtp:<command line>`.
//! The summary line is `W-D-L` from A's point of view, then A's score and Elo
//! against B with a 95% normal interval.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;

use crate::board::{Board, BLACK};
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
                    batch: 8,
                    ..SearchOpts::default()
                };
                let result = s.searcher.search(board, s.eval.as_ref(), &opts, rng)?;
                let temp = if opening { 1.0 } else { 0.0 };
                let mv = mcts::select_move(&result.moves, temp, rng);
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
    Ok(Config {
        a: a.req("a")?.to_string(),
        b: a.req("b")?.to_string(),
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
    let mut a = open_seat(&cfg.a)?;
    let mut b = open_seat(&cfg.b)?;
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
            cfg.size,
            cfg.komi,
            cfg.visits,
            cfg.threads,
            a_black,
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
            match finished.winner {
                Winner::A => "A",
                Winner::B => "B",
                Winner::Draw => "=",
            }
        );
        sgfs.push(path);
    }
    let points = a_wins as f64 + 0.5 * draws as f64;
    let (elo, elo_lo, elo_hi) = elo_interval(points, cfg.games as f64);
    Ok(Report {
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
    })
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

fn play_one(
    a: &mut Seat,
    b: &mut Seat,
    size: usize,
    komi: f32,
    visits: u32,
    threads: usize,
    a_black: bool,
    rng: &mut Rng,
) -> Result<Finished, String> {
    a.new_game(size, komi)?;
    b.new_game(size, komi)?;
    let mut board = Board::new(size, komi);
    let mut moves = Vec::new();
    let mut resigned: Option<u8> = None;
    while !board.game_over() {
        let black_turn = board.to_move() == BLACK;
        let (seat, other): (&mut Seat, &mut Seat) = if black_turn == a_black { (a, b) } else { (b, a) };
        let opening = board.moves_played() < 2;
        let color = board.to_move();
        match seat.choose(&board, opening, visits, threads, rng)? {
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
        let text = if black_wins { "B+R" } else { "W+R" }.to_string();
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
    for p in &r.sgfs {
        println!("sgf {}", p.display());
    }
    // Machine-readable summary (DESIGN.md "Testing protocol"); scripts/loop.sh parses this line.
    println!(
        "RESULT games={} a_wins={} b_wins={} draws={} score={pct:.2} elo={:.1} ci95={pm:.1}",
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
    fn split_command_line() {
        assert_eq!(
            split_cmd(r#"gnugo --mode gtp"#),
            vec!["gnugo", "--mode", "gtp"]
        );
        assert_eq!(split_cmd(r#""my engine" --x"#), vec!["my engine", "--x"]);
    }
}
