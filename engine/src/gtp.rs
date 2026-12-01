//! GTP for Sabaki, GoGui, and Lizzie.
//!
//! Responses follow GTP version 2: `=` / `?`, optional numeric id, then a body,
//! terminated by a blank line. `lz-analyze` and `kata-analyze` stream `info`
//! lines until the next command when an interval is set (Sabaki's contract).
//! A library [`Engine::command`] call is one search and one complete response,
//! which is what a scripted session needs.
//!
//! Kata `info` lines use a float winrate in `[0, 1]` and `scoreLead`. Leela
//! lines use winrate and prior as integers in `0..=10000`. `pv` is last on the
//! line. Ownership is from the side to move (`+1` own), one float per point,
//! row-major from the top left.

use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::board::{Board, BLACK, WHITE};
use crate::cli::{self, Args};
use crate::coord::{self, to_gtp};
use crate::eval::Evaluator;
use crate::game::{self, Game};
use crate::mcts::{self, MoveStat, SearchOpts, SearchResult, Searcher};
use crate::rng::Rng;
use crate::VERSION;

const COMMANDS: &[&str] = &[
    "protocol_version",
    "name",
    "version",
    "known_command",
    "list_commands",
    "quit",
    "boardsize",
    "clear_board",
    "komi",
    "play",
    "genmove",
    "undo",
    "showboard",
    "final_score",
    "fixed_handicap",
    "set_free_handicap",
    "place_free_handicap",
    "time_settings",
    "time_left",
    "lz-analyze",
    "kata-analyze",
    "lz-genmove_analyze",
    "kata-genmove_analyze",
    "gontrain-ownership",
];

pub enum CommandResult {
    Empty,
    Reply { id: Option<u32>, ok: bool, body: String },
    Quit { id: Option<u32> },
}

pub struct Engine {
    game: Game,
    eval: Arc<dyn Evaluator>,
    searcher: Searcher,
    rng: Rng,
    visits: u32,
    threads: usize,
    /// Fixed seconds per move from `--time`. `None` means visit-capped search.
    move_time: Option<f64>,
    main_time: f64,
    byo: f64,
    byo_stones: u32,
    time_configured: bool,
    left_b: Option<(f64, u32)>,
    left_w: Option<(f64, u32)>,
}

impl Engine {
    pub fn new(
        eval: Arc<dyn Evaluator>,
        visits: u32,
        threads: usize,
        move_time: Option<f64>,
        seed: u64,
    ) -> Self {
        Self {
            game: Game::new(9, 7.5),
            eval,
            searcher: Searcher::new(),
            rng: Rng::new(seed),
            visits: visits.max(1),
            threads: cli::clamp_threads(threads),
            move_time,
            main_time: 0.0,
            byo: 0.0,
            byo_stones: 0,
            time_configured: false,
            left_b: None,
            left_w: None,
        }
    }

    pub fn game(&self) -> &Game {
        &self.game
    }

    pub fn command(&mut self, line: &str) -> CommandResult {
        let Some((id, cmd, args)) = parse_line(line) else {
            return CommandResult::Empty;
        };
        match self.dispatch(&cmd, &args) {
            Ok(Dispatch::Empty) => CommandResult::Reply {
                id,
                ok: true,
                body: String::new(),
            },
            Ok(Dispatch::Text(body)) => CommandResult::Reply { id, ok: true, body },
            Ok(Dispatch::Quit) => CommandResult::Quit { id },
            Err(body) => CommandResult::Reply { id, ok: false, body },
        }
    }

    fn dispatch(&mut self, cmd: &str, args: &[String]) -> Result<Dispatch, String> {
        let cmd = cmd.to_ascii_lowercase();
        match cmd.as_str() {
            "protocol_version" => Ok(Dispatch::Text("2".into())),
            "name" => Ok(Dispatch::Text("Gontrain".into())),
            "version" => Ok(Dispatch::Text(VERSION.into())),
            "known_command" => {
                let name = args.first().map(|s| s.as_str()).unwrap_or("");
                Ok(Dispatch::Text(if known(name) { "true" } else { "false" }.into()))
            }
            "list_commands" => Ok(Dispatch::Text(COMMANDS.join("\n"))),
            "quit" => Ok(Dispatch::Quit),
            "boardsize" => self.boardsize(args),
            "clear_board" => {
                self.game.clear();
                self.searcher.clear();
                self.left_b = None;
                self.left_w = None;
                Ok(Dispatch::Empty)
            }
            "komi" => {
                let k = args
                    .first()
                    .ok_or_else(|| "komi not specified".to_string())?
                    .parse::<f32>()
                    .map_err(|_| "bad komi".to_string())?;
                if !k.is_finite() {
                    return Err("bad komi".into());
                }
                self.game.set_komi(k);
                Ok(Dispatch::Empty)
            }
            "play" => self.play_cmd(args),
            "genmove" => self.genmove_cmd(args, false, false),
            "undo" => {
                self.game.undo()?;
                self.searcher.clear();
                Ok(Dispatch::Empty)
            }
            "showboard" => Ok(Dispatch::Text(showboard(self.game.board()))),
            "final_score" => Ok(Dispatch::Text(self.game.board().score().gtp_text())),
            "fixed_handicap" => self.fixed_handicap(args),
            "set_free_handicap" | "place_free_handicap" => self.free_handicap(args),
            "time_settings" => self.time_settings(args),
            "time_left" => self.time_left(args),
            "lz-analyze" => self.analyze_cmd(args, false, false),
            "kata-analyze" => self.analyze_cmd(args, true, false),
            "lz-genmove_analyze" => self.genmove_cmd(args, false, true),
            "kata-genmove_analyze" => self.genmove_cmd(args, true, true),
            "gontrain-ownership" => {
                let (result, _) = self.think()?;
                Ok(Dispatch::Text(fmt_ownership(&result.ownership)))
            }
            _ => Err("unknown command".into()),
        }
    }

    fn boardsize(&mut self, args: &[String]) -> Result<Dispatch, String> {
        let n = args
            .first()
            .ok_or_else(|| "boardsize not specified".to_string())?
            .parse::<usize>()
            .map_err(|_| "unacceptable size".to_string())?;
        if !(2..=crate::MAX_BOARD).contains(&n) {
            return Err("unacceptable size".into());
        }
        self.game.set_size(n);
        self.searcher.clear();
        Ok(Dispatch::Empty)
    }

    fn play_cmd(&mut self, args: &[String]) -> Result<Dispatch, String> {
        if args.len() < 2 {
            return Err("syntax error".into());
        }
        let color = game::parse_color(&args[0]).ok_or_else(|| "syntax error".to_string())?;
        let n = self.game.board().n();
        let mv = game::parse_vertex(n, &args[1]).ok_or_else(|| "syntax error".to_string())?;
        match self.game.play_as(color, mv) {
            Ok(()) => {
                self.searcher.advance(mv);
                Ok(Dispatch::Empty)
            }
            Err(reason) => Err(format!("illegal move: {reason}")),
        }
    }

    fn genmove_cmd(&mut self, args: &[String], kata: bool, report: bool) -> Result<Dispatch, String> {
        let color = match args.first() {
            Some(s) => game::parse_color(s).ok_or_else(|| "syntax error".to_string())?,
            None => self.game.board().to_move(),
        };
        if self.game.board().to_move() != color {
            return Err("illegal move: color".into());
        }
        if self.game.board().game_over() {
            return Err("game over".into());
        }
        let rest: &[String] = if args.is_empty() { &[] } else { &args[1..] };
        let an = parse_analyze_args(rest)?;
        let (result, opts) = self.think()?;
        let n = self.game.board().n();
        let mv = mcts::select_final_move(&result.moves, 0.0, &opts, &mut self.rng);
        self.searcher.advance(mv);
        self.game
            .play(mv)
            .map_err(|e| format!("illegal move: {}", e.reason()))?;
        let vertex = to_gtp(n, mv);
        if report {
            let mut body = info_lines_only(&result, n, kata, an.max_moves);
            if an.ownership {
                if !body.is_empty() {
                    body.push('\n');
                }
                body.push_str("ownership ");
                body.push_str(&fmt_ownership(&result.ownership));
            }
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str("play ");
            body.push_str(&vertex);
            Ok(Dispatch::Text(body))
        } else {
            Ok(Dispatch::Text(vertex))
        }
    }

    fn analyze_cmd(&mut self, args: &[String], kata: bool, _gen: bool) -> Result<Dispatch, String> {
        let an = parse_analyze_args(args)?;
        if let Some(c) = an.color {
            if c != self.game.board().to_move() {
                return Err("turn mismatch".into());
            }
        }
        let (result, _) = self.think()?;
        Ok(Dispatch::Text(info_block(
            self.game.board(),
            &result,
            kata,
            an.ownership,
            an.max_moves,
        )))
    }

    fn fixed_handicap(&mut self, args: &[String]) -> Result<Dispatch, String> {
        let n = args
            .first()
            .ok_or_else(|| "syntax error".to_string())?
            .parse::<usize>()
            .map_err(|_| "syntax error".to_string())?;
        let pts = self.game.place_fixed_handicap(n)?;
        self.searcher.clear();
        let n = self.game.board().n();
        let text = pts
            .iter()
            .map(|&p| to_gtp(n, p))
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Dispatch::Text(text))
    }

    fn free_handicap(&mut self, args: &[String]) -> Result<Dispatch, String> {
        if args.is_empty() {
            return Err("syntax error".into());
        }
        let n = self.game.board().n();
        let mut pts = Vec::new();
        for a in args {
            pts.push(game::parse_vertex(n, a).ok_or_else(|| "syntax error".to_string())?);
        }
        self.game.place_free_handicap(&pts)?;
        self.searcher.clear();
        let text = pts
            .iter()
            .map(|&p| to_gtp(n, p))
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Dispatch::Text(text))
    }

    fn time_settings(&mut self, args: &[String]) -> Result<Dispatch, String> {
        if args.len() < 3 {
            return Err("syntax error".into());
        }
        self.main_time = args[0].parse::<f64>().map_err(|_| "syntax error".to_string())?;
        self.byo = args[1].parse::<f64>().map_err(|_| "syntax error".to_string())?;
        self.byo_stones = args[2].parse::<u32>().map_err(|_| "syntax error".to_string())?;
        self.time_configured = true;
        Ok(Dispatch::Empty)
    }

    fn time_left(&mut self, args: &[String]) -> Result<Dispatch, String> {
        if args.len() < 3 {
            return Err("syntax error".into());
        }
        let color = game::parse_color(&args[0]).ok_or_else(|| "syntax error".to_string())?;
        let t = args[1].parse::<f64>().map_err(|_| "syntax error".to_string())?;
        let stones = args[2].parse::<u32>().map_err(|_| "syntax error".to_string())?;
        if color == BLACK {
            self.left_b = Some((t, stones));
        } else {
            self.left_w = Some((t, stones));
        }
        Ok(Dispatch::Empty)
    }

    fn think(&mut self) -> Result<(SearchResult, SearchOpts), String> {
        let color = self.game.board().to_move();
        match self.budget(color) {
            Budget::Visits(v) => {
                let opts = self.opts(v);
                self.searcher
                    .search(self.game.board(), self.eval.as_ref(), &opts, &mut self.rng)
                    .map(|r| (r, opts))
            }
            Budget::Secs(secs) => self.think_for(Duration::from_secs_f64(secs.max(0.05))),
        }
    }

    fn think_for(&mut self, budget: Duration) -> Result<(SearchResult, SearchOpts), String> {
        let start = Instant::now();
        let mut opts = self.opts(16);
        let mut last = self
            .searcher
            .search(self.game.board(), self.eval.as_ref(), &opts, &mut self.rng)?;
        while start.elapsed() < budget && last.root_visits < 50_000 {
            opts.visits = 16;
            last = self
                .searcher
                .search(self.game.board(), self.eval.as_ref(), &opts, &mut self.rng)?;
        }
        Ok((last, opts))
    }

    fn opts(&self, visits: u32) -> SearchOpts {
        SearchOpts {
            visits: visits.max(1),
            threads: self.threads,
            noise: false,
            // Same guard rails as match seats: without them the gtp seat scored 37% vs the
            // internal seat at identical settings.
            prune_eyes: true,
            min_pass_ply: (self.game.board().n2() / 2) as u16,
            batch: mcts::play_batch(),
            ..SearchOpts::from_env()
        }
    }

    fn budget(&self, color: u8) -> Budget {
        let left = if color == BLACK { self.left_b } else { self.left_w };
        if let Some((t, stones)) = left {
            return Budget::Secs(split_remaining(t, stones));
        }
        if let Some(s) = self.move_time {
            return Budget::Secs(s);
        }
        if self.time_configured {
            let secs = if self.main_time <= 0.0 && self.byo > 0.0 && self.byo_stones == 0 {
                self.byo
            } else if self.main_time > 0.0 {
                (self.main_time / 20.0).max(0.1)
            } else if self.byo > 0.0 {
                self.byo / f64::from(self.byo_stones.max(1))
            } else {
                1.0
            };
            return Budget::Secs(secs);
        }
        Budget::Visits(self.visits)
    }
}

enum Budget {
    Visits(u32),
    Secs(f64),
}

enum Dispatch {
    Empty,
    Text(String),
    Quit,
}

fn split_remaining(time_left: f64, stones: u32) -> f64 {
    if time_left <= 0.05 {
        return 0.05;
    }
    if stones == 0 {
        (time_left / 15.0).clamp(0.05, time_left)
    } else {
        (time_left / f64::from(stones) / 1.2).clamp(0.05, time_left)
    }
}

fn known(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    COMMANDS.iter().any(|c| *c == n)
}

fn parse_line(line: &str) -> Option<(Option<u32>, String, Vec<String>)> {
    let line = line.split('#').next().unwrap_or("").trim();
    if line.is_empty() {
        return None;
    }
    let mut parts = line.split_whitespace();
    let first = parts.next()?;
    let (id, cmd) = if first.bytes().all(|b| b.is_ascii_digit()) && !first.is_empty() {
        let id = first.parse::<u32>().ok();
        let cmd = parts.next()?.to_string();
        (id, cmd)
    } else {
        (None, first.to_string())
    };
    let args = parts.map(|s| s.to_string()).collect();
    Some((id, cmd, args))
}

struct AnArgs {
    color: Option<u8>,
    interval_cs: u32,
    ownership: bool,
    max_moves: usize,
}

fn parse_analyze_args(args: &[String]) -> Result<AnArgs, String> {
    let mut out = AnArgs {
        color: None,
        interval_cs: 0,
        ownership: false,
        max_moves: 10,
    };
    let mut i = 0;
    while i < args.len() {
        let t = &args[i];
        if let Some(c) = game::parse_color(t) {
            out.color = Some(c);
            i += 1;
            continue;
        }
        let low = t.to_ascii_lowercase();
        match low.as_str() {
            "interval" | "ownership" | "maxmoves" | "minmoves" | "rootinfo" | "ownershipstdev"
            | "movesownership" | "pvvisits" => {
                let val = args.get(i + 1).ok_or_else(|| "syntax error".to_string())?;
                match low.as_str() {
                    "interval" => {
                        out.interval_cs = val.parse().map_err(|_| "syntax error".to_string())?;
                    }
                    "ownership" => {
                        out.ownership = val.eq_ignore_ascii_case("true") || val == "1";
                    }
                    "maxmoves" | "minmoves" => {
                        out.max_moves = val.parse::<usize>().unwrap_or(10).clamp(1, 50);
                    }
                    _ => {}
                }
                i += 2;
            }
            "avoid" | "allow" => {
                i += 1 + 2.min(args.len().saturating_sub(i + 1));
            }
            _ => {
                if let Ok(n) = t.parse::<u32>() {
                    out.interval_cs = n;
                }
                i += 1;
            }
        }
    }
    Ok(out)
}

pub fn format_reply(id: Option<u32>, ok: bool, body: &str) -> String {
    let mark = if ok { '=' } else { '?' };
    let id = id.map(|n| n.to_string()).unwrap_or_default();
    let body = body.trim_end_matches(['\r', '\n']);
    if body.is_empty() {
        format!("{mark}{id}\n\n")
    } else if body.contains('\n') {
        format!("{mark}{id}\n{body}\n\n")
    } else {
        format!("{mark}{id} {body}\n\n")
    }
}

pub fn showboard(board: &Board) -> String {
    let n = board.n();
    let mut letters = String::new();
    for c in 0..n {
        if c > 0 {
            letters.push(' ');
        }
        letters.push(coord::col_to_letter(c));
    }
    let mut s = String::new();
    s.push_str("   ");
    s.push_str(&letters);
    s.push('\n');
    for r in 0..n {
        let gtp_row = n - r;
        s.push_str(&format!("{gtp_row:>2}"));
        for c in 0..n {
            let ch = match board.stone(r * n + c) {
                BLACK => 'X',
                WHITE => 'O',
                _ => '.',
            };
            s.push(' ');
            s.push(ch);
        }
        s.push_str(&format!(" {gtp_row}\n"));
    }
    s.push_str("   ");
    s.push_str(&letters);
    s
}

fn info_block(
    board: &Board,
    result: &SearchResult,
    kata: bool,
    ownership: bool,
    max_moves: usize,
) -> String {
    let mut s = info_lines_only(result, board.n(), kata, max_moves);
    if ownership {
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str("ownership ");
        s.push_str(&fmt_ownership(&result.ownership));
    }
    s
}

fn info_lines_only(result: &SearchResult, n: usize, kata: bool, max_moves: usize) -> String {
    let ranked = mcts::ranked(&result.moves);
    let any_visits = ranked.iter().any(|m| m.visits > 0);
    let mut lines = Vec::new();
    for (order, m) in ranked.into_iter().enumerate() {
        if lines.len() >= max_moves {
            break;
        }
        if any_visits && m.visits == 0 {
            continue;
        }
        lines.push(info_line(n, m, order, kata));
    }
    // KataGo/Leela Zero print one update per line: all `info` blocks (and `ownership`) on it.
    lines.join(" ")
}

fn info_line(n: usize, m: &MoveStat, order: usize, kata: bool) -> String {
    let mv = to_gtp(n, m.mv);
    let pv = if m.pv.is_empty() {
        mv.clone()
    } else {
        m.pv.iter().map(|&p| to_gtp(n, p)).collect::<Vec<_>>().join(" ")
    };
    let win = m.winrate.clamp(0.0, 1.0);
    if kata {
        format!(
            "info move {mv} visits {} winrate {:.4} scoreLead {:.2} prior {:.4} order {order} pv {pv}",
            m.visits, win, m.score_lead, m.prior.max(0.0)
        )
    } else {
        let wr = (win * 10000.0).round().clamp(0.0, 10000.0) as i32;
        let prior = (m.prior.max(0.0) * 10000.0).round().clamp(0.0, 10000.0) as i32;
        format!("info move {mv} visits {} winrate {wr} prior {prior} order {order} pv {pv}", m.visits)
    }
}

fn fmt_ownership(own: &[f32]) -> String {
    own.iter()
        .map(|v| format!("{:.4}", v.clamp(-1.0, 1.0)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Read GTP commands from `reader` and write responses to `writer` until quit or EOF.
pub fn serve<R: BufRead, W: Write>(engine: &mut Engine, reader: R, writer: W) -> Result<(), String> {
    serve_until(engine, reader, writer, false)
}

fn serve_until<R: BufRead, W: Write>(
    engine: &mut Engine,
    mut reader: R,
    mut writer: W,
    stream_analyze: bool,
) -> Result<(), String> {
    // `stream_analyze` is used by the real stdin loop, which owns a channel.
    // This helper is the one-shot path: every command, including analyze, is a
    // single complete GTP response. The stdin loop calls `command` the same way
    // when the interval is zero, and [`run_stdio`] when it is not.
    let _ = stream_analyze;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        match engine.command(&line) {
            CommandResult::Empty => {}
            CommandResult::Quit { id } => {
                let text = format_reply(id, true, "");
                writer.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
                break;
            }
            CommandResult::Reply { id, ok, body } => {
                let text = format_reply(id, ok, &body);
                writer.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

pub fn run_stdio(engine: &mut Engine) -> Result<(), String> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut input = stdin.lock();
        loop {
            let mut line = String::new();
            match input.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            }
        }
    });
    let mut out = stdout.lock();
    while let Ok(line) = rx.recv() {
        if let Some(job) = stream_job(&line) {
            if job.interval_cs > 0 && !job.genmove {
                stream_analyze(engine, &job, &rx, &mut out)?;
                continue;
            }
        }
        match engine.command(&line) {
            CommandResult::Empty => {}
            CommandResult::Quit { id } => {
                let text = format_reply(id, true, "");
                out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                break;
            }
            CommandResult::Reply { id, ok, body } => {
                let text = format_reply(id, ok, &body);
                out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

struct StreamJob {
    id: Option<u32>,
    kata: bool,
    genmove: bool,
    interval_cs: u32,
    ownership: bool,
    max_moves: usize,
    color: Option<u8>,
}

fn stream_job(line: &str) -> Option<StreamJob> {
    let (id, cmd, args) = parse_line(line)?;
    let low = cmd.to_ascii_lowercase();
    let (kata, genmove) = match low.as_str() {
        "lz-analyze" => (false, false),
        "kata-analyze" => (true, false),
        "lz-genmove_analyze" => (false, true),
        "kata-genmove_analyze" => (true, true),
        _ => return None,
    };
    let an = parse_analyze_args(if genmove { &args[1.min(args.len())..] } else { &args }).ok()?;
    // genmove's first arg is the colour, already parsed inside command(). The
    // interval lives in the remaining args. Re-parse the whole list; a leading
    // colour is accepted by parse_analyze_args.
    let an = if genmove {
        parse_analyze_args(&args).ok()?
    } else {
        an
    };
    Some(StreamJob {
        id,
        kata,
        genmove,
        interval_cs: an.interval_cs,
        ownership: an.ownership,
        max_moves: an.max_moves,
        color: an.color,
    })
}

fn stream_analyze<W: Write>(
    engine: &mut Engine,
    job: &StreamJob,
    rx: &std::sync::mpsc::Receiver<String>,
    out: &mut W,
) -> Result<(), String> {
    if let Some(c) = job.color {
        if c != engine.game.board().to_move() {
            let text = format_reply(job.id, false, "turn mismatch");
            out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
            out.flush().map_err(|e| e.to_string())?;
            return Ok(());
        }
    }
    let id = job.id.map(|n| n.to_string()).unwrap_or_default();
    out.write_all(format!("={id}\n").as_bytes())
        .map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    let interval = Duration::from_millis(u64::from(job.interval_cs) * 10);
    loop {
        let chunk_start = Instant::now();
        let opts = engine.opts(16);
        let result = engine.searcher.search(
            engine.game.board(),
            engine.eval.as_ref(),
            &opts,
            &mut engine.rng,
        )?;
        let body = info_block(
            engine.game.board(),
            &result,
            job.kata,
            job.ownership,
            job.max_moves,
        );
        out.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
        out.write_all(b"\n").map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
        let spent = chunk_start.elapsed();
        let wait = interval.saturating_sub(spent);
        match rx.recv_timeout(wait.max(Duration::from_millis(1))) {
            Ok(next) => {
                out.write_all(b"\n").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                // Handle the command that stopped analysis, unless it is empty.
                match engine.command(&next) {
                    CommandResult::Empty => {}
                    CommandResult::Quit { id } => {
                        let text = format_reply(id, true, "");
                        out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                        out.flush().map_err(|e| e.to_string())?;
                        return Ok(());
                    }
                    CommandResult::Reply { id, ok, body } => {
                        let text = format_reply(id, ok, &body);
                        out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                        out.flush().map_err(|e| e.to_string())?;
                    }
                }
                return Ok(());
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                out.write_all(b"\n").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                return Ok(());
            }
        }
    }
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let a = Args::parse(argv)?;
    let visits = a.u32("visits", 200)?;
    let threads = cli::clamp_threads(a.usize("threads", 1)?);
    let move_time = if a.has("time") {
        Some(a.f64("time", 1.0)?)
    } else {
        None
    };
    let seed = a.u64("seed", 1)?;
    let spec = if let Some(net) = a.opt("net") {
        format!("cpu:{net}")
    } else if let Some(ev) = a.opt("evaluator") {
        ev.to_string()
    } else {
        return Err("missing --net or --evaluator".into());
    };
    let eval = crate::eval::open_evaluator(&spec, 1)?;
    eprintln!("{}", SearchOpts::from_env().tuning_line());
    let mut engine = Engine::new(eval, visits, threads, move_time, seed);
    if let Some(n) = a.opt("size") {
        let n: usize = n.parse().map_err(|_| "bad --size".to_string())?;
        engine.game.set_size(n);
    }
    if let Some(k) = a.opt("komi") {
        let k: f32 = k.parse().map_err(|_| "bad --komi".to_string())?;
        engine.game.set_komi(k);
    }
    run_stdio(&mut engine)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, Illegal};
    use crate::eval::UniformEvaluator;
    use std::io::Cursor;

    fn eng() -> Engine {
        Engine::new(Arc::new(UniformEvaluator), 4, 1, None, 3)
    }

    fn exec(eng: &mut Engine, line: &str) -> (bool, String) {
        match eng.command(line) {
            CommandResult::Empty => (true, String::new()),
            CommandResult::Quit { id } => (true, format_reply(id, true, "")),
            CommandResult::Reply { id, ok, body } => (ok, format_reply(id, ok, &body)),
        }
    }

    #[test]
    fn scripted_session() {
        let mut e = eng();
        let (ok, body) = exec(&mut e, "protocol_version");
        assert!(ok && body.contains('2'), "{body}");
        let (ok, body) = exec(&mut e, "1 name");
        assert!(ok && body.starts_with("=1 ") && body.contains("Gontrain"), "{body}");
        assert!(exec(&mut e, "known_command genmove").1.contains("true"));
        assert!(exec(&mut e, "known_command no_such").1.contains("false"));
        assert!(exec(&mut e, "list_commands").1.contains("kata-analyze"));
        assert!(exec(&mut e, "boardsize 5").0);
        assert!(exec(&mut e, "clear_board").0);
        assert!(exec(&mut e, "komi 6.5").0);
        assert!((e.game.board().komi() - 6.5).abs() < 1e-6);
        assert!(exec(&mut e, "play B C3").0);
        assert_eq!(e.game.board().to_move(), WHITE);
        let (ok, body) = exec(&mut e, "play W C3");
        assert!(!ok && body.contains("occupied"), "{body}");
        let (ok, show) = exec(&mut e, "showboard");
        assert!(ok && show.contains('X'), "{show}");
        let (ok, mv) = exec(&mut e, "genmove W");
        assert!(ok, "{mv}");
        let vertex = mv.trim().trim_start_matches('=').trim();
        assert!(
            vertex.eq_ignore_ascii_case("pass") || game::parse_vertex(5, vertex).is_some(),
            "{mv}"
        );
        assert!(exec(&mut e, "undo").0);
        assert_eq!(e.game.board().to_move(), WHITE);
        let (ok, score) = exec(&mut e, "final_score");
        assert!(ok && (score.contains('B') || score.contains('W') || score.contains('0')), "{score}");
        assert!(exec(&mut e, "undo").0);
        assert!(exec(&mut e, "undo").1.contains('?'));

        assert!(exec(&mut e, "boardsize 9").0);
        assert!(exec(&mut e, "clear_board").0);
        let (ok, pts) = exec(&mut e, "fixed_handicap 2");
        assert!(ok && pts.contains("C3"), "{pts}");
        assert_eq!(e.game.board().to_move(), WHITE);
        assert!(exec(&mut e, "clear_board").0);
        assert!(exec(&mut e, "set_free_handicap D4 F6").0);
        assert_eq!(e.game.board().to_move(), WHITE);

        assert!(exec(&mut e, "time_settings 60 5 1").0);
        // A configured clock would make the next genmove time-based. Clear it
        // by building a fresh engine for the analyze checks below.
        let mut e = eng();
        exec(&mut e, "boardsize 5");
        exec(&mut e, "clear_board");
        let (ok, lz) = exec(&mut e, "lz-analyze B interval 10");
        assert!(ok, "{lz}");
        assert!(lz.contains("info move"), "{lz}");
        let win = lz
            .split_whitespace()
            .skip_while(|t| *t != "winrate")
            .nth(1)
            .unwrap_or("");
        assert!(!win.contains('.'), "lz winrate should be an integer, got {win} in {lz}");
        assert!(lz.ends_with("\n\n"), "{lz:?}");

        let (ok, kata) = exec(&mut e, "kata-analyze B interval 10 ownership true");
        assert!(ok, "{kata}");
        assert!(kata.contains("scoreLead"), "{kata}");
        assert!(kata.contains("\nownership ") || kata.contains("ownership "), "{kata}");
        let kwin = kata
            .split_whitespace()
            .skip_while(|t| *t != "winrate")
            .nth(1)
            .unwrap_or("");
        assert!(kwin.contains('.'), "kata winrate should be a float, got {kwin}");
        let own_count = kata
            .lines()
            .find(|l| l.starts_with("ownership ") || l.contains("ownership "))
            .map(|l| {
                l.split_whitespace()
                    .skip_while(|t| *t != "ownership")
                    .skip(1)
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(own_count, 25, "{kata}");

        let before = e.game.moves().len();
        let (ok, gen) = exec(&mut e, "kata-genmove_analyze B");
        assert!(ok && gen.contains("play "), "{gen}");
        assert!(gen.contains("info move"), "{gen}");
        assert_eq!(e.game.moves().len(), before + 1);

        let (ok, q) = exec(&mut e, "99 quit");
        assert!(ok && q.starts_with("=99"), "{q}");
    }

    #[test]
    fn suicide_and_session_roundtrip() {
        let b = Board::from_grid(&[".O.", "O.O", ".O."], BLACK, 7.5);
        let mut e = eng();
        e.game = Game::from_board(b);
        let (ok, body) = exec(&mut e, "play B B2");
        assert!(!ok && body.contains("suicide"), "{body}");
        assert_eq!(e.game.board().stone(4), 0);

        let mut src = Cursor::new(b"boardsize 5\nclear_board\nplay black A1\nfinal_score\nquit\n".to_vec());
        let mut dst = Vec::new();
        let mut e = eng();
        serve(&mut e, &mut src, &mut dst).unwrap();
        let text = String::from_utf8(dst).unwrap();
        assert!(text.contains('='), "{text}");
        assert!(e.game.board().stone(4 * 5) == BLACK || text.contains("illegal"), "{text}");
        // A1 on 5x5 is the bottom-left corner, index (5-1)*5+0 = 20.
        assert_eq!(e.game.board().stone(20), BLACK);
        let _ = Illegal::Suicide;
    }
}
