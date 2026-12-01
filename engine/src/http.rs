//! Minimal HTTP/1.1 API for Koxinga. One thread per connection, std::net only.
//!
//! JSON is the hand-written parser in [`crate::json`]. Coordinates are GTP
//! vertices (`D4`, `pass`). Every response carries
//! `Access-Control-Allow-Origin: *`. Games live in an LRU map.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::board::Board;
use crate::cli::{self, Args};
use crate::coord::to_gtp;
use crate::eval::Evaluator;
use crate::game::{self, Game};
use crate::json::{self, Json};
use crate::mcts::{self, SearchOpts, SearchResult, Searcher};
use crate::rng::Rng;
use crate::VERSION;

const LRU_CAP: usize = 128;

pub struct Config {
    pub bind: String,
    pub port: u16,
    pub evaluator: Arc<dyn Evaluator>,
    pub visits: u32,
    pub threads: usize,
    pub cap: usize,
}

struct Store {
    games: HashMap<String, Slot>,
    order: VecDeque<String>,
    cap: usize,
    next: u64,
    eval: Arc<dyn Evaluator>,
    visits: u32,
    threads: usize,
    rng: Rng,
}

struct Slot {
    game: Game,
    searcher: Searcher,
}

struct State {
    store: Mutex<Store>,
}

pub struct Running {
    pub addr: SocketAddr,
}

pub fn spawn(cfg: Config) -> Result<Running, String> {
    let listener = TcpListener::bind((cfg.bind.as_str(), cfg.port)).map_err(|e| e.to_string())?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let state = Arc::new(State {
        store: Mutex::new(Store {
            games: HashMap::new(),
            order: VecDeque::new(),
            cap: cfg.cap.max(1),
            next: 1,
            eval: cfg.evaluator,
            visits: cfg.visits.max(1),
            threads: cli::clamp_threads(cfg.threads),
            rng: Rng::new(1),
        }),
    });
    std::thread::spawn(move || accept_loop(listener, state));
    Ok(Running { addr })
}

fn accept_loop(listener: TcpListener, state: Arc<State>) {
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let state = Arc::clone(&state);
        std::thread::spawn(move || {
            let _ = handle_conn(stream, &state);
        });
    }
}

fn handle_conn(mut stream: TcpStream, state: &State) -> Result<(), String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(8)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(8)));
    for _ in 0..32 {
        let Some(req) = read_request(&mut stream)? else {
            break;
        };
        let keep = keep_alive(&req.version, &req.connection);
        if req.method.eq_ignore_ascii_case("OPTIONS") {
            write_raw(&mut stream, 204, "No Content", &[], keep)?;
        } else {
            let (status, body) = dispatch(state, &req.method, &req.target, &req.body);
            let bytes = body.into_bytes();
            write_raw(&mut stream, status, reason(status), &bytes, keep)?;
        }
        if !keep {
            break;
        }
    }
    Ok(())
}

struct Request {
    method: String,
    target: String,
    version: String,
    connection: String,
    body: String,
}

fn read_request(stream: &mut TcpStream) -> Result<Option<Request>, String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(p) = find_sep(&buf) {
            break p;
        }
        if buf.len() > 65_536 {
            return Err("headers too large".into());
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err("truncated request".into());
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) => return Err(e.to_string()),
        }
    };
    let head = std::str::from_utf8(&buf[..header_end.0]).map_err(|e| e.to_string())?;
    let mut lines = head.split('\n').map(|l| l.trim_end_matches('\r'));
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let version = parts.next().unwrap_or("HTTP/1.1").to_string();
    let mut content_length = 0usize;
    let mut connection = String::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("connection") {
                connection = v.trim().to_string();
            }
        }
    }
    let mut body = buf[header_end.1..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&tmp[..n]),
            Err(e) => return Err(e.to_string()),
        }
    }
    body.truncate(content_length);
    let body = String::from_utf8_lossy(&body).into_owned();
    Ok(Some(Request {
        method,
        target,
        version,
        connection,
        body,
    }))
}

/// (index of the blank line start, index of the body start).
fn find_sep(buf: &[u8]) -> Option<(usize, usize)> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| (i, i + 4))
        .or_else(|| buf.windows(2).position(|w| w == b"\n\n").map(|i| (i, i + 2)))
}

fn keep_alive(version: &str, connection: &str) -> bool {
    if connection.eq_ignore_ascii_case("close") {
        return false;
    }
    if connection.eq_ignore_ascii_case("keep-alive") {
        return true;
    }
    version == "HTTP/1.1"
}

fn write_raw(stream: &mut TcpStream, status: u16, reason: &str, body: &[u8], keep: bool) -> Result<(), String> {
    let conn = if keep { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Access-Control-Max-Age: 86400\r\n\
         Connection: {conn}\r\n\
         \r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(body).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    }
}

fn dispatch(state: &State, method: &str, target: &str, body: &str) -> (u16, String) {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let path = path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    let method = method.to_ascii_uppercase();
    let result = match (method.as_str(), path) {
        ("GET", "/api/health") => Ok(health(state)),
        ("GET", "/api/state") => state_of(state, query_get(query, "id")),
        ("POST", "/api/new") => post_new(state, body),
        ("POST", "/api/play") => post_play(state, body),
        ("POST", "/api/genmove") => post_genmove(state, body),
        ("POST", "/api/analyze") => post_analyze(state, body),
        ("POST", "/api/undo") => post_undo(state, body),
        ("GET" | "POST", _) => Err((404, err_json("not found"))),
        _ => Err((405, err_json("method not allowed"))),
    };
    match result {
        Ok(j) => (200, j.stringify()),
        Err((status, j)) => (status, j.stringify()),
    }
}

fn health(state: &State) -> Json {
    let name = state
        .store
        .lock()
        .map(|s| s.eval.name().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let sizes: Vec<Json> = (2..=crate::MAX_BOARD).map(|n| Json::num(n as f64)).collect();
    Json::obj(vec![
        ("name", Json::str("Gontrain")),
        ("version", Json::str(VERSION)),
        ("net", Json::str(name)),
        ("sizes", Json::Array(sizes)),
    ])
}

fn state_of(state: &State, id: Option<&str>) -> Result<Json, (u16, Json)> {
    let id = id.ok_or_else(|| (400, err_json("missing id")))?;
    let mut store = lock(state)?;
    let slot = touch(&mut store, id).ok_or_else(|| (404, err_json("unknown game")))?;
    Ok(slot.game.state_json(Some(id)))
}

fn post_new(state: &State, body: &str) -> Result<Json, (u16, Json)> {
    let v = parse_body(body)?;
    let size = v
        .get("size")
        .and_then(Json::as_u64)
        .ok_or_else(|| (400, err_json("size required")))? as usize;
    if !(2..=crate::MAX_BOARD).contains(&size) {
        return Err((400, err_json("size must be 2..=19")));
    }
    let komi = v.get("komi").and_then(Json::as_f64).unwrap_or(7.5) as f32;
    if !komi.is_finite() {
        return Err((400, err_json("bad komi")));
    }
    if let Some(rules) = v.get("rules").and_then(Json::as_str) {
        if !rules.eq_ignore_ascii_case("chinese") {
            return Err((400, err_json("only chinese rules")));
        }
    }
    let handicap = v.get("handicap").and_then(Json::as_u64).unwrap_or(0) as usize;
    let mut game = Game::new(size, komi);
    if handicap > 0 {
        game.place_fixed_handicap(handicap)
            .map_err(|e| (400, err_json(&e)))?;
    }
    let mut store = lock(state)?;
    let id = format!("g{}", store.next);
    store.next += 1;
    store.games.insert(
        id.clone(),
        Slot {
            game,
            searcher: Searcher::new(),
        },
    );
    store.order.push_back(id.clone());
    evict(&mut store);
    let slot = store.games.get(&id).unwrap();
    Ok(slot.game.state_json(Some(&id)))
}

fn post_play(state: &State, body: &str) -> Result<Json, (u16, Json)> {
    let v = parse_body(body)?;
    let id = json_id(&v)?;
    let mv_s = v
        .get("move")
        .and_then(Json::as_str)
        .ok_or_else(|| (400, err_json("move required")))?;
    let mut store = lock(state)?;
    let slot = touch(&mut store, id).ok_or_else(|| (404, err_json("unknown game")))?;
    let n = slot.game.board().n();
    let mv = game::parse_vertex(n, mv_s).ok_or_else(|| (400, err_json("bad coordinate")))?;
    if let Some(c) = v.get("color").and_then(Json::as_str) {
        let color = game::parse_color(c).ok_or_else(|| (400, err_json("bad color")))?;
        if let Err(reason) = slot.game.play_as(color, mv) {
            return Err((400, illegal(&reason)));
        }
    } else if let Err(e) = slot.game.play(mv) {
        return Err((400, illegal(e.reason())));
    }
    slot.searcher.advance(mv);
    Ok(slot.game.state_json(Some(id)))
}

fn post_undo(state: &State, body: &str) -> Result<Json, (u16, Json)> {
    let v = parse_body(body)?;
    let id = json_id(&v)?;
    let mut store = lock(state)?;
    let slot = touch(&mut store, id).ok_or_else(|| (404, err_json("unknown game")))?;
    slot.game.undo().map_err(|e| (400, err_json(&e)))?;
    slot.searcher.clear();
    Ok(slot.game.state_json(Some(id)))
}

fn post_genmove(state: &State, body: &str) -> Result<Json, (u16, Json)> {
    let v = parse_body(body)?;
    let id = json_id(&v)?.to_string();
    let play = v.get("play").and_then(Json::as_bool).unwrap_or(true);
    let mut store = lock(state)?;
    let visits = v
        .get("visits")
        .and_then(Json::as_u64)
        .map(|n| n as u32)
        .unwrap_or(store.visits)
        .clamp(1, 100_000);
    let threads = store.threads;
    if touch(&mut store, &id).is_none() {
        return Err((404, err_json("unknown game")));
    }
    if store
        .games
        .get(&id)
        .map(|s| s.game.board().game_over())
        .unwrap_or(false)
    {
        return Err((400, err_json("game over")));
    }
    let (result, search_opts) = search_in(&mut store, &id, visits, threads).map_err(|e| (500, err_json(&e)))?;
    let n = store.games[&id].game.board().n();
    let mv = mcts::select_final_move(&result.moves, 0.0, &search_opts, &mut store.rng);
    if play {
        let slot = store.games.get_mut(&id).unwrap();
        slot.searcher.advance(mv);
        slot.game
            .play(mv)
            .map_err(|e| (500, err_json(e.reason())))?;
    }
    let state_json = store.games[&id].game.state_json(Some(&id));
    Ok(Json::obj(vec![
        ("move", Json::str(to_gtp(n, mv))),
        ("winrate", Json::num(result.winrate as f64)),
        ("scoreLead", Json::num(result.score_lead as f64)),
        ("top", top_json(n, &result)),
        ("state", state_json),
    ]))
}

fn post_analyze(state: &State, body: &str) -> Result<Json, (u16, Json)> {
    let v = parse_body(body)?;
    let mut store = lock(state)?;
    let visits = v
        .get("visits")
        .and_then(Json::as_u64)
        .map(|n| n as u32)
        .unwrap_or(store.visits)
        .clamp(1, 100_000);
    let threads = store.threads;
    if let Some(id) = v.get("id").and_then(Json::as_str) {
        let id = id.to_string();
        if touch(&mut store, &id).is_none() {
            return Err((404, err_json("unknown game")));
        }
        let n = store.games[&id].game.board().n();
        let (result, _) = search_in(&mut store, &id, visits, threads).map_err(|e| (500, err_json(&e)))?;
        return Ok(analyze_json(n, &result));
    }
    let size = v
        .get("size")
        .and_then(Json::as_u64)
        .ok_or_else(|| (400, err_json("id or size required")))? as usize;
    if !(2..=crate::MAX_BOARD).contains(&size) {
        return Err((400, err_json("size must be 2..=19")));
    }
    let komi = v.get("komi").and_then(Json::as_f64).unwrap_or(7.5) as f32;
    let moves_j = v.get("moves").and_then(Json::as_array).unwrap_or(&[]);
    let mut moves = Vec::new();
    for m in moves_j {
        let s = m.as_str().ok_or_else(|| (400, err_json("bad move")))?;
        moves.push(game::parse_vertex(size, s).ok_or_else(|| (400, err_json("bad coordinate")))?);
    }
    let game = Game::from_moves(size, komi, &moves).map_err(|e| (400, illegal(&e)))?;
    let mut searcher = Searcher::new();
    let opts = opts(visits, threads);
    let eval = store.eval.clone();
    // Stateless analysis (review mode) must not block other requests: take what we need
    // from the store and release the lock before searching.
    let mut rng = Rng::new(store.rng.next_u64());
    drop(store);
    let result = searcher
        .search(game.board(), eval.as_ref(), &opts, &mut rng)
        .map_err(|e| (500, err_json(&e)))?;
    Ok(analyze_json(size, &result))
}

fn search_in(
    store: &mut Store,
    id: &str,
    visits: u32,
    threads: usize,
) -> Result<(SearchResult, SearchOpts), String> {
    let eval = Arc::clone(&store.eval);
    let opts = opts(visits, threads);
    let (board, mut searcher) = {
        let slot = store
            .games
            .get_mut(id)
            .ok_or_else(|| "unknown game".to_string())?;
        let board = slot.game.board().clone();
        let searcher = std::mem::take(&mut slot.searcher);
        (board, searcher)
    };
    let result = searcher.search(&board, eval.as_ref(), &opts, &mut store.rng);
    if let Some(slot) = store.games.get_mut(id) {
        slot.searcher = searcher;
    }
    result.map(|r| (r, opts))
}

fn opts(visits: u32, threads: usize) -> SearchOpts {
    SearchOpts {
        visits: visits.max(1),
        threads: cli::clamp_threads(threads),
        noise: false,
        prune_eyes: true,
        batch: mcts::play_batch(),
        ..SearchOpts::from_env()
    }
}

fn analyze_json(n: usize, result: &SearchResult) -> Json {
    Json::obj(vec![
        ("winrate", Json::num(result.winrate as f64)),
        ("scoreLead", Json::num(result.score_lead as f64)),
        ("top", top_json(n, result)),
        ("ownership", Json::Array(result.ownership.iter().map(|v| Json::num(*v as f64)).collect())),
    ])
}

fn top_json(n: usize, result: &SearchResult) -> Json {
    let ranked = mcts::ranked(&result.moves);
    let any = ranked.iter().any(|m| m.visits > 0);
    let mut arr = Vec::new();
    for m in ranked {
        if arr.len() >= 10 {
            break;
        }
        if any && m.visits == 0 {
            continue;
        }
        let pv = m.pv.iter().map(|&p| Json::str(to_gtp(n, p))).collect();
        arr.push(Json::obj(vec![
            ("move", Json::str(to_gtp(n, m.mv))),
            ("visits", Json::num(m.visits as f64)),
            ("winrate", Json::num(m.winrate as f64)),
            ("scoreLead", Json::num(m.score_lead as f64)),
            ("prior", Json::num(m.prior as f64)),
            ("pv", Json::Array(pv)),
        ]));
    }
    Json::Array(arr)
}

fn illegal(reason: &str) -> Json {
    Json::obj(vec![
        ("error", Json::str("illegal move")),
        ("reason", Json::str(reason)),
    ])
}

fn err_json(msg: &str) -> Json {
    Json::obj(vec![("error", Json::str(msg))])
}

fn parse_body(body: &str) -> Result<Json, (u16, Json)> {
    json::parse(body).map_err(|_| (400, err_json("bad json")))
}

fn json_id(v: &Json) -> Result<&str, (u16, Json)> {
    v.get("id")
        .and_then(Json::as_str)
        .ok_or_else(|| (400, err_json("id required")))
}

fn lock(state: &State) -> Result<std::sync::MutexGuard<'_, Store>, (u16, Json)> {
    state.store.lock().map_err(|_| (500, err_json("lock")))
}

fn touch<'a>(store: &'a mut Store, id: &str) -> Option<&'a mut Slot> {
    if !store.games.contains_key(id) {
        return None;
    }
    if let Some(pos) = store.order.iter().position(|x| x == id) {
        store.order.remove(pos);
    }
    store.order.push_back(id.to_string());
    store.games.get_mut(id)
}

fn evict(store: &mut Store) {
    while store.order.len() > store.cap {
        if let Some(old) = store.order.pop_front() {
            store.games.remove(&old);
        }
    }
}

fn query_get<'a>(q: &'a str, key: &str) -> Option<&'a str> {
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        } else if pair == key {
            return Some("");
        }
    }
    None
}

pub fn run_cli(argv: &[String]) -> Result<(), String> {
    let a = Args::parse(argv)?;
    let port = a.usize("port", 8642)?;
    if port > 65535 {
        return Err("bad --port".into());
    }
    let bind = a.opt("bind").unwrap_or("127.0.0.1").to_string();
    let visits = a.u32("visits", 200)?;
    let threads = cli::clamp_threads(a.usize("threads", 1)?);
    let spec = if let Some(net) = a.opt("net") {
        format!("cpu:{net}")
    } else if let Some(ev) = a.opt("evaluator") {
        ev.to_string()
    } else {
        return Err("missing --net".into());
    };
    let eval = crate::eval::open_evaluator(&spec, 1)?;
    eprintln!("{}", SearchOpts::from_env().tuning_line());
    let running = spawn(Config {
        bind: bind.clone(),
        port: port as u16,
        evaluator: eval,
        visits,
        threads,
        cap: a.usize("cap", LRU_CAP)?,
    })?;
    eprintln!(
        "gontrain serve {} net {} visits {visits}",
        running.addr,
        "ready"
    );
    // The accept loop is a background thread. Park the main thread.
    loop {
        std::thread::park();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::eval::UniformEvaluator;
    use crate::game::Game;

    fn test_state(cap: usize) -> State {
        State {
            store: Mutex::new(Store {
                games: HashMap::new(),
                order: VecDeque::new(),
                cap,
                next: 1,
                eval: Arc::new(UniformEvaluator),
                visits: 2,
                threads: 1,
                rng: Rng::new(9),
            }),
        }
    }

    fn http(method: &str, target: &str, body: &str) -> String {
        let len = body.len();
        format!("{method} {target} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: keep-alive\r\n\r\n{body}")
    }

    fn read_http(stream: &mut TcpStream) -> (u16, String) {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let sep = loop {
            if let Some(p) = find_sep(&buf) {
                break p;
            }
            let n = stream.read(&mut tmp).unwrap();
            assert!(n > 0, "eof before headers");
            buf.extend_from_slice(&tmp[..n]);
        };
        let head = std::str::from_utf8(&buf[..sep.0]).unwrap().to_string();
        let status: u16 = head
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let mut len = 0usize;
        for line in head.split('\n') {
            if let Some((k, v)) = line.trim_end_matches('\r').split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    len = v.trim().parse().unwrap();
                }
            }
        }
        assert!(head.to_ascii_lowercase().contains("access-control-allow-origin: *"), "{head}");
        let mut body = buf[sep.1..].to_vec();
        while body.len() < len {
            let n = stream.read(&mut tmp).unwrap();
            assert!(n > 0);
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(len);
        (status, String::from_utf8(body).unwrap())
    }

    #[test]
    fn socket_smoke() {
        let running = spawn(Config {
            bind: "127.0.0.1".into(),
            port: 0,
            evaluator: Arc::new(UniformEvaluator),
            visits: 2,
            threads: 1,
            cap: 8,
        })
        .unwrap();
        let mut stream = None;
        for _ in 0..50 {
            if let Ok(s) = TcpStream::connect(running.addr) {
                stream = Some(s);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut stream = stream.expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

        stream
            .write_all(http("GET", "/api/health", "").as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");
        let health = json::parse(&body).unwrap();
        assert_eq!(health.get("version").and_then(Json::as_str), Some(VERSION));
        assert_eq!(health.get("net").and_then(Json::as_str), Some("uniform"));
        assert!(health.get("sizes").and_then(Json::as_array).unwrap().len() >= 18);

        let new_body = r#"{"size":5,"komi":7.5,"rules":"chinese"}"#;
        stream
            .write_all(http("POST", "/api/new", new_body).as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");
        let created = json::parse(&body).unwrap();
        let id = created.get("id").and_then(Json::as_str).unwrap().to_string();
        assert_eq!(created.get("size").and_then(Json::as_u64), Some(5));
        assert_eq!(created.get("to_move").and_then(Json::as_str), Some("B"));
        assert_eq!(created.get("board").and_then(Json::as_str).unwrap().len(), 25);

        let play = format!(r#"{{"id":"{id}","move":"C3"}}"#);
        stream
            .write_all(http("POST", "/api/play", &play).as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");
        let stj = json::parse(&body).unwrap();
        assert_eq!(stj.get("to_move").and_then(Json::as_str), Some("W"));
        assert!(stj.get("board").and_then(Json::as_str).unwrap().contains('X'));

        let again = format!(r#"{{"id":"{id}","move":"C3"}}"#);
        stream
            .write_all(http("POST", "/api/play", &again).as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 400, "{body}");
        let err = json::parse(&body).unwrap();
        assert_eq!(err.get("reason").and_then(Json::as_str), Some("occupied"));

        let gen = format!(r#"{{"id":"{id}","visits":2,"play":true}}"#);
        stream
            .write_all(http("POST", "/api/genmove", &gen).as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");
        let gj = json::parse(&body).unwrap();
        assert!(gj.get("move").and_then(Json::as_str).is_some());
        assert!(gj.get("winrate").and_then(Json::as_f64).is_some());
        assert!(gj.get("scoreLead").and_then(Json::as_f64).is_some());
        assert!(!gj.get("top").and_then(Json::as_array).unwrap().is_empty());
        let top0 = &gj.get("top").unwrap().as_array().unwrap()[0];
        assert!(top0.get("pv").and_then(Json::as_array).is_some());
        assert!(gj.get("state").and_then(|s| s.get("moves")).and_then(Json::as_array).unwrap().len() >= 2);

        let an = format!(r#"{{"id":"{id}","visits":2}}"#);
        stream
            .write_all(http("POST", "/api/analyze", &an).as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");
        let aj = json::parse(&body).unwrap();
        assert_eq!(aj.get("ownership").and_then(Json::as_array).unwrap().len(), 25);

        let inline = r#"{"size":5,"komi":0,"moves":["C3","pass"],"visits":1}"#;
        stream
            .write_all(http("POST", "/api/analyze", inline).as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");

        stream
            .write_all(http("POST", "/api/undo", &format!(r#"{{"id":"{id}"}}"#)).as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");

        stream
            .write_all(http("GET", &format!("/api/state?id={id}"), "").as_bytes())
            .unwrap();
        let (st, body) = read_http(&mut stream);
        assert_eq!(st, 200, "{body}");
        assert_eq!(json::parse(&body).unwrap().get("id").and_then(Json::as_str), Some(id.as_str()));

        stream
            .write_all(b"OPTIONS /api/play HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let (st, _) = read_http(&mut stream);
        assert_eq!(st, 204);
    }

    #[test]
    fn suicide_reason_and_lru() {
        let state = test_state(2);
        let (st, body) = dispatch(
            &state,
            "POST",
            "/api/new",
            r#"{"size":9,"komi":7.5,"handicap":2}"#,
        );
        assert_eq!(st, 200, "{body}");
        let id = json::parse(&body).unwrap().get("id").and_then(Json::as_str).unwrap().to_string();
        assert_eq!(
            json::parse(&body).unwrap().get("to_move").and_then(Json::as_str),
            Some("W")
        );

        // Plant a suicide position under a known id.
        {
            let mut store = state.store.lock().unwrap();
            let b = Board::from_grid(&[".O.", "O.O", ".O."], crate::board::BLACK, 7.5);
            store.games.insert(
                "sui".into(),
                Slot {
                    game: Game::from_board(b),
                    searcher: Searcher::new(),
                },
            );
            store.order.push_back("sui".into());
        }
        let (st, body) = dispatch(&state, "POST", "/api/play", r#"{"id":"sui","move":"B2","color":"B"}"#);
        assert_eq!(st, 400, "{body}");
        assert_eq!(
            json::parse(&body).unwrap().get("reason").and_then(Json::as_str),
            Some("suicide")
        );

        // LRU cap 2: creating two more games drops the oldest of the three
        // inserted through /api/new plus the planted one. The cap counts every
        // id. Fill until `id` is gone.
        let _ = id;
        let (st, _) = dispatch(&state, "POST", "/api/new", r#"{"size":5,"komi":7.5}"#);
        assert_eq!(st, 200);
        let (st, _) = dispatch(&state, "POST", "/api/new", r#"{"size":5,"komi":7.5}"#);
        assert_eq!(st, 200);
        // Cap is 2, so at least the first new-game id is gone. Ask for g1.
        let (st, body) = dispatch(&state, "GET", "/api/state?id=g1", "");
        assert_eq!(st, 404, "{body}");
    }
}
