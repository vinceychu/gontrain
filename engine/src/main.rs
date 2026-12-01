//! `gontrain` subcommands. The library is `engine/src/lib.rs`.

use std::time::Instant;

use gontrain::board::{self, Board};
use gontrain::cli::{self, Args};
use gontrain::coord::{self, to_gtp};
use gontrain::eval;
use gontrain::features;
use gontrain::game::Game;
use gontrain::json::Json;
use gontrain::mcts::{self, SearchOpts, Searcher};
use gontrain::nn::{self, Net, NetConfig};
use gontrain::rng::Rng;
use gontrain::{gtp, http, matchplay, selfplay, VERSION};

fn main() {
    let code = match dispatch() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    };
    std::process::exit(code);
}

fn dispatch() -> Result<(), String> {
    let mut argv = std::env::args().skip(1);
    let Some(cmd) = argv.next() else {
        usage();
        return Err("missing subcommand".into());
    };
    let rest: Vec<String> = argv.collect();
    match cmd.as_str() {
        "help" | "-h" | "--help" => {
            usage();
            Ok(())
        }
        "selfplay" => selfplay::run_cli(&rest),
        "match" => matchplay::run_cli(&rest),
        "gtp" => gtp::run_cli(&rest),
        "serve" => http::run_cli(&rest),
        "bench" => bench(&rest),
        "bench-nn" => bench_nn(&rest),
        "bench-board" | "perft" => bench_board(&rest),
        "nneval" => nneval(&rest),
        "mock-evalserver" => mock_evalserver(&rest),
        other => {
            usage();
            Err(format!("unknown subcommand '{other}'"))
        }
    }
}

fn usage() {
    eprintln!(
        "\
gontrain {VERSION}
  selfplay --size N --games K --evaluator uniform|cpu:NET|server:SOCK
           [--threads T] [--parallel-games M] [--full-visits 400] [--fast-visits 80]
           [--out DIR] [--run ID] [--seed S] [--forced-playouts on|off|K (2)]
           [--prune-policy on|off] [--policy-temp 1.03] [--fast-reuse on|off]
           [--gtd-version 2|1] [--profile]
  match --a SPEC --b SPEC --size N --games K [--visits V] [--threads T]
        [--komi K] [--seed S] [--out DIR] [--parallel-games P]
        [--opening-plies K (2)] [--paired-openings on|off] [--opening-visits V (32)]
        SPEC = uniform | cpu:NET | server:SOCK | gtp:COMMAND
  gtp --net NET [--visits V | --time SECONDS] [--threads T] [--seed S]
  serve --net NET [--port 8642] [--bind 127.0.0.1] [--visits V] [--threads T]
  nneval --net NET --size N [--moves \"D4 C3 ...\"] [--komi K]
  bench [--net NET | --evaluator uniform] [--size N] [--visits V] [--threads T]
  bench-nn [--batch 1] [--batches 1,32] [--f 64] [--b 6] [--size 9] [--seconds 1]
  bench-board [--seconds 0.5] [--seed S]
  perft   alias of bench-board
  mock-evalserver --socket SOCK [--bias 0.0] [--report SECONDS]   instant fake GPU eval server (tests, profiling)"
    );
}

fn bench(argv: &[String]) -> Result<(), String> {
    let a = Args::parse(argv)?;
    let size = a.usize("size", 9)?;
    let visits = a.u32("visits", 200)?;
    let threads = cli::clamp_threads(a.usize("threads", 1)?);
    let spec = if let Some(net) = a.opt("net") {
        format!("cpu:{net}")
    } else {
        a.opt("evaluator").unwrap_or("uniform").to_string()
    };
    let eval = eval::open_evaluator(&spec, 1)?;
    let board = Board::new(size, a.f32("komi", 7.5)?);
    let mut searcher = Searcher::new();
    let mut rng = Rng::new(a.u64("seed", 1)?);
    let opts = SearchOpts {
        visits,
        threads,
        noise: false,
        prune_eyes: false,
        batch: 8,
        ..SearchOpts::default()
    };
    let start = Instant::now();
    let result = searcher.search(&board, eval.as_ref(), &opts, &mut rng)?;
    let secs = start.elapsed().as_secs_f64().max(1e-9);
    println!("position empty");
    println!("size {size}");
    println!("visits {visits}");
    println!("nodes {}", result.nodes);
    println!("root_visits {}", result.root_visits);
    println!("seconds {secs:.6}");
    println!("nps {:.1}", result.nodes as f64 / secs);
    let _ = eval.name();
    Ok(())
}

fn mock_evalserver(argv: &[String]) -> Result<(), String> {
    let a = Args::parse(argv)?;
    let path = a.req("socket")?;
    let bias = a.f32("bias", 0.0)?;
    let _ = std::fs::remove_file(path);
    let listener = std::os::unix::net::UnixListener::bind(path).map_err(|e| format!("bind {path}: {e}"))?;
    eprintln!("mock evalserver listening on {path}");
    let served = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    if let Some(secs) = a.opt("report") {
        // `--report S`: print the running count of served positions every S seconds.
        let secs: f64 = secs.parse().map_err(|_| "--report expects seconds".to_string())?;
        let c = std::sync::Arc::clone(&served);
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs_f64(secs.max(0.1)));
            eprintln!("served {}", c.load(std::sync::atomic::Ordering::Relaxed));
        });
    }
    eval::serve_mock_counted(listener, bias, Some(served));
    Ok(())
}

fn bench_board(argv: &[String]) -> Result<(), String> {
    let a = Args::parse(argv)?;
    let secs = a.f64("seconds", 0.5)?;
    let seed = a.u64("seed", 1)?;
    if secs <= 0.0 {
        return Err("--seconds must be > 0".into());
    }
    for (i, n) in [9usize, 19].into_iter().enumerate() {
        let rate = playouts_per_sec(n, secs, seed + i as u64);
        println!("{n}x{n} playouts/s {rate:.1}");
    }
    Ok(())
}

fn playouts_per_sec(n: usize, secs: f64, seed: u64) -> f64 {
    let mut rng = Rng::new(seed);
    let start = Instant::now();
    let budget = std::time::Duration::from_secs_f64(secs);
    let mut count = 0u64;
    while start.elapsed() < budget || count == 0 {
        let mut b = Board::new(n, 7.5);
        let _ = board::playout_from(&mut b, &mut rng);
        count += 1;
    }
    count as f64 / start.elapsed().as_secs_f64().max(1e-9)
}

fn bench_nn(argv: &[String]) -> Result<(), String> {
    let a = Args::parse(argv)?;
    let size = a.usize("size", 9)?;
    let f = a.usize("f", 64)?;
    let b = a.usize("b", 6)?;
    let secs = a.f64("seconds", 1.0)?;
    let batches = if let Some(list) = a.opt("batches") {
        let mut out = Vec::new();
        for part in list.split(',') {
            out.push(part.trim().parse::<usize>().map_err(|_| format!("bad batch '{part}'"))?);
        }
        out
    } else {
        vec![a.usize("batch", 1)?]
    };
    if !(2..=19).contains(&size) {
        return Err("bad size".into());
    }
    let cfg = NetConfig {
        c: gontrain::PLANES,
        g: gontrain::GLOBALS,
        f,
        b,
        p: 32,
        v: 32,
        h: 64,
    };
    let net = Net::random(cfg, a.u64("seed", 1)?);
    println!("net b{b}c{f} size {size} threads 1");
    for batch in batches {
        let rate = nn_evals_per_sec(&net, size, batch, secs);
        println!("batch {batch} evals/s {rate:.2}");
    }
    Ok(())
}

fn nn_evals_per_sec(net: &Net, n: usize, batch: usize, secs: f64) -> f64 {
    let planes = vec![0f32; batch * gontrain::PLANES * n * n];
    let globals = vec![0f32; batch * gontrain::GLOBALS];
    let _ = nn::forward(net, &planes, &globals, batch, n).expect("warmup");
    let start = Instant::now();
    let budget = std::time::Duration::from_secs_f64(secs.max(0.05));
    let mut evals = 0usize;
    while start.elapsed() < budget || evals == 0 {
        nn::forward(net, &planes, &globals, batch, n).expect("forward");
        evals += batch;
    }
    evals as f64 / start.elapsed().as_secs_f64().max(1e-9)
}

fn nneval(argv: &[String]) -> Result<(), String> {
    let a = Args::parse(argv)?;
    let path = a.req("net")?;
    let size = a.usize("size", 9)?;
    let komi = a.f32("komi", 7.5)?;
    if !(2..=19).contains(&size) {
        return Err("bad size".into());
    }
    let net = Net::load(std::path::Path::new(path))?;
    let mut game = Game::new(size, komi);
    if let Some(list) = a.opt("moves") {
        for tok in list.split_whitespace() {
            let mv = coord::parse_gtp(size, tok).ok_or_else(|| format!("bad move '{tok}'"))?;
            game.play(mv).map_err(|e| format!("{}: {}", to_gtp(size, mv), e.reason()))?;
        }
    }
    let board = game.board();
    let feat = features::encode(board);
    let mut heads = nn::forward(&net, &feat.planes, &feat.globals, 1, size)?;
    let head = heads.pop().ok_or_else(|| "no output".to_string())?;
    let logits = Json::Array(head.policy_logits.iter().copied().map(|x| Json::num(x as f64)).collect());
    let own = Json::Array(head.ownership.iter().copied().map(|x| Json::num(x as f64)).collect());
    let moves = game
        .moves()
        .iter()
        .map(|&m| Json::str(to_gtp(size, m)))
        .collect();
    let out = Json::obj(vec![
        ("net", Json::str(&net.name)),
        ("size", Json::num(size as f64)),
        ("komi", Json::num(komi as f64)),
        ("to_move", Json::str(if board.to_move() == board::BLACK { "B" } else { "W" })),
        ("moves", Json::Array(moves)),
        ("policy_logits", logits),
        ("win", Json::num(head.win as f64)),
        ("score", Json::num(head.score as f64)),
        ("ownership", own),
    ]);
    println!("{}", out.stringify());
    let _ = mcts::CPUCT;
    Ok(())
}
