# Task: the Gontrain engine (`engine/`, crate `gontrain`)

Read `DESIGN.md` first. It is the contract (coordinates, rules, input planes, network, GTNN, GTD1, eval-server protocol, interfaces).
Do not change the contract; if something in it is impossible, say so in the report and make the smallest change, documented in DESIGN.md.
Do not touch `trainer/` (another builder writes it in parallel).

Hard constraints: Rust stable, **zero external crates** (std only, also no dev-dependencies). Root `Cargo.toml` = workspace with
member `engine`, `trainer` excluded. `[profile.release] lto = "fat", codegen-units = 1, panic = "abort"`.
Build for x86_64 (Zen 5, AVX-512/AVX2 with runtime detection + scalar fallback), aarch64, and `wasm32-unknown-unknown`.

## Modules (suggested)

- `board.rs` — N up to 19, groups with incremental liberties, captures, simple ko, positional superko (Zobrist history set),
  suicide illegal, legal-move generation, Tromp-Taylor area scoring, eye detection (for self-play pruning), undo (copy-make is fine).
- `features.rs` — exactly DESIGN.md's 12 planes + 5 globals, and GTD1 bit packing.
- `nn.rs` — GTNN loader (validate names/shapes) and f32 inference for a batch of positions: conv3/conv1 via im2col + a blocked
  GEMM with `std::arch` SIMD (AVX2/AVX-512 FMA on x86_64 with `is_x86_feature_detected!`, NEON on aarch64, scalar fallback,
  scalar/simd128-safe on wasm). Global pooling only over on-board points. Also a plain scalar reference path used by tests.
- `eval.rs` — `Evaluator` trait; `CpuEvaluator` (nn.rs, multi-threaded batches) and `ServerEvaluator` (Unix socket protocol in
  DESIGN.md). Also a `UniformEvaluator` (uniform policy, value from a quick random playout or 0) for bootstrapping net-less tests.
- `mcts.rs` — PUCT as in DESIGN.md (FPU reduction, virtual loss, batched leaf eval, score utility, Dirichlet noise, temperature,
  playout cap randomization), tree reuse between moves, multithreaded search for play/analysis, PV extraction,
  per-move stats (visits, winrate, scoreLead, prior, pv), root ownership average.
- `selfplay.rs` — `gontrain selfplay --size 9 --games K --evaluator server:/tmp/gontrain.sock|cpu:net.gtnn --threads T
  --parallel-games M --full-visits 400 --fast-visits 80 --out DIR --run ID [--seed S]`: plays M games concurrently, batches
  leaf evals across games, writes GTD1 chunks (DESIGN.md), and prints games/s, positions/s, avg game length, B/W win rate.
  With `--evaluator uniform` it must still work (gen0 data).
- `matchplay.rs` — `gontrain match --a cpu:A.gtnn --b cpu:B.gtnn --size 9 --games 400 --visits 400 --threads T` (colours alternate,
  small opening randomisation: first 2 moves sampled from policy at temperature 1, seeded), prints W/L, score %, Elo ± 95% CI
  and a final line `RESULT games=G a_wins=W b_wins=L draws=D score=S elo=E ci95=C` (DESIGN.md),
  and writes SGFs. Also `--b gtp:"<command line>"` to play an external GTP engine (GNU Go, KataGo) with the same output.
- `gtp.rs` — `gontrain gtp --net X.gtnn [--visits V | --time S] [--threads T]`: protocol_version, name, version, known_command,
  list_commands, boardsize, clear_board, komi, play, genmove, undo, showboard, final_score, set_free_handicap/fixed_handicap,
  time_settings/time_left, quit, `lz-analyze`, `kata-analyze` (interval, ownership true), `kata-genmove_analyze`. Sabaki/GoGui
  compatible output (see DESIGN.md). Test by scripting a GTP session in a test.
- `http.rs` — `gontrain serve --port 8642 --net X.gtnn [--bind 127.0.0.1]`: minimal HTTP/1.1 (std::net, thread per connection,
  keep-alive optional), hand-written JSON parse/serialise, CORS (`Access-Control-Allow-Origin: *`, OPTIONS preflight).
  Endpoints (JSON bodies; coordinates in GTP form like "D4" and "pass"):
  `POST /api/new {size, komi, handicap?, rules?:"chinese"}` → `{id, size, komi, to_move, board, moves}`;
  `POST /api/play {id, move, color?}` → state or `{error}` for illegal moves (with reason: occupied/ko/superko/suicide);
  `POST /api/genmove {id, visits?, play?:true}` → `{move, winrate, scoreLead, top:[...], state}`;
  `POST /api/analyze {id | {size, komi, moves:[...]}, visits?}` → `{winrate, scoreLead, top:[{move, visits, winrate, scoreLead,
  prior, pv:[...]}], ownership:[N*N]}`; `POST /api/undo {id}`; `GET /api/state?id=`; `GET /api/health` → net name, sizes, version.
  Games kept in memory with an LRU cap. Write `docs/API.md` with request/response examples (curl).
- `wasm.rs` (cfg target wasm32) — C-ABI exports: `gt_alloc/gt_free`, `gt_new(size, komi)`, `gt_play(game, point)`,
  `gt_genmove(game, visits)`, `gt_analyze(game, visits)` returning a pointer to a JSON string in linear memory, `gt_load_net(ptr,len)`.
  Single-threaded search. `web/gontrain.js` (plain ES module, no deps) wraps it; `web/index.html` = minimal clickable 9x9 board
  that plays against it. `scripts/build_wasm.sh` builds it and copies the `.wasm` to `web/`.
- `main.rs` — subcommands above plus `bench` (fixed position, fixed visits, uniform or given net → prints node count + nps),
  `nneval --net X --size N --moves "D4 C3 ..."` (prints policy logits/win/score/ownership as JSON for parity checks),
  `bench-board` (random playouts/s on 9x9 and 19x19).

## Verification (required)

- Rules tests: capture of multi-stone groups, snapback, simple ko, a 3-position superko cycle (triple ko style) rejected,
  suicide rejected, multi-group capture with self-atari, Tromp-Taylor scoring of hand-made final positions incl. seki and dame.
- Feature encoding goldens for 3 hand-written positions (exact planes).
- nn: build a random tiny net in the test (write a GTNN file from the test), check the SIMD path == scalar reference to 1e-4,
  and colour/rotation equivariance is NOT expected (no symmetry in weights) — instead test that a net whose weights are
  set to a known pattern produces hand-computed outputs.
- Self-play smoke: `gontrain selfplay --evaluator uniform --size 9 --games 20` produces a GTD1 file whose record count and
  layout parse correctly (write a small Rust reader test).
- GTP smoke and HTTP smoke tests (start server on an ephemeral port in a test, call endpoints, parse JSON).
- `cargo build --release --target wasm32-unknown-unknown -p gontrain --lib` (or the crate layout you choose) succeeds.
- Report: bench-board playouts/s (9x9, 19x19), CPU nn evals/s for b6c64 on 9x9 (random weights) at batch 1 and 32, single
  thread, on this machine (run niced: `nice -n 15`; the machine is busy with other jobs, keep tests ≤ 8 threads).

Commit in logical steps on your branch. Final report: what is done, test output summary, perf numbers, deviations from DESIGN.md.
