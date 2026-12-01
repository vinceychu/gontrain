# Gontrain — design

Gontrain (围棋 weiqi) is a from-scratch Go engine trained only on its own self-play, AlphaZero/KataGo style.
Sibling of Tianji (chess): same rules of the house — zero-dependency Rust engine, measure everything,
verification loops before long jobs, every promotion gated by matches.

Goal: 9x9 first, then 13x13 and 19x19; measured against GNU Go and a small KataGo net at fixed visits;
playable from Sabaki/GoGui (GTP), from Koxinga (HTTP/JSON API) and offline in the browser (WASM).

## Layout

- `engine/` — crate `gontrain`, **zero external dependencies** (std only). Board, rules, features, net inference,
  MCTS, GTP, self-play, match runner, HTTP API, WASM exports. One binary `gontrain` with subcommands.
- `trainer/` — PyTorch: model, GTD1 data loader, training, GTNN export, batched GPU eval server. Not a dependency of the engine.
- `scripts/` — the loop (self-play → train → gate → promote), strength checks vs GNU Go / KataGo, Elo log.
- `web/` — WASM build output + a tiny JS wrapper + demo page.
- `nets/` — released nets (small one embedded in the WASM build).

## Coordinates and moves

Board size N (2..=19). Point index `p = row*N + col`, row 0 = top row (GTP row N), col 0 = column A.
GTP letters skip `I` (A..H, J..T). Move = point index, or `PASS = N*N`. Colours: Black moves first.

## Rules (fixed for training)

- Chinese area scoring, Tromp-Taylor style: score = stones + empty regions that reach only one colour. Komi 7.5 (configurable).
- Suicide illegal. **Positional superko**: a move is illegal if the resulting whole-board position (stones only) occurred before.
  Implemented with 64-bit Zobrist hashes of every past position.
- Game ends after two consecutive passes, or at `3*N*N` moves (scored as is).
- Self-play scores games strictly by Tromp-Taylor at the end, so the net must learn to capture dead stones before passing.
  Pass is always legal; MCTS decides. In self-play only, moves that fill a single-point true eye of one's own are pruned.
- Handicap (API/GTP only, never in training): fixed placements, Black's stones, White moves first.

Board implementation must be fast: string (group) tracking with union-find or linked lists, incremental liberty counts,
capture, simple-ko point, superko set; `cargo test` includes known positions (captures, snapback, ko, superko cycle, suicide,
scoring of seki/dame). `gontrain perft <N> <depth>`-style random-playout benchmark prints playouts/s.

## Net inputs (side-to-move perspective)

Spatial planes, C = 12, each N×N (float 0/1):

| plane | meaning |
|---|---|
| 0 | on board (all ones) |
| 1 | own stones |
| 2 | opponent stones |
| 3 | stones (either colour) in a group with exactly 1 liberty |
| 4 | … exactly 2 liberties |
| 5 | … exactly 3 liberties |
| 6 | illegal empty points for the side to move (ko / superko / suicide) |
| 7..11 | point of the move played k = 1..5 plies ago (0 if pass or none) |

Global features, G = 5: `g0 = komi_stm / 15` (komi from the side to move's view: +komi if White to move, −komi if Black),
`g1` = 1 if previous move was pass, `g2` = 1 if the move before that was pass, `g3 = (N − 13) / 6`, `g4 = 1` (bias).

All outputs are from the side to move's perspective too.

## Network (fully convolutional; one net works on every board size)

Notation: F filters, B blocks, conv3 = 3×3 conv with zero padding, conv1 = 1×1 conv. BatchNorm exists only in training;
export folds it into the preceding conv's weight and bias, so inference is conv + bias only. `gpool(x)` over on-board points
= concat(the per-channel means, then the per-channel maxes), masked by input plane 0 (2·ch values, means first).

```
trunk  = conv3(C→F)(planes) + linear_g(G→F)(globals) broadcast per channel
block i (i = 0..B-1):
  a = relu(trunk)
  h = conv3_1(F→F)(a)
  if i % 3 == 2:  h += linear_gp(2F→F)(gpool(relu(h)))   broadcast per channel   (KataGo-style global pooling block)
  h = conv3_2(F→F)(relu(h))
  trunk = trunk + h
t = relu(trunk)
policy:  p = relu(conv1_p(F→P)(t));  logits[point] = conv1_p2(P→1)(p);  logits[PASS] = linear_pass(2P→1)(gpool(p))
value:   v = relu(conv1_v(F→V)(t));  ownership[point] = tanh(conv1_own(V→1)(v))
         u = relu(linear_v1(2V→H)(gpool(v)));  o = linear_v2(H→3)(u)
         win_prob = softmax(o[0], o[1])[0];   score_lead = 20 * o[2]   (points, side to move)
```

Defaults: P = V = 32, H = 64. 9x9 ladder: b6c64 → b10c128 → b15c192. WASM net: b4c32.
Policy logits for off-board / illegal points are masked to −inf before softmax by the engine.

## Net file format "GTNN" (version 1), little-endian

```
magic   [u8;4] = b"GTNN"
version u32 = 1
C G F B P V H   u32 × 7
ntensor u32
repeat ntensor times:
  name_len u32, name [u8; name_len] (ASCII), ndim u32, dims u32 × ndim, data f32 × prod(dims)
```

Tensor names (conv weights are `[out][in][kh][kw]`, linear weights `[out][in]`):
`trunk.conv.w/b`, `trunk.glin.w/b`, `blocks.{i}.conv1.w/b`, `blocks.{i}.conv2.w/b`, `blocks.{i}.gpool.w/b` (only i%3==2),
`policy.conv.w/b`, `policy.conv2.w/b`, `policy.pass.w/b`, `value.conv.w/b`, `value.own.w/b`, `value.fc1.w/b`, `value.fc2.w/b`.
The engine rejects files with missing or wrongly shaped tensors.
Parity contract: trainer `export.py` + engine `gontrain nneval` must agree to 1e-4 on policy logits, win prob, score, ownership.

## Self-play data format "GTD1" (engine writes, trainer reads)

File = header then fixed-size records, all little-endian:

```
magic [u8;4] = b"GTD1", version u32 = 2 (or 1), N u32, C u32 (=12), G u32 (=5)
record:
  planes     u8  × ceil(C*N*N/8)   bit-packed, plane-major then point index, LSB first
  globals    f32 × G
  policy     f32 × (N*N+1)          normalised root visit distribution (after removing forced playouts / noise effects)
  value      f32                    final game result for the side to move: +1 win, −1 loss
  score      f32                    final Tromp-Taylor score margin for the side to move (komi included)
  ownership  i8  × N*N              final ownership for the side to move: +1 own, −1 opponent, 0 dame/seki
  weight     f32                    policy-loss weight: 1 for full searches, 0 for fast searches (playout cap randomization)
  -- version 2 only --
  q_value    f32                    root search value for the side to move, value scale: 2·winrate − 1 ∈ [−1, 1]
  q_score    f32                    root search score lead for the side to move (points)
```

Record size v1 = `ceil(12·N²/8) + 4·5 + 4·(N²+1) + 4 + 4 + N² + 4`; v2 = v1 + 8. Readers dispatch on the header
version. `gontrain selfplay` writes v2 by default; `--gtd-version 1` writes v1 (no q fields).

One file per (self-play run, board size); written in chunks named `sp_<run>_<N>_<seq>.gtd`.

## Search (PUCT MCTS)

- PUCT with `cpuct` ≈ 1.1, FPU reduction (parent value − 0.2·sqrt(visited policy mass)), virtual loss for batching.
- Utility = winrate + `score_utility` · tanh(score_lead / 20) (small, like KataGo; helps late-game play).
- Self-play: Dirichlet noise at root (α = 0.03·361/N², ε = 0.25), playout cap randomization (25% of moves full search,
  e.g. 400 visits on 9x9; others 80 with no noise, weight 0), temperature 1 for the first N²/8 moves then → 0.
- Self-play full searches (KataGo; flags default on for `selfplay`, always off for play/GTP/HTTP/match):
  root policy softmax temperature 1.03 (`--policy-temp`), root **forced playouts** — a root child with prior P gets at least
  `sqrt(k·P·total_child_visits)` visits, k = 2 (`--forced-playouts on|off|K`) — and **policy target pruning**
  (`--prune-policy`): before writing the policy, every non-best child loses up to its forced playouts, but never so many
  that its PUCT value would exceed the most-visited child's; children left with ≤ 1 visit are dropped. With pruning on, the
  target is the pruned visit share (and the move is sampled from it); with pruning off it is the visit share with noise
  reweighted out (`visits · base_prior / prior`).
- Self-play fast searches count the reused subtree's visits toward their budget (KataGo's visit limit; `--fast-reuse off`
  adds `fast-visits` fresh visits instead). Full searches always add `full-visits` fresh visits.
- Self-play runs at most `--threads` (≤ 8) worker threads; each multiplexes `parallel-games / threads` games and sends
  one batch of leaves from all of them per evaluator call (one socket round trip per round for `server:`).
- Batched leaf evaluation; evaluator is either `cpu:<net.gtnn>` (built-in Rust inference) or `server:<unix socket>` (GPU server).

### Search tuning knobs

Every play path (`match` seats, `gtp`, `serve`, `selfplay`) builds its search options on `SearchOpts::from_env()`, so these
environment variables change the search without a rebuild. Parsed once per process; an invalid value prints one
`gontrain: ignoring ...` warning and keeps the default. `match`, `gtp`, `serve` and `selfplay` print the effective values
on one `search: ...` stderr line. Unset = today's search, bit for bit (`bench` always uses the compiled-in defaults).

| Variable | Default | Meaning |
|---|---|---|
| `GONTRAIN_CPUCT` | 0.8 | PUCT exploration constant (> 0). |
| `GONTRAIN_FPU` | 0.2 | FPU reduction: unvisited child's q = FPU base − FPU · sqrt(visited policy mass) (≥ 0). |
| `GONTRAIN_SCORE_UTILITY` | 0.1 | Static score term `su · tanh(score/20)` in the utility (≥ 0). |
| `GONTRAIN_BATCH` | 2 play / 8 self-play | Leaves gathered per evaluator call (≥ 1). |
| `GONTRAIN_LCB` | off | `on|off`: LCB final-move selection at temperature 0 (play only). |
| `GONTRAIN_LCB_Z`, `GONTRAIN_LCB_MIN_FRAC` | 1.96, 0.1 | LCB z multiplier; visit floor as a fraction of the most-visited child. |
| `GONTRAIN_CPUCT_LOG` | 0 (off) | KataGo cpuct growth: `cpuct + CPUCT_LOG · ln((parent_visits + BASE) / BASE)`, in selection and policy-target pruning (≥ 0). |
| `GONTRAIN_CPUCT_BASE` | 500 | `BASE` above (> 0). |
| `GONTRAIN_FPU_PARENT_AVG` | off | `on|off`: FPU base = the parent's mean backed-up utility (its own view; the network utility while it has 1 visit) instead of its network utility. |
| `GONTRAIN_FPU_ROOT` | unset | FPU reduction at the root only (≥ 0); unset = `GONTRAIN_FPU`. KataGo uses a smaller one at the root. |
| `GONTRAIN_SYMMETRY` | off | `on|off`: each leaf is evaluated under a random one of the 8 board symmetries (planes transformed before batching, policy and ownership mapped back; pass and globals unchanged). Works for every evaluator; drawn from the search RNG, so a fixed seed is reproducible (single-threaded search). |
| `GONTRAIN_DYN_SCORE` | 0 (off) | Dynamic score utility: adds `DYN · tanh((score − root_score) / 10)`, `root_score` = the root's mean score (root view, sign-flipped per ply), taken at the start of each search (reused tree, else the root's network eval) and fixed during it (≥ 0). |

Utilities here are on [0, 1] (KataGo: [−1, 1]), so KataGo utility-scale constants (score utility, dynamic score) halve;
e.g. KataGo's `dynamicScoreUtilityFactor 0.3` ≈ `GONTRAIN_DYN_SCORE=0.15`.

## GPU eval server protocol (`trainer/evalserver.py`, Unix socket)

Request (little-endian): `u32 n, u32 N`, then n × (`f32 C*N*N planes`, `f32 G globals`).
Reply (little-endian): n × (`f32 N*N+1 policy logits`, `f32 win_prob`, `f32 score_lead`, `f32 N*N ownership`).
The server batches across connections, runs fp16 on CUDA, and caps its GPU memory (default 4 GiB) — the 5090 is shared.

## Interfaces

- **GTP** (`gontrain gtp`): standard commands + `lz-analyze` / `kata-analyze` (Sabaki, GoGui, Lizzie), `kata-genmove_analyze`,
  `gontrain-ownership`. Output per move: `info move D4 visits 123 winrate 0.5432 scoreLead 1.2 prior 0.12 order 0 pv D4 C3 …`
  (kata format; lz format uses winrate × 10000 integers).
- **HTTP/JSON** (`gontrain serve --port 8642`, std::net only, CORS on, for Koxinga): `POST /api/new`, `/api/play`,
  `/api/genmove`, `/api/analyze`, `/api/undo`, `GET /api/state`, `GET /api/health`. See `docs/API.md`.
- **WASM** (`wasm32-unknown-unknown`, no wasm-bindgen): C-ABI exports + `web/gontrain.js` wrapper; small net embedded.

## Testing protocol

- `cargo test --release`: rules suite, superko, scoring, feature encoding goldens, GTNN loading, inference vs reference vectors.
- `gontrain bench`: fixed search on a fixed position with a fixed net → node count = search signature for the commit.
- Gating: new net vs current best, 9x9, fixed visits (e.g. 400), ≥ 400 games, colours alternated, promote if score ≥ 55%
  and the SPRT-style bound excludes ≤ 0 Elo. Elo of each promoted net is logged in `elo.tsv` (cumulative, anchored at net0 = 0).
- `gontrain match --a SPEC --b SPEC`, SPEC = `uniform | cpu:NET | server:SOCK | gtp:CMD`. GPU gating = one eval server
  per net, `--a server:cand.sock --b server:best.sock`; `--parallel-games P` (default 32 when a side is `server:` and
  neither is `gtp:`, else 1) plays P games at once.
- `gontrain mock-evalserver --socket SOCK` answers the eval-server protocol instantly with hash-based heads
  (tests and engine-side profiling without a GPU).
- `gontrain match` ends with one machine-readable line that `scripts/loop.sh` parses:
  `RESULT games=G a_wins=W b_wins=L draws=D score=S elo=E ci95=C` (S in %, E/C Elo of A vs B); with
  `--paired-openings on` it ends with ` openings=N` (distinct openings).
- Match openings: by default each internal seat samples its own first `--opening-plies` (2) plies at temperature 1; a GTP
  seat never randomises. `--paired-openings on`: the runner samples each K-ply opening itself (temperature 1 from a
  `--opening-visits` (32) search with A's evaluator if A is internal, else B's, else uniform random legal non-pass
  non-own-eye moves; openings with a pass or a game end are resampled) and plays it twice with colours swapped (games 2i
  and 2i+1), sent to both seats as normal moves, no temperature afterwards. Same openings for any `--parallel-games`.
- External anchors: GNU Go 3.8 level 10, KataGo small net at fixed visits; reported as Elo with error bars, never from < 200 games.

## Being a good neighbour on the 5090

Tianji datagen runs there at ~19 cores. All Gontrain jobs run `nice -n 15`, self-play uses ≤ 8 threads by default,
the eval server and trainer cap GPU memory (`torch.cuda.set_per_process_memory_fraction`) and leave ≥ 8 GiB free.
