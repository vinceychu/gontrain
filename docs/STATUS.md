# Status (2026-11-28)

Measured on 5090v1 (Zen 5, RTX 5090) while Tianji datagen and other jobs were running; all runs `nice -n 15`. Numbers are noisy.

| Check | Result |
|---|---|
| `cargo test --release` | 51 passed (2026-11-28, engine strength task); was 39 passed (rules incl. superko/snapback/seki, features goldens, nn SIMD vs scalar, GTD1, GTP, HTTP, MCTS); random-playout consistency on 5/9/13/19 |
| `python3 -m pytest -q trainer/tests` | 13 passed (CUDA) |
| `scripts/parity.py` (PyTorch vs Rust, random b6c64, hand-encoded planes) | max diff 8e-8 (policy, win, score, ownership) |
| `gontrain bench-board` | 10.8k random playouts/s 9x9, 1.1k 19x19 (1 thread) |
| `gontrain bench-nn` b6c64 9x9, 1 thread | ~850 evals/s batch 1, ~920 batch 32 |
| eval server (GPU, fp16) b6c64 9x9, batch 256 | ~122k evals/s |
| trainer b6c64 9x9 batch 256 | ~17k pos/s (data-loader bound) |
| `gontrain selfplay --evaluator uniform` | ~4k pos/s, 8 parallel games, GTD1 read back by the trainer |
| `gontrain selfplay --evaluator server:` vs `mock-evalserver` (instant fake GPU), 9x9, 400/80 visits, 128 games, `--threads 8 --parallel-games 128` | before ~1.5k pos/s, ~237k evals/s, ~3.9 ms CPU/position (128 threads); after ~4.5k pos/s, ~700k evals/s, ~1.0 ms CPU/position (8 threads). The real GPU server (~122k evals/s for b6c64) is now the limit |
| `gontrain match --a server:A --b server:B` | 32 games in parallel by default; 64 games × 200 visits 9x9 in 0.7 s against two mock servers (was sequential: 16 games in 2.3 s) |
| `gontrain match ... --b gtp:"gnugo ..."` | works, prints the `RESULT` line |
| HTTP (`gontrain serve`) | new/play/genmove/analyze/undo/state/health, CORS; stateless analyze runs without holding the store lock |
| WASM | `web/gontrain.wasm` 185 KB; Node: 64 visits in ~74 ms with the embedded b4c32 net; `gt_load_net` loads a GTNN |

Known limits: in-game `/api/genmove` and `/api/analyze` still serialize on one lock; board speed is far from KataGo's;
the embedded WASM net is untrained until the first promoted b4c32 net replaces it.
