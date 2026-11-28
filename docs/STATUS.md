# Status (2026-11-28)

Measured on 5090v1 (Zen 5, RTX 5090) while Tianji datagen and other jobs were running; all runs `nice -n 15`. Numbers are noisy.

| Check | Result |
|---|---|
| `cargo test --release` | 39 passed (rules incl. superko/snapback/seki, features goldens, nn SIMD vs scalar, GTD1, GTP, HTTP, MCTS); random-playout consistency on 5/9/13/19 |
| `python3 -m pytest -q trainer/tests` | 13 passed (CUDA) |
| `scripts/parity.py` (PyTorch vs Rust, random b6c64, hand-encoded planes) | max diff 8e-8 (policy, win, score, ownership) |
| `gontrain bench-board` | 10.8k random playouts/s 9x9, 1.1k 19x19 (1 thread) |
| `gontrain bench-nn` b6c64 9x9, 1 thread | ~850 evals/s batch 1, ~920 batch 32 |
| eval server (GPU, fp16) b6c64 9x9, batch 256 | ~122k evals/s |
| trainer b6c64 9x9 batch 256 | ~17k pos/s (data-loader bound) |
| `gontrain selfplay --evaluator uniform` | ~4k pos/s, 8 parallel games, GTD1 read back by the trainer |
| `gontrain match ... --b gtp:"gnugo ..."` | works, prints the `RESULT` line |
| HTTP (`gontrain serve`) | new/play/genmove/analyze/undo/state/health, CORS; stateless analyze runs without holding the store lock |
| WASM | `web/gontrain.wasm` 185 KB; Node: 64 visits in ~74 ms with the embedded b4c32 net; `gt_load_net` loads a GTNN |

Known limits: in-game `/api/genmove` and `/api/analyze` still serialize on one lock; board speed is far from KataGo's;
the embedded WASM net is untrained until the first promoted b4c32 net replaces it.
