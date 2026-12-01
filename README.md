# Gontrain

A from-scratch, zero-dependency Rust Go (围棋 weiqi) engine with a policy/value/score/ownership net trained only on its own self-play,
AlphaZero/KataGo style. GTP for Sabaki/GoGui, an HTTP/JSON API for Koxinga, and a WASM build for offline play in the browser.
See [DESIGN.md](DESIGN.md).

## Matches

`gontrain match --a SPEC --b SPEC --size 9 --games 400 --visits 400`, SPEC = `uniform | cpu:NET | server:SOCK | gtp:COMMAND`.

| Flag | Default | Meaning |
|---|---|---|
| `--parallel-games P` | 32 with a `server:` side and no `gtp:`, else 1 | Games played at once. |
| `--opening-plies K` | 2 | Plies sampled at temperature 1 (by each internal seat itself; with paired openings, the opening length). |
| `--paired-openings on\|off` | off | The runner samples each K-ply opening and plays it twice with colours swapped; works with GTP seats (KataGo). Adds `openings=N` to the `RESULT` line. |
| `--opening-visits V` | 32 | Visits of the opening-sampling search (A's evaluator, else B's, else uniformly random moves). |

Search knobs (`GONTRAIN_*` environment variables) are listed in DESIGN.md, "Search tuning knobs".
