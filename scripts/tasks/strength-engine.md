# Task: engine strength + throughput (crate `gontrain`, `engine/`)

Read DESIGN.md and docs/STATUS.md first. Zero external crates, keep every existing CLI flag, HTTP endpoint and output line
working (additive changes only — Koxinga depends on docs/API.md). `cargo test --release` must stay green; add tests for
everything below. Do not touch `trainer/`. Run builds/tests with `nice -n 15`, ≤ 8 threads (the machine is shared).

1. **GPU gating.** `gontrain match` must accept `server:<socket>` specs for both sides (two eval servers, one per net),
   so `scripts/loop.sh` can gate on the GPU instead of the CPU. Same `RESULT` line.
2. **KataGo search improvements for self-play targets** (behind flags, defaults on for selfplay, off for play):
   - forced playouts at the root (`k·sqrt(P·total)`, k = 2) and **policy target pruning** before writing the visit
     distribution to GTD1 (subtract forced visits that PUCT would not have chosen; drop 1-visit children);
   - root policy softmax temperature 1.03 (selfplay only);
   - record per position the root's **search value and search score** (new GTD1 version 2 fields `q_value f32`,
     `q_score f32` appended to each record; bump version to 2, keep reading/writing v1 with a flag). Update DESIGN.md GTD1.
3. **Self-play speed.** Profile `selfplay --evaluator server:...` (perf or timers): board ops, tree ops, feature
   encoding, socket. Target ≥ 2× positions/s vs current at the same visits. Ideas: incremental feature encoding, avoid
   per-node Vec allocations (arena), cheaper Board clone (copy-make with fixed arrays), legal-move cache.
   Report before/after numbers.
4. **Ladder planes** are NOT required (keep the 12-plane contract).

Report in DELEGATE_REPORT.md: what changed, test output, before/after positions/s and evals/s, any contract change.
