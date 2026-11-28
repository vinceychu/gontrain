# Task: trainer + loop strength (Python, `trainer/` and `scripts/`)

Read DESIGN.md, docs/STATUS.md, trainer/README.md, scripts/loop.sh first. Do not touch `engine/` (another builder adds
GPU gating via `gontrain match --a server:SOCK --b server:SOCK` and GTD1 v2 with `q_value`/`q_score` fields; code to
those interfaces but keep everything working with GTD1 v1 and CPU gating). On this machine CUDA torch is in the user
site (~/.local); if your sandbox only has CPU torch, keep GPU code paths simple and say what you could not run.

1. **Training quality (KataGo-proven):**
   - EMA (or SWA) of weights; export the EMA net.
   - Policy-surprise weighting is optional; required: **auxiliary short-term value targets** when GTD1 v2 is present
     (blend final outcome with `q_value`, weight configurable), score target blend with `q_score`.
   - LR schedule per generation (warmup + cosine), gradient clipping, check that no loss is nan (fail loudly).
   - Net growth: `--grow-from` that initialises a bigger net (more blocks / channels) from a smaller checkpoint
     (copy matching tensors, zero-init new residual branches) so the loop can step b6c64 → b10c128 → b15c192
     without restarting from scratch. Loop env `GROW_AT_GEN="10:10:128,30:15:192"`.
2. **GPU gating in loop.sh:** if the engine supports `server:` in match (`gontrain match --help` or a dry run), start a
   second eval server for the candidate on its own socket and gate with both on the GPU; otherwise keep CPU gating.
3. **Anchors after each promotion** (`scripts/anchors.sh NET`): 200 games vs GNU Go 3.8 level 10
   (`gnugo --mode gtp --level 10 --chinese-rules`) and 200 vs KataGo b6c96 (`VISITS=100 ~/weiqi/anchors/katago/anchor.sh`),
   Gontrain at fixed visits (400), 9x9, komi 7.5, append to `anchors.tsv` (gen, net, opponent, games, W, L, score,
   elo, ci95, date). Run it in the background from the loop so it does not stall self-play; nice 15; ≤ 4 threads.
   `scripts/elo_report.py` writes `docs/ELO.md` (table + cumulative Elo + anchors) and `elo.png`.
4. **Browser net:** after each promotion, also train/distil a **b4c32** net on the same window (fewer steps) and export
   it to `web/nets/gontrain-b4c32.gtnn`, plus record its anchor-free strength vs the main net (100 games). Do not
   commit large binaries automatically; write them to the path and let the orchestrator commit.

Tests (pytest): EMA export, grow-from copies tensors and the grown net's outputs equal the small net's at init (to 1e-5,
zero-init branches), GTD1 v2 reader, anchors.tsv parser, elo_report on a synthetic tsv.
Report in DELEGATE_REPORT.md: what changed, test output, deviations.
