# Gontrain trainer

PyTorch trainer for the Gontrain net (see `../DESIGN.md`). Python ≥ 3.11,
deps: torch + numpy only. Tests: pytest.

## Setup

```sh
cd trainer
# On 5090v1 the CUDA torch lives in ~/.local (user site), which a venv does not see: use plain python3.
# Elsewhere: python3 -m venv --system-site-packages .venv
.venv/bin/pip install torch numpy             # only if system torch missing
.venv/bin/python -m pytest tests/
```

## Modules (`python -m gontrain_trainer.<mod>`)

- `model` — `GoNet(C=12, G=5, F, B, P=32, V=32, H=64)`, exactly DESIGN.md's
  architecture. BatchNorm after every conv in training (`use_bn=True`);
  `masked_gpool` pools only over on-board points (plane 0): masked mean + max.
- `export` — folds BN into conv weight/bias, writes GTNN v1 with the exact
  tensor names/shapes; `load_gtnn()` reads it back into an inference-only
  model (no BN). CLI:
  `--random --F 64 --B 6 --out x.gtnn` (net0 alternative),
  `--ckpt prev.pt --out x.gtnn`, `--dump-ref out.json` (inputs+outputs for 4
  random positions, for the engine parity test).
- `data` — GTD1 reader (`GTD1File`, numpy memmap + structured dtype, bit
  unpack), `GTD1Writer` for tests/synthetic data, and `GTD1Dataset`: a
  shuffling window over the most recent `window` positions across all
  matching `*.gtd` files (KataGo-style sliding window over the file-name
  ordering), with random 8-fold dihedral augmentation applied consistently to
  planes, policy (PASS kept) and ownership. Reads GTD1 v1 and v2; v2 records
  expose `q_value`/`q_score` (NaN for v1).
- `ema` — `EMA(model, decay)`: shadow weights updated after every optimizer
  step (all floating params + buffers, incl. BN running stats).
- `remap` — `remap_state_dict(src_sd, dst_model)`: grow/shrink a net from a
  checkpoint. Copied tensors keep their values; new F channels are zeroed on
  the producer side and random on the reader side, so the grown net's outputs
  equal the small net's at init while the new channels still get gradient;
  new residual blocks get a zeroed conv2 (exact identity at init).
- `train` —
  `python -m gontrain_trainer.train --data DIR --window 2000000 --size 9
   --F 64 --B 6 --batch 256 --steps S --lr 2e-3 --init prev.pt
   --out runs/ID --export nets/ID.gtnn`
  AdamW + bf16 autocast. Losses: policy soft-CE weighted by record weight
  (off-board/plane-6-illegal masked, PASS always allowed), value CE,
  score smooth-L1 on score/20, ownership `1.5/(N*N)` × sum of squared errors
  (= 1.5/N² per point), L2 via AdamW weight decay (`--wd`, default 1e-4).
  Logs stdout + `runs/ID/log.tsv` (step, losses, policy top-1 acc, value acc,
  pos/s). Checkpoints `runs/ID/ckpt_last.pt` (model+config+optimizer+step+ema).
  Caps GPU memory via `--gpu-mem-gb` (default 6) and runs `nice(15)`.

  Strength knobs: `--ema-decay` (default 0.999; the exported GTNN is the EMA
  net, raw weights stay in `ckpt["model"]` for the next `--init`),
  `--warmup-steps`/`--lr-min` (per-generation linear warmup + cosine schedule),
  `--clip` (grad-norm clip, default 5.0), non-finite loss aborts loudly, and
  `--grow-from CKPT` initialises a different F/B via `remap` (mutually
  exclusive with `--init`; also works for shrinking, e.g. b6c64 -> b4c32).
  GTD1 v2: `--q-weight` (default 0.5) blends each record's `q_value` into the
  value target (soft CE; `q_value` assumed on the same [-1,1] scale as
  `value`) and `q_score` into the score target; v1 files train unchanged.
- `evalserver` —
  `python -m gontrain_trainer.evalserver --net nets/X.gtnn
   --socket /tmp/gontrain.sock --max-batch 512 --gpu-mem-gb 4`
  Unix-socket server, protocol exactly per DESIGN.md, concurrent clients,
  dynamic batching (≤ max-batch positions or 2 ms), groups by N, fp16 on CUDA
  (fp32 on CPU), hot reload on SIGHUP or net-file mtime change, prints
  evals/s every 10 s.

## The loop (`../scripts/loop.sh`)

Resumable self-play → train → gate → promote loop; state in `runs/loop_state.json`.

```sh
GONTRAIN_BIN=engine/target/release/gontrain bash scripts/loop.sh
# gen0 without a net: EVAL_GEN0=uniform bash scripts/loop.sh
```

Each generation:

1. evalserver on `nets/best.gtnn` (gen0: random-init net, or
   `EVAL_GEN0=uniform` → `--evaluator uniform` and no server).
2. `nice -n 15 $ENGINE selfplay --evaluator server:$SOCKET --threads 8
   --parallel-games 128` in chunks until `TARGET_POSITIONS` (default 200k)
   new GTD1 records exist under `data/`.
3. train from the newest `runs/gen*/ckpt_last.pt` on the sliding window →
   candidate `nets/cand_<k>.gtnn` (+ `runs/gen<k>/`).
4. gate: `$ENGINE match --a server:$CAND_SOCK --b server:$SOCKET --games 400
   --visits 200` when the engine accepts `server:` match specs (GATE_GPU=auto;
   falls back to `cpu:` gating on a startup failure, GATE_GPU=0 forces cpu,
   =1 forces gpu); W/D/L parsed from the match log → score % and Elo ± 95% CI
   via `scripts/elo.py`. Promote at ≥ `PROMOTE`% (default 55) →
   `nets/net<k>.gtnn` + `nets/best.gtnn` (evalserver hot-reloads on mtime),
   append `elo.tsv` (gen, net, games, score, elo_vs_prev, cumulative_elo,
   elo_ci95, date, promoted; cumulative anchored at net0 = 0).
5. on promotion, in the background: `scripts/anchors.sh` (200 games vs GNU Go
   3.8 L10 and vs KataGo b6c96 at fixed visits → `anchors.tsv`, then
   `scripts/elo_report.py` → `docs/ELO.md` + `elo.png`) and
   `scripts/browser_net.sh` (shrinks the promoted ckpt to b4c32, trains fewer
   steps on the same window → `web/nets/gontrain-b4c32.gtnn`, then 100 games
   vs the main net recorded in `anchors.tsv`). Disable with ANCHORS=0 /
   BROWSER_NET=0.
6. `GROW_AT_GEN="10:10:128,30:15:192"` grows F/B at those generations via
   `--grow-from` (b6c64 → b10c128 → b15c192 without restarting).
7. repeat. `scripts/plot_elo.py` → `elo.png` when matplotlib is installed.

Tunables are env vars (see the header of `scripts/loop.sh`). The match-output
parser is a best-effort regex over the `W-D-L`/`score %` formats described in
`scripts/tasks/engine.md`; tighten it once the engine's exact output lands.

## Being a good neighbour on the 5090

All jobs run `nice -n 15`; the trainer caps its CUDA memory
(`torch.cuda.set_per_process_memory_fraction`, `--gpu-mem-gb`, default 6 GiB)
and the eval server defaults to 4 GiB, leaving headroom for other tenants.

## GPU smoke (5090, b6c64 9x9, batch 256)

`python3 tests/gpu_smoke.py /tmp/gt-smoke 100000 2000`: synthetic learnable targets; policy acc 0.69 -> 0.80, value acc 0.98,
~17k pos/s training while the GPU is shared (noisy; data-loader bound at this net size).
