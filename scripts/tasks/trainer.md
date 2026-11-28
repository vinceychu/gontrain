# Task: the Gontrain trainer (`trainer/`, Python + PyTorch)

Read `DESIGN.md` first; the Network, GTNN, GTD1 and eval-server sections are the contract. Do not touch `engine/`
(another builder writes the Rust engine in parallel). Python ≥ 3.11, PyTorch (already installed system-wide on this machine,
torch 2.14, CUDA, RTX 5090). Use `trainer/pyproject.toml` with deps torch + numpy only; tests with pytest.
Create a venv with `python3 -m venv --system-site-packages trainer/.venv` so the system torch is reused (no torch download).

## Files

- `model.py` — `GoNet(C=12, G=5, F, B, P=32, V=32, H=64)` exactly as DESIGN.md (BatchNorm after each conv in training;
  global pooling over on-board mask only: masked mean and masked max, mask = plane 0). Heads return
  `policy_logits [n, N*N+1]`, `value_logits [n, 2]`, `score [n]` (points = 20·o[2]), `ownership [n, N*N]` (tanh).
- `export.py` — fold BN into conv weight/bias, write GTNN v1 with the exact tensor names/shapes; `load_gtnn()` reads it back into
  an inference-only model (no BN). Test: exported+reloaded model == eval-mode original to 1e-5 on random inputs.
  Also `python -m gontrain_trainer.export --random --F 64 --B 6 --out x.gtnn` (random init net, used as net0 alternative)
  and `--dump-ref out.json` writing inputs + outputs for 4 random positions (for the engine's parity test later).
- `data.py` — GTD1 reader (numpy memmap, structured dtype, unpack bits), a shuffling dataset over a window of the most recent
  K million positions across many files (sliding window like KataGo), random 8-fold symmetry augmentation applied consistently
  to planes, policy (keep PASS), ownership. Test with a synthetic GTD1 file written by the test.
- `train.py` — `python -m gontrain_trainer.train --data DIR --window 2000000 --size 9 --F 64 --B 6 --batch 256 --steps S
  --lr 2e-3 --init prev.pt --out runs/ID --export nets/ID.gtnn`: AdamW or SGD+momentum (pick, justify), bf16 autocast,
  losses: policy CE (weighted by record weight), value CE, score Huber (scale 1/20), ownership MSE (weight 1.5/N²… pick and
  document), L2. Logs to stdout + `runs/ID/log.tsv` (step, losses, policy top-1 acc, value acc, pos/s). Checkpoints `.pt`.
  `torch.cuda.set_per_process_memory_fraction` so the trainer uses ≤ 6 GiB; `os.nice(15)`.
- `evalserver.py` — `python -m gontrain_trainer.evalserver --net nets/X.gtnn --socket /tmp/gontrain.sock --max-batch 512
  --gpu-mem-gb 4`: Unix socket server, protocol exactly as DESIGN.md, many concurrent clients, dynamic batching (collect up
  to max-batch or 2 ms), fp16/bf16 inference, mixed board sizes allowed (group by N). Hot reload of the net on SIGHUP or when
  the file's mtime changes. Prints evals/s every 10 s. Test: client in the test sends random positions, compare with direct
  model output.
- `scripts/loop.sh` (repo root `scripts/`) — the training loop, documented in `trainer/README.md`:
  1. start evalserver with `nets/best.gtnn` (gen0: random-init net, or `--evaluator uniform`)
  2. `nice -n 15 engine selfplay --evaluator server:... --threads 8 --parallel-games 128` until W new positions
  3. train from previous checkpoint on the window → candidate `nets/cand_<k>.gtnn`
  4. gate: `engine match --a cpu:cand --b cpu:best --games 400 --visits 200` (or via evalserver); promote if ≥ 55% → copy to
     `nets/net<k>.gtnn` + `nets/best.gtnn`, append `elo.tsv` (gen, net, games, score, elo_vs_prev, cumulative_elo, ±ci, date)
  5. repeat. Resumable (state in `runs/loop_state.json`). Engine binary path via env `GONTRAIN_BIN`.
  The engine CLI is specified in `scripts/tasks/engine.md` (read it; it is being built now — code against that interface).
- `scripts/elo.py` — Elo + 95% CI from W/D/L, used by the loop; `scripts/plot_elo.py` → `elo.png` (matplotlib optional; skip if
  not installed).

## Verification (required)

- pytest: model shapes for N = 9, 13, 19 with one net; masked gpool ignores padding; export round-trip 1e-5; GTD1 round trip;
  symmetry augmentation keeps policy/ownership aligned with planes (check with a hand-made position); evalserver round trip.
- A tiny real run on GPU: synthetic data of 200k positions with a learnable target (e.g. policy = an empty point adjacent to
  the last move, value = sign of stone difference) → training accuracy clearly rises in 2k steps. Report pos/s for b6c64 9x9
  training at batch 256 on the 5090 and evalserver evals/s at batch 256 (the GPU is shared; numbers will be noisy, say so).

Commit on your branch. Final report: what is done, test output, measured throughputs, any deviations from DESIGN.md.
