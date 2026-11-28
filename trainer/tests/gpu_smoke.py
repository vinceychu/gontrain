"""GPU smoke run (not part of pytest): synthetic GTD1 with learnable targets, then train.

    python3 tests/gpu_smoke.py OUTDIR [n_positions=100000] [steps=2000]

Targets: policy = an empty point adjacent to the last move (plane 7), value = sign(own - opp stones),
score = own - opp, ownership = stone colours. Training accuracy must rise clearly.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gontrain_trainer.data import GTD1Writer  # noqa: E402

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
N = 9; rng = np.random.default_rng(0)
nb = [[q for q in (p - N, p + N, p - 1 if p % N else -1, p + 1 if p % N != N - 1 else -1) if 0 <= q < N * N]
      for p in range(N * N)]
data = out / "data"; data.mkdir(exist_ok=True)
with GTD1Writer(data / "sp_smoke_9_0000.gtd", N) as w:
    for _ in range(n):
        board = rng.choice([0, 1, 2], size=N * N, p=[0.6, 0.2, 0.2])
        planes = np.zeros((12, N * N), np.float32)
        planes[0] = 1; planes[1] = board == 1; planes[2] = board == 2
        last = int(rng.choice(np.flatnonzero(board > 0))) if (board > 0).any() else 0
        planes[7, last] = 1
        empties = [q for q in nb[last] if board[q] == 0]
        pol = np.zeros(N * N + 1, np.float32)
        if empties:
            for q in empties:
                pol[q] = 1.0 / len(empties)
        else:
            pol[N * N] = 1.0
        d = int((board == 1).sum() - (board == 2).sum())
        own = np.where(board == 1, 1, np.where(board == 2, -1, 0)).astype(np.int8)
        w.write(planes.reshape(12, N, N), [0.5, 0, 0, -2 / 3, 1], pol, 1.0 if d > 0 else -1.0, float(d), own, 1.0)
print("wrote", n, "positions", flush=True)
cmd = ["nice", "-n", "15", sys.executable, "-m", "gontrain_trainer.train", "--data", str(data), "--size", "9",
       "--F", "64", "--B", "6", "--batch", "256", "--steps", str(steps), "--out", str(out / "run"),
       "--export", str(out / "smoke.gtnn"), "--print-every", "200", "--gpu-mem-gb", "4"]
sys.exit(subprocess.call(cmd, cwd=Path(__file__).resolve().parents[1]))
