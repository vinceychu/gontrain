#!/usr/bin/env python3
"""Parity check: PyTorch (trainer) vs Rust (`gontrain nneval`) on the same GTNN net and position.

    python3 scripts/parity.py [NET.gtnn] [GONTRAIN_BIN]

Exports a random b6c64 net if none is given. Position: B E5, W C3, B G7 on 9x9 (White to move);
the input planes are hand-encoded here from DESIGN.md, so this also checks the engine's feature encoder.
Fails (exit 1) if any output differs by more than 1e-4.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from gontrain_trainer.export import load_gtnn  # noqa: E402

net = sys.argv[1] if len(sys.argv) > 1 else None
binary = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "target/release/gontrain")
if net is None:
    net = str(Path(tempfile.mkdtemp()) / "rand.gtnn")
    subprocess.run([sys.executable, "-m", "gontrain_trainer.export", "--random", "--F", "64", "--B", "6",
                    "--out", net], cwd=ROOT / "trainer", check=True, capture_output=True)

N = 9
def pt(col, row):
    return (N - row) * N + "ABCDEFGHJ".index(col)

planes = np.zeros((12, N * N), np.float32)
planes[0] = 1
e5, c3, g7 = pt("E", 5), pt("C", 3), pt("G", 7)
planes[1, c3] = 1                 # own = White (to move)
planes[2, [e5, g7]] = 1           # opponent = Black
planes[7, g7] = 1; planes[8, c3] = 1; planes[9, e5] = 1   # last 1..3 moves
glob = np.array([[7.5 / 15, 0, 0, (N - 13) / 6, 1]], np.float32)

model = load_gtnn(net).eval()
with torch.no_grad():
    out = model(torch.from_numpy(planes.reshape(1, 12, N, N)), torch.from_numpy(glob))
rust = json.loads(subprocess.run([binary, "nneval", "--net", net, "--size", "9", "--moves", "E5 C3 G7"],
                                 check=True, capture_output=True, text=True).stdout)
diffs = {
    "policy": float(np.abs(out["policy_logits"][0].numpy() - np.array(rust["policy_logits"])).max()),
    "win": abs(torch.softmax(out["value_logits"], 1)[0, 0].item() - rust["win"]),
    "score": abs(out["score"][0].item() - rust["score"]),
    "ownership": float(np.abs(out["ownership"][0].numpy() - np.array(rust["ownership"])).max()),
}
print(json.dumps(diffs))
sys.exit(0 if max(diffs.values()) < 1e-4 else 1)
