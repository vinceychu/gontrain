"""Move GTD1 files older than the newest `keep` positions from src to dst.

usage: python -m gontrain_trainer.prune SRC DST KEEP
"""
import sys
from pathlib import Path

from .data import GTD1File


def prune(src: Path, dst: Path, keep: int) -> int:
    files = sorted(src.glob("*.gtd"), key=lambda q: (q.stat().st_mtime, q.name), reverse=True)
    acc, moved = 0, 0
    dst.mkdir(parents=True, exist_ok=True)
    for p in files:
        if acc >= keep:
            p.rename(dst / p.name)
            moved += 1
            continue
        try:
            acc += GTD1File(p).n_records
        except Exception:
            pass
    return moved


if __name__ == "__main__":
    n = prune(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    print(f"pruned {n} files")
