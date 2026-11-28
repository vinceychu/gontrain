#!/usr/bin/env python3
"""Plot cumulative Elo from elo.tsv -> elo.png (needs matplotlib; skips cleanly)."""

import csv
import sys
from pathlib import Path


def main() -> None:
    tsv = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("elo.tsv")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("elo.png")
    gens, elos, cis = [], [], []
    with open(tsv) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            try:
                gens.append(int(row["gen"]))
                elos.append(float(row["cumulative_elo"]))
                cis.append(float(row.get("elo_ci95", "0") or 0))
            except (KeyError, ValueError):
                continue
    if not gens:
        print("no plottable rows")
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping elo.png")
        return
    plt.figure(figsize=(8, 5))
    plt.errorbar(gens, elos, yerr=cis, fmt="o-", capsize=3)
    plt.xlabel("generation")
    plt.ylabel("cumulative Elo (net0 = 0)")
    plt.title("Gontrain Elo")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
