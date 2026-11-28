#!/usr/bin/env python3
"""Strength report: docs/ELO.md + elo.png from elo.tsv and anchors.tsv.

Usage: python3 scripts/elo_report.py [--root DIR]   (default: repo root)

Reads:
  elo.tsv      gate matches between consecutive gens (loop.sh)
  anchors.tsv  external-anchor + browser-net matches (scripts/anchors.sh,
               scripts/browser_net.sh); columns:
               gen, net, opponent, games, W, L, score, elo, ci95, date
Writes:
  docs/ELO.md  markdown: cumulative-Elo table + anchors table
  elo.png      cumulative Elo plot (via scripts/plot_elo.py; skipped w/o mpl)
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ELO_COLS = ["gen", "net", "games", "score", "elo_vs_prev",
            "cumulative_elo", "elo_ci95", "date", "promoted"]
ANCHOR_COLS = ["gen", "net", "opponent", "games", "W", "L",
               "score", "elo", "ci95", "date"]


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if any(r.values())]


def read_anchors(path: Path) -> list[dict]:
    """Parse anchors.tsv -> list of dicts with numeric fields as floats."""
    rows = []
    for r in read_rows(path):
        if not (r.get("opponent") or "").strip():
            continue  # blank/malformed row
        try:
            row = {
                "gen": r.get("gen") or "",
                "net": r.get("net") or "",
                "opponent": r.get("opponent") or "",
                "games": int(float(r.get("games") or 0)),
                "W": int(float(r.get("W") or 0)),
                "L": int(float(r.get("L") or 0)),
                "score": float(r.get("score") or 0),
                "elo": float(r.get("elo") or 0),
                "ci95": float(r.get("ci95") or 0),
                "date": r.get("date") or "",
            }
        except (TypeError, ValueError):
            continue
        if row["games"] > 0:
            rows.append(row)
    return rows


def _f(x, nd=1):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def render_md(elo_rows: list[dict], anchors: list[dict]) -> str:
    out = ["# Gontrain Elo report", ""]
    out.append("Cumulative Elo from `elo.tsv` (gate matches, anchored at net0 = 0),")
    out.append("plus external anchors and browser-net self-matches from `anchors.tsv`.")
    out.append("")
    out.append("## Generations")
    out.append("")
    out.append("| gen | net | games | score % | elo vs prev | cum Elo | ±95% | date | promoted |")
    out.append("|----:|-----|------:|--------:|------------:|--------:|-----:|------|:--------:|")
    for r in elo_rows:
        out.append("| {gen} | {net} | {games} | {score} | {evp} | {cum} | {ci} | {date} | {prom} |".format(
            gen=r.get("gen", ""), net=r.get("net", ""), games=r.get("games", ""),
            score=_f(r.get("score"), 2), evp=_f(r.get("elo_vs_prev")),
            cum=_f(r.get("cumulative_elo")), ci=_f(r.get("elo_ci95")),
            date=r.get("date", ""), prom=r.get("promoted", "")))
    out.append("")
    out.append("## Anchors")
    out.append("")
    if anchors:
        out.append("| gen | net | opponent | games | W | L | score % | elo | ±95% | date |")
        out.append("|----:|-----|----------|------:|--:|--:|--------:|----:|-----:|------|")
        for r in anchors:
            out.append("| {gen} | {net} | {opp} | {g} | {w} | {l} | {s} | {e} | {c} | {d} |".format(
                gen=r["gen"], net=r["net"], opp=r["opponent"], g=r["games"],
                w=r["W"], l=r["L"], s=_f(r["score"], 2), e=_f(r["elo"]),
                c=_f(r["ci95"]), d=r["date"]))
    else:
        out.append("_no anchor matches yet_")
    out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()
    root = Path(args.root)

    elo_rows = read_rows(root / "elo.tsv")
    anchors = read_anchors(root / "anchors.tsv")

    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    md = docs / "ELO.md"
    md.write_text(render_md(elo_rows, anchors))
    print(f"wrote {md}")

    plot = Path(__file__).resolve().parent / "plot_elo.py"
    if (root / "elo.tsv").exists():
        r = subprocess.run([sys.executable, str(plot),
                            str(root / "elo.tsv"), str(root / "elo.png")],
                           capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip())


if __name__ == "__main__":
    main()
