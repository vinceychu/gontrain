#!/usr/bin/env python3
"""Elo + 95% CI from W/D/L results.

Usage:
  python3 scripts/elo.py W D L            -> prints "elo_diff ci95"
  python3 scripts/elo.py --selftest

Elo difference = 400 * log10(s / (1 - s)) where s = (W + 0.5 D) / (W + D + L).
95% CI: normal approximation on the score, se = sqrt(s(1-s)/n), converted
back through the Elo transform (delta method). Returns half-width in Elo.
"""

import math
import sys


def elo_from_wdl(w: float, d: float, l: float):
    n = w + d + l
    if n <= 0:
        return 0.0, 0.0, 0.0
    s = (w + 0.5 * d) / n
    s = min(max(s, 1e-9), 1 - 1e-9)
    elo = 400.0 * math.log10(s / (1 - s))
    se = math.sqrt(s * (1 - s) / n)
    # delta method: d(elo)/ds = 400/(ln10) * 1/(s(1-s))
    ci = 1.96 * se * 400.0 / (math.log(10) * s * (1 - s))
    return elo, ci, s


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        # 240-80-80 -> s=0.7 -> elo ~ 273, ci ~ +-45ish
        e, c, s = elo_from_wdl(240, 80, 80)
        print(f"score={s:.3f} elo={e:.1f} ci95=+/-{c:.1f}")
        assert abs(s - 0.7) < 1e-9 and e > 0 and c > 0
        e0, c0, _ = elo_from_wdl(200, 0, 200)
        assert abs(e0) < 1e-6 and c0 > 0
        print("selftest ok")
        return
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    w, d, l = (float(x) for x in sys.argv[1:4])
    elo, ci, s = elo_from_wdl(w, d, l)
    print(f"{elo:.1f} {ci:.1f}")


if __name__ == "__main__":
    main()
