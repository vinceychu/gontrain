#!/usr/bin/env bash
# Browser net: after a promotion, train a small b4c32 net on the same data
# window (fewer steps, initialised by shrinking the promoted checkpoint),
# export it to web/nets/gontrain-b4c32.gtnn for the WASM build, and record its
# anchor-free strength vs the main net (BROWSER_GAMES, default 100) in
# anchors.tsv. Runs in the background from loop.sh.
#
#   scripts/browser_net.sh GEN
#
# Env: SIZE, TRAIN_WINDOW, BATCH (forwarded by loop.sh), GONTRAIN_BIN,
#      BROWSER_F (32), BROWSER_B (4), BROWSER_STEPS (1000), BROWSER_LR (1e-3),
#      BROWSER_GAMES (100), BROWSER_VISITS (200), BROWSER_THREADS (4),
#      BROWSER_MEM_GB (4)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GEN="${1:?usage: browser_net.sh GEN}"
CKPT="runs/gen${GEN}/ckpt_last.pt"
MAIN="nets/net${GEN}.gtnn"
OUT="web/nets/gontrain-b4c32.gtnn"
TSV="${ANCHORS_TSV:-anchors.tsv}"

if [ -n "${GONTRAIN_BIN:-}" ]; then ENGINE="$GONTRAIN_BIN"
elif command -v gontrain >/dev/null 2>&1; then ENGINE="gontrain"
elif [ -x engine/target/release/gontrain ]; then ENGINE="engine/target/release/gontrain"
else ENGINE="gontrain"; fi

if [ -x trainer/.venv/bin/python ]; then PY=trainer/.venv/bin/python; else PY=python3; fi
export PYTHONPATH="$ROOT/trainer${PYTHONPATH:+:$PYTHONPATH}"

SIZE="${SIZE:-9}"
WINDOW="${TRAIN_WINDOW:-2000000}"
BATCH="${BATCH:-256}"
BF="${BROWSER_F:-32}"; BB="${BROWSER_B:-4}"
STEPS="${BROWSER_STEPS:-1000}"; LR="${BROWSER_LR:-1e-3}"
GAMES="${BROWSER_GAMES:-100}"; VISITS="${BROWSER_VISITS:-200}"
THREADS="${BROWSER_THREADS:-4}"

mkdir -p web/nets "runs/browser_gen${GEN}"
echo "=== browser net gen$GEN: b${BB}c${BF} <- $CKPT (${STEPS} steps) ==="
nice -n 15 "$PY" -m gontrain_trainer.train --data data --window "$WINDOW" \
  --size "$SIZE" --F "$BF" --B "$BB" --batch "$BATCH" --steps "$STEPS" \
  --lr "$LR" --grow-from "$CKPT" --out "runs/browser_gen${GEN}" \
  --export "$OUT" --gpu-mem-gb "${BROWSER_MEM_GB:-4}" \
  > "runs/browser_gen${GEN}/train.log" 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -s "$OUT" ]; then
  echo "browser net training failed (rc=$rc); see runs/browser_gen${GEN}/train.log" >&2
  exit $rc
fi
echo "wrote $OUT"

# strength vs the main net (anchor-free): 100 games, fixed visits
LOG="runs/browser_gen${GEN}/match.txt"
echo "=== browser net gen$GEN vs $MAIN ($GAMES games @ $VISITS visits) ==="
nice -n 15 "$ENGINE" match --a "cpu:$OUT" --b "cpu:$MAIN" \
  --size "$SIZE" --games "$GAMES" --visits "$VISITS" --threads "$THREADS" \
  --komi "${BROWSER_KOMI:-7.5}" --out "runs/browser_gen${GEN}/sgf" > "$LOG" 2>&1 || true

res="$(grep -o 'RESULT .*' "$LOG" | tail -1)"
if [ -n "$res" ]; then
  [ -f "$TSV" ] || printf 'gen\tnet\topponent\tgames\tW\tL\tscore\telo\tci95\tdate\n' > "$TSV"
  # shellcheck disable=SC2086
  set -- $res
  local_games=0; w=0; l=0; score=0; elo=0; ci=0; kv
  for kv in "$@"; do
    case "$kv" in
      games=*)  local_games="${kv#games=}" ;;
      a_wins=*) w="${kv#a_wins=}" ;;
      b_wins=*) l="${kv#b_wins=}" ;;
      score=*)  score="${kv#score=}" ;;
      elo=*)    elo="${kv#elo=}" ;;
      ci95=*)   ci="${kv#ci95=}" ;;
    esac
  done
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$GEN" "gontrain-b4c32.gtnn" "$MAIN" "$local_games" "$w" "$l" "$score" \
    "$elo" "$ci" "$(date -u +%F)" >> "$TSV"
  echo "browser net: W=$w L=$l score=$score% elo=$elo ±$ci -> $TSV"
else
  echo "browser-net match produced no RESULT; see $LOG" >&2
fi

python3 "$ROOT/scripts/elo_report.py" --root "$ROOT" || true
