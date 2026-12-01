#!/usr/bin/env bash
# External strength anchors for a promoted net -> anchors.tsv.
#
#   scripts/anchors.sh NET [GEN]
#
# Plays GAMES (default 200) vs GNU Go 3.8 level 10 and vs KataGo b6c96
# (VISITS=100 via ~/weiqi/anchors/katago/anchor.sh), Gontrain at fixed visits
# (default 400), 9x9, komi 7.5. Appends one row per opponent to anchors.tsv:
#   gen, net, opponent, games, W, L, score, elo, ci95, date
# Then refreshes docs/ELO.md + elo.png via scripts/elo_report.py.
#
# Intended to run in the background from loop.sh (nice 15, few threads).
# Env: GONTRAIN_BIN, ANCHOR_GAMES (200), ANCHOR_VISITS (400),
#      ANCHOR_THREADS (4), ANCHOR_SIZE (9), ANCHOR_KOMI (7.5),
#      KATAGO_ANCHOR (~/weiqi/anchors/katago/anchor.sh; missing -> skipped)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NET="${1:?usage: anchors.sh NET [GEN]}"
GEN="${2:-}"
# One anchor run at a time. A run takes longer than a generation, so a promotion that finds
# one running is skipped (cancelling meant no run ever finished); the next free promotion runs.
LOCK="${ANCHORS_LOCK:-runs/anchors.lock}"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
  echo "anchors: run $(cat "$LOCK") still going; skipping gen ${GEN:-?}"; exit 0
fi
echo $$ > "$LOCK"
if [ -z "$GEN" ]; then
  GEN="$(basename "$NET" | sed -n 's/.*[^0-9]\([0-9][0-9]*\).*/\1/p')"
  GEN="${GEN:-0}"
fi
NETNAME="$(basename "$NET")"

if [ -n "${GONTRAIN_BIN:-}" ]; then
  ENGINE="$GONTRAIN_BIN"
elif command -v gontrain >/dev/null 2>&1; then
  ENGINE="gontrain"
elif [ -x engine/target/release/gontrain ]; then
  ENGINE="engine/target/release/gontrain"
else
  ENGINE="gontrain"
fi

GAMES="${ANCHOR_GAMES:-200}"
ANCHOR_GAMES_DEFAULT="$GAMES"
VISITS="${ANCHOR_VISITS:-400}"
THREADS="${ANCHOR_THREADS:-3}"   # parallel games; 4G unit memory cap with KataGo b15c192
SIZE="${ANCHOR_SIZE:-9}"
KOMI="${ANCHOR_KOMI:-7.5}"
KATAGO_ANCHOR="${KATAGO_ANCHOR:-$HOME/weiqi/anchors/katago/anchor.sh}"
TSV="${ANCHORS_TSV:-anchors.tsv}"
OUTDIR="runs/anchors"
mkdir -p "$OUTDIR"

# Our side's evaluator: a small dedicated GPU evalserver (ANCHOR_GPU=1, default)
# or the CPU net (ANCHOR_GPU=0). CPU b15c192@400 took ~7h per 200 KataGo games.
ASPEC="cpu:$NET"
if [ "${ANCHOR_GPU:-1}" = "1" ]; then
  ASOCK="$HOME/weiqi/scratch/anchor-g${GEN}.sock"
  mkdir -p "$(dirname "$ASOCK")"; rm -f "$ASOCK"
  PYTHONPATH="$PWD/trainer${PYTHONPATH:+:$PYTHONPATH}" nice -n 15 python3 -m gontrain_trainer.evalserver \
    --net "$NET" --socket "$ASOCK" --max-batch 64 --gpu-mem-gb "${ANCHOR_GPU_MEM_GB:-1}" \
    > "$OUTDIR/evalserver_g${GEN}.log" 2>&1 &
  APID=$!
  trap 'kill $APID 2>/dev/null; rm -f "$ASOCK"' EXIT
  for _ in $(seq 1 600); do
    [ -S "$ASOCK" ] && grep -q listening "$OUTDIR/evalserver_g${GEN}.log" && break
    sleep 0.1
  done
  if [ -S "$ASOCK" ]; then ASPEC="server:$ASOCK"; else echo "anchor evalserver failed; using cpu" >&2; fi
fi

if [ ! -f "$TSV" ]; then
  printf 'gen\tnet\topponent\tgames\tW\tL\tscore\telo\tci95\tdate\n' > "$TSV"
fi

# run_one LABEL B-SPEC -> appends a row on success
run_one() {
  local label="$1" bspec="$2"
  local log="$OUTDIR/${NETNAME}_${label}.log"
  echo "=== anchor $label: $NET vs $bspec ($GAMES games) ==="
  nice -n 15 "$ENGINE" match --a "$ASPEC" --b "$bspec" \
    --size "$SIZE" --games "$GAMES" --visits "$VISITS" --threads 1 --parallel-games "$THREADS" --paired-openings on --opening-plies "${ANCHOR_OPENING_PLIES:-6}" \
    --komi "$KOMI" --out "$OUTDIR/sgf_${label}_g${GEN:-x}" > "$log" 2>&1
  local rc=$?
  # RESULT games=G a_wins=W b_wins=L draws=D score=S elo=E ci95=C
  local res
  res="$(grep -o 'RESULT .*' "$log" | tail -1)"
  if [ -z "$res" ]; then
    echo "anchor $label failed (rc=$rc); see $log" >&2
    return 1
  fi
  # shellcheck disable=SC2086
  set -- $res
  # args: RESULT games=.. a_wins=.. b_wins=.. draws=.. score=.. elo=.. ci95=..
  local games=0 w=0 l=0 score=0 elo=0 ci=0 kv
  for kv in "$@"; do
    case "$kv" in
      games=*)    games="${kv#games=}" ;;
      a_wins=*)   w="${kv#a_wins=}" ;;
      b_wins=*)   l="${kv#b_wins=}" ;;
      score=*)    score="${kv#score=}" ;;
      elo=*)      elo="${kv#elo=}" ;;
      ci95=*)     ci="${kv#ci95=}" ;;
    esac
  done
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$GEN" "$NETNAME" "$label" "$games" "$w" "$l" "$score" "$elo" "$ci" \
    "$(date -u +%F)" >> "$TSV"
  echo "anchor $label: W=$w L=$l score=$score% elo=$elo ±$ci -> $TSV"
}

# GNU Go L10 is saturated on 9x9 (net39: 200-0); ANCHOR_GNUGO=1 to run it anyway
if [ "${ANCHOR_GNUGO:-0}" = "1" ]; then
  run_one "gnugo-l10" "gtp:gnugo --mode gtp --level 10 --chinese-rules" || true
fi

# KataGo ladder: MODEL:VISITS[:GAMES] rungs, easiest first. Labels: katago-b6c96 (=b6c96@100,
# kept for continuity), else katago-MODEL@VISITS. b6c96@100 was cleared at 56-66% (net91-111).
KATA_LADDER="${KATA_LADDER:-b6c96:100:200 b6c96:400:100 b10c128:400:100 b15c192:400:100}"
if [ -x "$KATAGO_ANCHOR" ]; then
  for rung in $KATA_LADDER; do
    IFS=: read -r km kv kg <<< "$rung"
    label="katago-${km}@${kv}"; [ "$km:$kv" = "b6c96:100" ] && label="katago-b6c96"
    GAMES="${kg:-$ANCHOR_GAMES_DEFAULT}"
    run_one "$label" "gtp:env MODEL=$km VISITS=$kv KTHREADS=${KATA_THREADS:-2} $KATAGO_ANCHOR" || true
  done
else
  echo "KataGo anchor missing ($KATAGO_ANCHOR); skipped" >&2
fi

# refresh the markdown/png report (best effort)
if command -v python3 >/dev/null 2>&1; then
  python3 "$ROOT/scripts/elo_report.py" --root "$ROOT" || true
fi
