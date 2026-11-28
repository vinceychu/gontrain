#!/usr/bin/env bash
# Gontrain self-play -> train -> gate -> promote loop.
#
# See trainer/README.md for the full description. Key env vars:
#   GONTRAIN_BIN      engine binary (default: gontrain on PATH, else
#                     engine/target/release/gontrain)
#   SIZE              board size (default 9)
#   THREADS           selfplay/match threads (default 8)
#   TARGET_POSITIONS  new GTD1 positions per generation (default 200000)
#   TRAIN_WINDOW      trainer sliding window in positions (default 2000000)
#   TRAIN_STEPS       optimizer steps per generation (default 3000)
#   BATCH / LR / F / B net+batch config (defaults 256 / 2e-3 / 64 / 6)
#   GATE_GAMES        match games (default 400), GATE_VISITS (default 200)
#   PROMOTE           score %% needed to promote (default 55)
#   MAX_GEN           generations to run (default 1000000 = forever)
#   EVAL_GEN0         "uniform" to selfplay gen0 without a net (default: bootstrap
#                     a random-init nets/best.gtnn via export --random)
#   SELFPLAY_GAMES    games per selfplay chunk (default 400)
#
# State lives in runs/loop_state.json; nets/ and data/ hold artifacts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SIZE="${SIZE:-9}"
THREADS="${THREADS:-8}"
PARALLEL_GAMES="${PARALLEL_GAMES:-128}"
TARGET_POSITIONS="${TARGET_POSITIONS:-200000}"
TRAIN_WINDOW="${TRAIN_WINDOW:-2000000}"
TRAIN_STEPS="${TRAIN_STEPS:-3000}"
BATCH="${BATCH:-256}"
LR="${LR:-2e-3}"
F="${F:-64}"
B="${B:-6}"
GATE_GAMES="${GATE_GAMES:-400}"
GATE_VISITS="${GATE_VISITS:-200}"
PROMOTE="${PROMOTE:-55}"
MAX_GEN="${MAX_GEN:-1000000}"
EVAL_GEN0="${EVAL_GEN0:-net}"
SELFPLAY_GAMES="${SELFPLAY_GAMES:-400}"
SOCKET="${SOCKET:-/tmp/gontrain-loop.sock}"  # fixed path: a restarted loop reuses/reaps the same server
EVAL_MEM_GB="${EVAL_MEM_GB:-4}"
TRAIN_MEM_GB="${TRAIN_MEM_GB:-6}"

if [ -n "${GONTRAIN_BIN:-}" ]; then
  ENGINE="$GONTRAIN_BIN"
elif command -v gontrain >/dev/null 2>&1; then
  ENGINE="gontrain"
elif [ -x engine/target/release/gontrain ]; then
  ENGINE="engine/target/release/gontrain"
else
  ENGINE="gontrain"  # will fail loudly on first use
fi

if [ -x trainer/.venv/bin/python ]; then
  PY=trainer/.venv/bin/python
else
  PY=python3
fi
export PYTHONPATH="$ROOT/trainer${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p nets data runs
STATE=runs/loop_state.json
ELO=elo.tsv
EVAL_PID_FILE=runs/evalserver.pid

say() { printf '\n=== %s ===\n' "$*"; }

# --- tiny state helpers (JSON via python) ------------------------------------
state_get() { # key
  $PY - "$STATE" "$1" <<'EOF'
import json,sys,os
p,k=sys.argv[1],sys.argv[2]
try: print(json.load(open(p)).get(k,""))
except Exception: print("")
EOF
}
state_set() { # key value
  $PY - "$STATE" "$1" "$2" <<'EOF'
import json,sys,os
p,k,v=sys.argv[1],sys.argv[2],sys.argv[3]
d={}
try: d=json.load(open(p))
except Exception: pass
d[k]=v
os.makedirs(os.path.dirname(p),exist_ok=True)
json.dump(d,open(p,"w"),indent=1)
EOF
}

count_positions() { # dir -> total GTD1 records of size SIZE
  $PY - "$1" "$SIZE" <<'EOF'
import sys,struct
from pathlib import Path
d,N=Path(sys.argv[1]),int(sys.argv[2])
tot=0
for p in d.glob("*.gtd"):
    try:
        with open(p,'rb') as f:
            h=f.read(20)
            if h[:4]!=b'GTD1': continue
            ver,n,c,g=struct.unpack('<4I',h[4:20])
            if n!=N: continue
            # record size = 20-byte header records per spec; recompute
            nn=n*n
            planes=(c*nn+7)//8
            rs=planes+4*g+4*(nn+1)+4+4+nn+4
            if ver>=2: rs+=8  # GTD1 v2: q_value, q_score
            sz=p.stat().st_size
            tot+=max(0,(sz-20)//rs)
    except Exception:
        pass
print(tot)
EOF
}

ensure_best_net() {
  if [ -f nets/best.gtnn ]; then return 0; fi
  if [ "$EVAL_GEN0" = "uniform" ]; then
    say "gen0: uniform evaluator (no net yet)"
    return 1   # caller uses --evaluator uniform
  fi
  say "bootstrapping nets/best.gtnn (random init)"
  $PY -m gontrain_trainer.export --random --F "$F" --B "$B" --out nets/best.gtnn
}

ensure_evalserver() {
  # returns 0 if a server for best.gtnn should be used
  if ! ensure_best_net; then return 1; fi
  if [ -f "$EVAL_PID_FILE" ] && kill -0 "$(cat "$EVAL_PID_FILE")" 2>/dev/null \
     && [ -S "$SOCKET" ]; then
    return 0
  fi
  say "starting evalserver on $SOCKET"
  rm -f "$SOCKET"  # a stale socket file from a killed server would look "up" before the new one listens
  $PY -m gontrain_trainer.evalserver --net nets/best.gtnn --socket "$SOCKET" \
      --max-batch 512 --gpu-mem-gb "$EVAL_MEM_GB" \
      > "runs/evalserver.log" 2>&1 &
  echo $! > "$EVAL_PID_FILE"
  for _ in $(seq 1 600); do  # CUDA init can take several seconds
    [ -S "$SOCKET" ] && grep -q "listening" runs/evalserver.log 2>/dev/null && return 0
    sleep 0.1
  done
  echo "evalserver did not start; see runs/evalserver.log" >&2
  exit 1
}

evaluator_arg() { # prints evaluator string for selfplay/match
  if ensure_evalserver; then
    echo "server:$SOCKET"
  else
    echo "uniform"
  fi
}

latest_ckpt() { # newest runs/gen*/ckpt_last.pt or ""
  ls -t runs/gen*/ckpt_last.pt 2>/dev/null | head -1 || true
}

parse_match() { # match_log -> "W D L" on stdout (best-effort)
  $PY - "$1" <<'EOF'
import re,sys
txt=open(sys.argv[1],errors='replace').read()
# 1) the engine's machine-readable summary line (DESIGN.md "Testing protocol"):
#    RESULT games=G a_wins=W b_wins=L draws=D score=S elo=E ci95=C
m=re.findall(r'RESULT\s.*?a_wins=(\d+).*?b_wins=(\d+).*?draws=(\d+)',txt)
if m:
    w,l,d=m[-1]; print(w,d,l); sys.exit(0)
# 2) "W 123 L 77" / "123W 77L" style (no draws under komi 7.5)
m=re.findall(r'\bW\D{0,3}(\d+)\D{1,6}L\D{0,3}(\d+)',txt) or [(a,b) for a,b in re.findall(r'(\d+)\s*W\D{1,6}(\d+)\s*L',txt)]
if m:
    print(m[-1][0],0,m[-1][1]); sys.exit(0)
# W-D-L patterns like "123-45-32" near words score/win, or "W 123 D 45 L 32"
m=re.findall(r'(\d+)\s*[-–]\s*(\d+)\s*[-–]\s*(\d+)',txt)
if m:
    print(m[-1][0],m[-1][1],m[-1][2]); sys.exit(0)
m=re.search(r'[Ww]in[^\d]*(\d+)[^\d]*[Dd]raw[^\d]*(\d+)[^\d]*[Ll]oss[^\d]*(\d+)',txt)
if m:
    print(*m.groups()); sys.exit(0)
# score percent fallback: report as W=score D=L=0 marker via negative games
m=re.findall(r'score[^0-9%]*([0-9]+(?:\.[0-9]+)?)\s*%',txt,re.I)
if m:
    s=float(m[-1]); print(f"PCT {s}")
    sys.exit(0)
print("PARSE_FAIL")
EOF
}

stop_evalserver() { [ -f "$EVAL_PID_FILE" ] && kill "$(cat "$EVAL_PID_FILE")" 2>/dev/null; rm -f "$EVAL_PID_FILE" "$SOCKET"; }
trap stop_evalserver EXIT  # never leave a 4 GiB eval server on the shared 5090
say "loop start (engine=$ENGINE size=$SIZE)"

# resume: gen = last completed+1
GEN="$(state_get gen)"; GEN="${GEN:-1}"
BEST_ELO="$(state_get best_elo)"; BEST_ELO="${BEST_ELO:-0}"

while [ "$GEN" -le "$MAX_GEN" ]; do
  say "generation $GEN"
  # not via $(...): the server must start in this shell (pid file, EXIT trap) and its log must not end up in EV
  if ensure_evalserver >&2; then EV="server:$SOCKET"; else EV="uniform"; fi
  RUNID="loop${GEN}_$(date +%s)"
  SCORE=0; W=0; D=0; L=0; ELO_VS=0; CI=0; PROMOTED=0

  # 1. selfplay until TARGET_POSITIONS new positions
  BEFORE="$(count_positions data)"
  NEED=$((BEFORE + TARGET_POSITIONS))
  CHUNK=0
  while :; do
    CHUNK=$((CHUNK+1))
    nice -n 15 "$ENGINE" selfplay --size "$SIZE" --games "$SELFPLAY_GAMES" \
      --evaluator "$EV" --threads "$THREADS" --parallel-games "$PARALLEL_GAMES" \
      --full-visits "${FULL_VISITS:-400}" --fast-visits "${FAST_VISITS:-80}" \
      --out data --run "${RUNID}_$CHUNK" --seed "$GEN$CHUNK" \
      >> "runs/selfplay_g${GEN}.log" 2>&1
    NOW="$(count_positions data)"
    echo "gen$GEN selfplay chunk $CHUNK: $NOW positions (target $NEED)"
    [ "$NOW" -ge "$NEED" ] && break
  done

  # 2. train -> candidate
  PREV="$(latest_ckpt)"
  mkdir -p "runs/gen$GEN"
  INIT_ARG=()
  [ -n "$PREV" ] && INIT_ARG=(--init "$PREV")
  say "training gen$GEN (init=${PREV:-random})"
  $PY -m gontrain_trainer.train --data data --window "$TRAIN_WINDOW" \
    --size "$SIZE" --F "$F" --B "$B" --batch "$BATCH" --steps "$TRAIN_STEPS" \
    --lr "$LR" "${INIT_ARG[@]}" --out "runs/gen$GEN" \
    --export "nets/cand_${GEN}.gtnn" --gpu-mem-gb "$TRAIN_MEM_GB" \
    2>&1 | tee "runs/gen$GEN/train.log" | tail -20

  # 3. gate: candidate vs best
  say "gate: cand_$GEN vs best ($GATE_GAMES games @ $GATE_VISITS visits)"
  MATCH_LOG="runs/gen$GEN/match.txt"
  if [ "$EVAL_GEN0" = "uniform" ] && [ ! -f nets/best.gtnn ]; then
    # no best net yet: match candidate against uniform via gtp-less cpu eval not
    # possible -> promote gen1 unconditionally (it is the first real net)
    echo "no incumbent net; promoting cand_$GEN unconditionally" | tee "$MATCH_LOG"
    SCORE=100; W=1; D=0; L=0; ELO_VS=0; CI=0
  else
    nice -n 15 "$ENGINE" match --a "cpu:nets/cand_${GEN}.gtnn" \
      --b "cpu:nets/best.gtnn" --size "$SIZE" --games "$GATE_GAMES" \
      --visits "$GATE_VISITS" --threads "$THREADS" \
      > "$MATCH_LOG" 2>&1 || true
    PARSED="$(parse_match "$MATCH_LOG")"
    case "$PARSED" in
      PARSE_FAIL)
        echo "could not parse match output; see $MATCH_LOG" >&2; exit 1;;
      PCT*)
        echo "match output has only a score %, no W/L; refusing to log Elo 0 (see $MATCH_LOG)" >&2; exit 1;;
      *)
        read -r W D L <<<"$PARSED"
        # compute score/elo ourselves from WDL
        read -r ELO_VS CI _ <<<"$($PY scripts/elo.py "$W" "$D" "$L")"
        TOTAL=$((W+D+L)); [ "$TOTAL" -gt 0 ] && SCORE=$(awk "BEGIN{printf \"%.2f\", ($W+0.5*$D)/$TOTAL*100}")
        ;;
    esac
    [ "${SCORE:-0}" != "0" ] || SCORE=0
    echo "match result: W=$W D=$D L=$L score=$SCORE% elo_vs_prev=$ELO_VS +/-$CI"
  fi

  # 4. promote?
  PROMOTED=0
  awk "BEGIN{exit !($SCORE >= $PROMOTE)}" && PROMOTED=1 || true
  if [ "$PROMOTED" = "1" ]; then
    cp "nets/cand_${GEN}.gtnn" "nets/net${GEN}.gtnn"
    cp "nets/cand_${GEN}.gtnn" "nets/best.gtnn"
    # evalserver hot-reloads on mtime change; nudge it anyway
    [ -f "$EVAL_PID_FILE" ] && kill -HUP "$(cat "$EVAL_PID_FILE")" 2>/dev/null || true
    NEW_ELO=$(awk "BEGIN{printf \"%.1f\", $BEST_ELO + ${ELO_VS:-0}}")
    BEST_ELO="$NEW_ELO"
    say "PROMOTED gen$GEN -> nets/net${GEN}.gtnn (cum elo $BEST_ELO)"
  else
    say "gen$GEN not promoted (score $SCORE% < $PROMOTE%)"
  fi

  # 5. log elo.tsv
  if [ ! -f "$ELO" ]; then
    printf 'gen\tnet\tgames\tscore\telo_vs_prev\tcumulative_elo\telo_ci95\tdate\tpromoted\n' > "$ELO"
  fi
  NETNAME="cand_${GEN}.gtnn"; [ "$PROMOTED" = "1" ] && NETNAME="net${GEN}.gtnn"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$GEN" "$NETNAME" "$((W+D+L))" "$SCORE" "${ELO_VS:-0}" "$BEST_ELO" \
    "${CI:-0}" "$(date -u +%F)" "$PROMOTED" >> "$ELO"
  $PY scripts/plot_elo.py "$ELO" elo.png 2>/dev/null || true

  state_set gen $((GEN+1))
  state_set best_elo "$BEST_ELO"
  GEN=$((GEN+1))
done

say "loop done"
