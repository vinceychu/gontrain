#!/usr/bin/env bash
# Starts Gontrain's long-running jobs on 5090v1 as systemd user services with resource caps,
# so they survive shell/agent restarts and can't push the shared machine into OOM.
#   gontrain-loop  : self-play -> train -> gate loop (scripts/loop.sh), 14G max, 12 cores
#   gontrain-serve : HTTP/JSON API for Koxinga on 127.0.0.1:8642 (scripts/serve.sh), 2G max, 4 cores
# Usage: scripts/start_services.sh [loop|serve|all]   (env vars are passed through to loop.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:-all}
common=(--working-directory="$PWD" -E HOME="$HOME" -E PATH="$PATH")
if [ "$what" = loop ] || [ "$what" = all ]; then
  systemctl --user reset-failed gontrain-loop 2>/dev/null || true
  systemd-run --user --unit=gontrain-loop -p Nice=15 -p MemoryHigh=20G -p MemoryMax=24G -p MemorySwapMax=2G -p LimitNOFILE=65536 -p CPUQuota=1200% \
    "${common[@]}" -E GONTRAIN_BIN="$PWD/target/release/gontrain" \
    -E SIZE="${SIZE:-9}" -E THREADS="${THREADS:-8}" -E PARALLEL_GAMES="${PARALLEL_GAMES:-256}" \
    -E TARGET_POSITIONS="${TARGET_POSITIONS:-150000}" -E FULL_VISITS="${FULL_VISITS:-400}" \
    -E FAST_VISITS="${FAST_VISITS:-80}" -E TRAIN_STEPS="${TRAIN_STEPS:-3000}" \
    -E TRAIN_WINDOW="${TRAIN_WINDOW:-6000000}" -E LR="${LR:-1e-3}" -E GATE_GAMES="${GATE_GAMES:-400}" -E GATE_VISITS="${GATE_VISITS:-200}" -E F="${F:-64}" -E B="${B:-6}" \
    -E GROW_AT_GEN="${GROW_AT_GEN:-8:10:128,25:15:192}" -E GATE_GPU="${GATE_GPU:-auto}" -E BROWSER_NET="${BROWSER_NET:-0}" -E EVAL_MEM_GB="${EVAL_MEM_GB:-3}" \
    bash -lc 'exec bash scripts/loop.sh >> runs-loop.log 2>&1'
fi
if [ "$what" = serve ] || [ "$what" = all ]; then
  systemctl --user reset-failed gontrain-serve 2>/dev/null || true
  systemd-run --user --unit=gontrain-serve -p Nice=10 -p MemoryMax=2G -p CPUQuota=400% "${common[@]}" \
    bash scripts/serve.sh
fi
