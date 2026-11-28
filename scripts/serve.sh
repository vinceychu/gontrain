#!/usr/bin/env bash
# Keeps `gontrain serve` (HTTP/JSON API for Koxinga) running on the current best net, and
# restarts it whenever the training loop promotes a new nets/best.gtnn.
#   PORT (8642)  BIND (127.0.0.1)  VISITS (400)  THREADS (4)  NET (nets/best.gtnn)
# Run it as its own service so it outlives shells:
#   systemd-run --user --unit=gontrain-serve -p Nice=10 --working-directory=$PWD bash scripts/serve.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-8642}; BIND=${BIND:-127.0.0.1}; VISITS=${VISITS:-400}; THREADS=${THREADS:-4}
NET=${NET:-nets/best.gtnn}; BIN=${GONTRAIN_BIN:-target/release/gontrain}
mkdir -p runs/serve
pid=""
stop() { [ -n "$pid" ] && kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; pid=""; }
trap 'stop; exit 0' TERM INT
last=""
while true; do
  if [ -s "$NET" ]; then
    m=$(stat -c %Y "$NET")
    if [ "$m" != "$last" ] || ! kill -0 "$pid" 2>/dev/null; then
      stop
      cp "$NET" runs/serve/serving.gtnn.tmp && mv runs/serve/serving.gtnn.tmp runs/serve/serving.gtnn
      "$BIN" serve --net runs/serve/serving.gtnn --port "$PORT" --bind "$BIND" --visits "$VISITS" \
        --threads "$THREADS" >> runs/serve/serve.log 2>&1 &
      pid=$!; last=$m
      echo "$(date -Is) serving $NET (mtime $m) on $BIND:$PORT pid $pid" >> runs/serve/serve.log
    fi
  fi
  sleep 20
done
