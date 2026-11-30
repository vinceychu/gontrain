#!/usr/bin/env bash
# Installs the external strength anchors used by Gontrain's Elo checks.
#   GNU Go 3.8 (apt) and KataGo v1.16.3 CPU (eigenavx2) with the small kata1 b6c96 net.
# Usage: scripts/setup_anchors.sh [dir=~/weiqi/anchors]
set -euo pipefail
D=${1:-$HOME/weiqi/anchors}; mkdir -p "$D/katago"; cd "$D/katago"
command -v gnugo >/dev/null || sudo apt-get install -y gnugo
if [ ! -x katago ]; then
  gh release download v1.16.3 -R lightvector/KataGo -p "katago-v1.16.3-eigenavx2-linux-x64.zip" --clobber
  unzip -oq katago-v1.16.3-eigenavx2-linux-x64.zip && rm -f katago-v1.16.3-eigenavx2-linux-x64.zip
fi
[ -s b10c128.txt.gz ] || curl -sL -o b10c128.txt.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b10c128-s1141046784-d204142634.txt.gz
[ -s b15c192.txt.gz ] || curl -sL -o b15c192.txt.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b15c192-s1672170752-d466197061.txt.gz
[ -s b6c96.txt.gz ] || curl -sL -o b6c96.txt.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b6c96-s175395328-d26788732.txt.gz
cat > anchor.sh <<'EOS'
#!/usr/bin/env bash
# KataGo anchor: b6c96, CPU, 1 thread, fixed visits ($VISITS, default 100), Chinese rules, never resigns. Niced.
D=$(cd "$(dirname "$0")" && pwd)
exec nice -n 15 "$D/katago" gtp -model "$D/${MODEL:-b6c96}.txt.gz" -config "$D/default_gtp.cfg" \
  -override-config "logDir=/tmp/katago-anchor-logs,rules=koPOSITIONALscoreAREAtaxNONEsui0button0,maxVisits=${VISITS:-100},numSearchThreads=${KTHREADS:-1},ponderingEnabled=false,allowResignation=false"
EOS
chmod +x anchor.sh
echo "GNU Go: gnugo --mode gtp --level 10 --chinese-rules"
echo "KataGo: VISITS=100 $D/katago/anchor.sh"
