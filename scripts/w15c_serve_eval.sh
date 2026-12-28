#!/bin/bash
# Wave15-C per-variant accuracy eval via iris-serve on 127.0.0.1:18081.
set -u
WS="${IRIS_W15C_WS:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')
HOST=127.0.0.1
PORT=18081
TOKENIZER=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
mkdir -p $WS/logs_eval
for m in nemotron-q4.iris nemotron-q4bal.iris nemotron-q4emb.iris nemotron-q4-out1.iris nemotron-q8.iris; do
  tag=${m#nemotron-}; tag=${tag%.iris}
  B=$WS/logs_eval/$tag
  mkdir -p $B
  ./build/iris-serve --model models/iris/$m --tokenizer $TOKENIZER --host $HOST --port $PORT \
     > $B/server.stdout 2> $B/server.stderr &
  SPID=$!
  READY=0
  for i in $(seq 1 600); do
    kill -0 $SPID 2>/dev/null || { echo "SERVE_DIED $tag"; break; }
    if curl -fsS --max-time 2 http://$HOST:$PORT/health >/dev/null 2>&1; then READY=1; break; fi
    sleep 0.25
  done
  if [ $READY = 1 ]; then
    echo "=== EVAL $tag $(date +%s) ready ==="
    python3 $WS/scripts/w15c_serve_client.py $tag $HOST $PORT $B
  else
    echo "=== EVAL $tag NOT_READY ==="
    tail -5 $B/server.stderr
  fi
  kill -TERM $SPID 2>/dev/null || true
  wait $SPID 2>/dev/null || true
  echo "=== DONE $tag $(date +%s) ==="
done
echo "EVAL_ALL_DONE $(date +%s)"
