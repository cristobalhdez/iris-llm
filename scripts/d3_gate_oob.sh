#!/bin/bash
# D3b OOB boundary regression: T=129 prefill + MAX_T=512 prefill with draft inject copy path (no crash/device-lost)
set -euo pipefail
cd "$(dirname "$0")/.."
unset IRIS_FAST IRIS_NO_FAST
GT="${GATE_TMP:-/tmp}"
T129=$(sed -n '4p' logs/d3_multi5_tokens.txt)
bash scripts/with_idle.sh env IRIS_DFLASH=1 ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T129" --gen 1 --ignore-eos 1 > "$GT/d3_oob129.out" 2>"$GT/d3_oob129.err"
GATE_TMP="$GT" .venv/bin/python - <<'PY'
import os
T=list(map(int,open('logs/d3_chat_tokens.txt').read().strip().split(',')))
while len(T)<512: T+=T
T=T[:512]
open(os.environ.get('GATE_TMP','/tmp')+'/d3_t512.txt','w').write(','.join(map(str,T)))
PY
T512=$(cat "$GT/d3_t512.txt")
bash scripts/with_idle.sh env IRIS_DFLASH=1 ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T512" --gen 1 --ignore-eos 1 > "$GT/d3_oob512.out" 2>"$GT/d3_oob512.err"
grep -q "allocation budget:" "$GT/d3_oob129.err"
grep -q "draft loaded:" "$GT/d3_oob129.err"
echo "D3_OOB_REGRESSION PASS (T=129 + MAX_T=512 draft inject)"
