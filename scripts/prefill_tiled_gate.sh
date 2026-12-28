#!/usr/bin/env bash
# Q4 all-role tiled prefill gate (task t_0017caa8):
# 1) pregate dumps (batch decode-exact verify + seq T=1 scalar decode, T=2..128) for
#    baseline layout vs IRIS_Q4_PREFILL_TILED=1, compared bitwise cross-arm.
# 2) Large-T (512/1024) prefill KV+logits cross-arm bitwise.
# 3) IRIS_PROFILE=1 kernel timing + TIMINGS prefill/gen at 512/1024, both arms.
# NOTE: runs WITHOUT pausing systemd services (labeled concurrent-load).
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
TOK="2,100,200,300,400,500,600,700,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700"
rm -rf logs/pft_base logs/pft_tiled logs/pft_prof; mkdir -p logs/pft_prof

echo "== [1] pregate baseline (production layout: down/o tiled only) =="
IRIS_D3_PREGATE_DIR=logs/pft_base ./build/iris-run --model models/iris/nemotron-q4.iris \
  --tokens "$TOK" --gen 1 --ignore-eos 1 >logs/pft_base.stdout 2>logs/pft_base.stderr
echo "rc=$?"

echo "== [2] pregate IRIS_Q4_PREFILL_TILED=1 (all roles tiled) =="
IRIS_Q4_PREFILL_TILED=1 IRIS_D3_PREGATE_DIR=logs/pft_tiled ./build/iris-run --model models/iris/nemotron-q4.iris \
  --tokens "$TOK" --gen 1 --ignore-eos 1 >logs/pft_tiled.stdout 2>logs/pft_tiled.stderr
echo "rc=$?"
grep -h "^q4 layout" logs/pft_base.stderr logs/pft_tiled.stderr

echo "== [3] large-T prefill dumps =="
for N in 512 1024; do
  P="$WS/logs/pft_prof/prompt_${N}.json"
  .venv/bin/python - "$N" "$P" <<'PY'
import json,sys
from tokenizers import Tokenizer
t=Tokenizer.from_file("models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json")
filler=("The quick brown fox jumps over the lazy dog. "
        "Concurrent load on the shared host is expected during this window. "*400)
ids=t.encode(filler).ids[:int(sys.argv[1])]
json.dump(ids,open(sys.argv[2],"w")); print("prompt tokens:",len(ids))
PY
  for ARM in base tiled; do
    if [ "$ARM" = tiled ]; then ENVV="IRIS_Q4_PREFILL_TILED=1"; else ENVV=""; fi
    D="$WS/logs/pft_prof/${ARM}_${N}"
    mkdir -p "$D"
    env $ENVV IRIS_PROFILE=1 IRIS_D3_DUMP_KV="$D" ./build/iris-run \
      --model models/iris/nemotron-q4.iris --tokens "$(cat "$P" | tr -d '[] ')" \
      --gen 24 --ignore-eos 1 --max-seq 8192 --quiet \
      >"$D.run.stdout" 2>"$D.run.stderr"
    cp "$D"/*.json /dev/null 2>/dev/null || true
    echo "arm=$ARM N=$N rc=$? stderr=$(wc -c <"$D.run.stderr")B"
  done
done

echo "== [4] SUMMARY =="
.venv/bin/python scripts/prefill_tiled_compare.py
