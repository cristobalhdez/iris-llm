#!/usr/bin/env bash
set -uo pipefail
cd "${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BIN=baselines/llama.cpp/build/bin
Q8=models/gguf/ref/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf
OUT=logs/q4sweep
IM=$OUT/imatrix_full.gguf
echo "[$(date -Is)] GPU services managed externally via IRIS_IDLE_UNITS"
"$BIN/llama-imatrix" -m "$Q8" -f baselines/data/wikitext-2-raw/wiki.train.raw -o "$IM" -c 512 --chunks 300 -ngl 99 -fa on -b 512 -ub 512 --no-ppl > "$OUT/imatrix2.log" 2>&1
echo "[$(date -Is)] imatrix2 rc=$? ; $(grep -a 'ETA\|computing over' "$OUT/imatrix2.log" | tail -1)"

stream_stats() {
  "$PWD/.venv/bin/python" - "$1" <<'PY'
import os, sys
sys.path.insert(0, os.path.join(os.environ.get('LLAMA_CPP_DIR', os.path.expanduser('~/llama.cpp')), 'gguf-py'))
from gguf import GGUFReader
r=GGUFReader(sys.argv[1])
stream=0; gather=0; proj=0; par=0
for t in r.tensors:
    nb=int(t.n_bytes)
    n=1
    for d in t.shape: n*=int(d)
    if t.name=='per_layer_token_embd.weight': gather+=nb
    elif t.name=='token_embd.weight' or t.name.startswith('blk.'):
        stream+=nb; par+=n
    else: proj+=nb
print(f"stream_gb={stream/1e9:.3f} bpb={stream*8/par:.3f} gather_gb={gather/1e9:.3f} other_gb={proj/1e9:.3f}")
PY
}

eval_out() {
  local name=$1 out=$OUT/$1.gguf qrc=$2
  if [ "$qrc" -ne 0 ]; then echo "$name: QUANT FAILED rc=$qrc"; tail -3 "$OUT/${name}_quant.log"; rm -f "$out"; return; fi
  local kv; kv=$(stream_stats "$out")
  "$BIN/llama-perplexity" -m "$out" -f baselines/data/wikitext-2-raw/wiki.test.raw -c 512 --chunks 100 --kl-divergence --kl-divergence-base baselines/quality/q8_logits.bin -ngl 99 -fa on > "$OUT/${name}_ppl.log" 2>&1
  local prc=$?
  echo "$name: qrc=$qrc prc=$prc | $kv | $(grep -a 'Mean    KLD' "$OUT/${name}_ppl.log") | $(grep -a 'Same top p' "$OUT/${name}_ppl.log" | tail -1) | $(grep -aE 'Mean PPL\(Q\)  ' "$OUT/${name}_ppl.log")"
  rm -f "$out"
}

echo "=== km_im2 (Q4_K_M + imatrix2) start $(date -Is)"
"$BIN/llama-quantize" --allow-requantize --imatrix "$IM" "$Q8" "$OUT/km_im2.gguf" Q4_K_M > "$OUT/km_im2_quant.log" 2>&1
eval_out km_im2 $?
echo "=== tb46 (target-bpw 4.6 + imatrix2) start $(date -Is)"
"$BIN/llama-quantize" --allow-requantize --imatrix "$IM" --target-bpw 4.6 "$Q8" "$OUT/tb46.gguf" > "$OUT/tb46_quant.log" 2>&1
eval_out tb46 $?
echo "=== tb44 (target-bpw 4.4 + imatrix2) start $(date -Is)"
"$BIN/llama-quantize" --allow-requantize --imatrix "$IM" --target-bpw 4.4 "$Q8" "$OUT/tb44.gguf" > "$OUT/tb44_quant.log" 2>&1
eval_out tb44 $?
echo "[$(date -Is)] quality sweep 3 done"
