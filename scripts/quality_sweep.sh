#!/usr/bin/env bash
set -uo pipefail
cd "${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BIN=baselines/llama.cpp/build/bin
PPL=$BIN/llama-perplexity
Q8=models/gguf/ref/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf
OUT=logs/q4sweep
mkdir -p "$OUT"
echo "[$(date -Is)] GPU services managed externally via IRIS_IDLE_UNITS"
for T in Q4_0 Q4_1 Q4_K_S Q4_K_M Q5_K_M Q6_K; do
  echo "=== $T start $(date -Is)"
  "$BIN/llama-quantize" --allow-requantize "$Q8" "$OUT/$T.gguf" "$T" > "$OUT/${T}_quant.log" 2>&1
  qrc=$?
  "$PPL" -m "$OUT/$T.gguf" -f baselines/data/wikitext-2-raw/wiki.test.raw -c 512 --chunks 100 --kl-divergence --kl-divergence-base baselines/quality/q8_logits.bin -ngl 99 -fa on > "$OUT/${T}_ppl.log" 2>&1
  prc=$?
  kv=$("$PWD/.venv/bin/python" - "$OUT/$T.gguf" <<'PY'
import os, sys
sys.path.insert(0, os.path.join(os.environ.get('LLAMA_CPP_DIR', os.path.expanduser('~/llama.cpp')), 'gguf-py'))
from gguf import GGUFReader
r=GGUFReader(sys.argv[1])
stream=0; gather=0; proj=0
for t in r.tensors:
    nb=int(t.n_bytes)
    if t.name=='per_layer_token_embd.weight': gather+=nb
    elif t.name=='token_embd.weight': stream+=nb  # tied lm_head streamed
    elif t.name.startswith('blk.'): stream+=nb
    else: proj+=nb
# params streamed: blk + token_embd + per_layer_model_proj
par=0
for t in r.tensors:
    n=1
    for d in t.shape: n*=int(d)
    if t.name.startswith('blk.') or t.name=='token_embd.weight' or t.name=='per_layer_model_proj.weight': par+=n
print(f"stream_gb={stream/1e9:.3f} bpb={stream*8/par:.3f} gather_gb={gather/1e9:.3f} other_gb={proj/1e9:.3f}")
PY
)
  kld=$(grep -aE "Mean KLD" "$OUT/${T}_ppl.log" | tail -1)
  top=$(grep -aE "Same top p" "$OUT/${T}_ppl.log" | tail -1)
  pplq=$(grep -aE "Mean PPL\(Q\)" "$OUT/${T}_ppl.log" | tail -1)
  pplb=$(grep -aE "Mean PPL\(base\)" "$OUT/${T}_ppl.log" | tail -1)
  echo "$T: qrc=$qrc prc=$prc | $kv | $kld | $top | $pplq | $pplb"
  rm -f "$OUT/$T.gguf"
done
echo "[$(date -Is)] quality sweep done"
