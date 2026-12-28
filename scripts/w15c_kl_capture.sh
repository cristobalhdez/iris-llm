#!/bin/bash
# Per-variant logits capture on T5 gate tokens + T64 window tokens, vs Q8 reference.
set -u
WS="${IRIS_W15C_WS:-$(cd "$(dirname "$0")/.." && pwd)}"
BIN=$WS/build/iris-run
MODELS=${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/models/iris
OUT=$WS/logs_kl
mkdir -p $OUT
T5="2,100,200,300,400"
T64=$(python3 -c "import json, os;d=json.load(open(os.path.join(os.environ.get('IRIS_ROOT', os.getcwd()), 'logs/kl_b2_ref_t64.json')));print(','.join(map(str,d['tokens'])))")
for m in nemotron-q8.iris nemotron-q4.iris nemotron-q4bal.iris nemotron-q4emb.iris nemotron-q4-out1.iris; do
  tag=${m#nemotron-}; tag=${tag%.iris}
  for setname in t5 t64; do
    if [ "$setname" = t5 ]; then TOK=$T5; else TOK=$T64; fi
    echo "=== $tag $setname $(date +%s) ==="
    $BIN --model $MODELS/$m --tokens "$TOK" --logits-out $OUT/our_${tag}_${setname}.bin --quiet 2>&1 | tail -3
  done
done
echo "ALL_DONE $(date +%s)"
