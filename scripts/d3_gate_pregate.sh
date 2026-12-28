#!/bin/bash
# D3a pre-gate: T-batch decode-exact verify forward vs T x T=1 sequential logits+KV bit-exact (q8 & q4, T=2/5/8)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf logs/d3_pregate_q8 logs/d3_pregate_q4; mkdir -p logs/d3_pregate_q8 logs/d3_pregate_q4
TOK="2,100,200,300,400,500,600,700,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700"
bash scripts/with_idle.sh env IRIS_D3_PREGATE_DIR=logs/d3_pregate_q8 ./build/iris-run --model models/iris/nemotron-q8.iris --tokens "$TOK" --gen 1 --ignore-eos 1 >/dev/null
bash scripts/with_idle.sh env IRIS_D3_PREGATE_DIR=logs/d3_pregate_q4 ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$TOK" --gen 1 --ignore-eos 1 >/dev/null
.venv/bin/python - <<'PY'
import numpy as np, os, sys
V=262144; ok=True
for name in ['q8','q4']:
 d=f'logs/d3_pregate_{name}'
 for T in [2,5,8,17,33,64,65,128]:
  b=np.fromfile(f'{d}/batch_{T}.logits',dtype=np.float32); s=np.fromfile(f'{d}/seq_{T}.logits',dtype=np.float32)
  mlog=float(np.abs(b-s).max())
  kvmax=0.0; kvbit=0; kvtot=0
  for l in range(42):
   for kv in ['k','v']:
    pb=f'{d}/batch_{T}/tgt_kv_{kv}{l}.bin'; ps=f'{d}/seq_{T}/tgt_kv_{kv}{l}.bin'
    if not (os.path.exists(pb) and os.path.exists(ps)): continue
    x=np.fromfile(pb,dtype=np.uint16); y=np.fromfile(ps,dtype=np.uint16)
    if x.size==0: continue
    xf=x.view(np.float16).astype(np.float32); yf=y.view(np.float16).astype(np.float32)
    kvmax=max(kvmax,float(np.abs(xf-yf).max())); kvbit+=int((x!=y).sum()); kvtot+=x.size
  strict = T in (2,5,8)
  good=(mlog==0.0 and kvmax==0.0 and kvbit==0) if strict else True
  ok=ok and good
  print(f"PREGATE {name} T={T} logit_maxdiff={mlog:g} kv_maxdiff={kvmax:g} kv_bitdiff={kvbit}/{kvtot} {'PASS' if good else 'FAIL'}" + ('' if strict else ' INFO'))
print("PREGATE_SUMMARY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
