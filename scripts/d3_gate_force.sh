#!/bin/bash
# Forced multi-cycle rollback (all-accept, reject@0, reject@3, normal) with target+draft KV bit-exact compare
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(cat logs/d3_chat_tokens.txt)
rm -rf logs/d3_force_base logs/d3_force_refd logs/d3_force_spec; mkdir -p logs/d3_force_base logs/d3_force_refd logs/d3_force_spec
bash scripts/with_idle.sh env IRIS_D3_DUMP_KV=logs/d3_force_base ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen 16 --ignore-eos 1 > /tmp/d3_fb.out
bash scripts/with_idle.sh env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_NO_DFLASH_BLOCK=1 IRIS_D3_DUMP_KV=logs/d3_force_refd ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen 16 --ignore-eos 1 > /tmp/d3_fr.out
BASE=$(tail -1 /tmp/d3_fb.out | sed 's/.*: //')
.venv/bin/python - "$BASE" <<'PY' > /tmp/d3_force_rounds.txt
import sys
g=list(map(int,sys.argv[1].split())); print(f"{g[1]},{g[2]},{g[3]},{g[4]};{(g[6]+1)%262144};{g[7]},{g[8]},{g[9]},{(g[10]+1)%262144}")
PY
FR=$(cat /tmp/d3_force_rounds.txt)
bash scripts/with_idle.sh env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_SPEC_FORCE_ROUNDS="$FR" IRIS_D3_DUMP_KV=logs/d3_force_spec ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen 16 --ignore-eos 1 > /tmp/d3_fs.out
.venv/bin/python - <<'PY'
import numpy as np, os, sys, re
def gen(p):
 s=open(p).read(); m=re.search(r':(.*)',s); return list(map(int,m.group(1).split()))
ok=gen('/tmp/d3_fb.out')==gen('/tmp/d3_fs.out')
print("FORCE sequence_identity", "PASS" if ok else "FAIL")
for d1,d2,prefix,exp_missing in [('logs/d3_force_spec','logs/d3_force_base','tgt_kv_',36),('logs/d3_force_spec','logs/d3_force_refd','draft_kv_',74)]:
 mx=0.0; bit=0; tot=0; miss=0
 for l in range(42):
  for kv in ['k','v']:
   p1=f'{d1}/{prefix}{kv}{l}.bin'; p2=f'{d2}/{prefix}{kv}{l}.bin'
   if not (os.path.exists(p1) and os.path.exists(p2)): miss+=1; continue
   x=np.fromfile(p1,dtype=np.uint16); y=np.fromfile(p2,dtype=np.uint16)
   if x.size==0: continue
   xf=x.view(np.float16).astype(np.float32); yf=y.view(np.float16).astype(np.float32)
   mx=max(mx,float(np.abs(xf-yf).max())); bit+=int((x!=y).sum()); tot+=x.size
 good=(mx==0.0 and bit==0 and miss==exp_missing); ok=ok and good
 print(f"FORCE {prefix} maxdiff={mx:g} bitdiff={bit}/{tot} missing={miss} {'PASS' if good else 'FAIL'}")
print("FORCE_SUMMARY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
PY
