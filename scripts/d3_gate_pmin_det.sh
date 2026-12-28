#!/bin/bash
# pmin early-stop + accept reference + spec determinism3
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/accept_ref.py | grep -q "ACCEPT_REF PASS"
T=$(cat logs/d3_chat_tokens.txt)
bash scripts/with_idle.sh ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen 16 --ignore-eos 1 > /tmp/d3_pm_base.out 2>/dev/null
for pm in 0.5 0.99; do
  bash scripts/with_idle.sh env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_DFLASH_PMIN=$pm ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen 16 --ignore-eos 1 > /tmp/d3_pm_$pm.out 2>/tmp/d3_pm_$pm.err
done
.venv/bin/python - <<'PY'
import re
def g(p):
 s=open(p).read(); return list(map(int,re.search(r':(.*)',s).group(1).split()))
b=g('/tmp/d3_pm_base.out')
ok=all(g(f'/tmp/d3_pm_{pm}.out')==b for pm in ['0.5','0.99'])
print("PMIN identity", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
for i in 1 2 3; do
 rm -rf logs/d3_spec_det$i && mkdir -p logs/d3_spec_det$i
 bash scripts/with_idle.sh env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_D3_DUMP_KV=logs/d3_spec_det$i ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen 16 --ignore-eos 1 > /tmp/d3_sdet$i.out 2>/dev/null
done
.venv/bin/python - <<'PY'
import hashlib, os, re
def h(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
def out(i): return re.search(r':(.*)',open(f'/tmp/d3_sdet{i}.out').read()).group(1)
ok=out(1)==out(2)==out(3)
files=sorted(os.listdir('logs/d3_spec_det1'))
for f in files:
 ok=ok and all(os.path.exists(f'logs/d3_spec_det{i}/{f}') and h(f'logs/d3_spec_det1/{f}')==h(f'logs/d3_spec_det{i}/{f}') for i in (2,3))
print("DETERMINISM3", "PASS" if ok else "FAIL", "kv_files", len(files))
raise SystemExit(0 if ok else 1)
PY
