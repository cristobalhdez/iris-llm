#!/bin/bash
# D3b clean-window perf table: 3 runs x (baseline, spec) on pinned chat gen24 and 5x128 prompts.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python - <<'PY'
import subprocess, os, re, time, statistics, sys
root='.'
chat=open('logs/d3_chat_tokens.txt').read().strip()
lines=[l.strip() for l in open('logs/d3_multi5_tokens.txt') if l.strip()]
names=['new_code','json_list','story','edit_code','notes_to_json']
assert len(lines)==5
def tm(out):
 m=re.search(r'generated (\d+) tokens in ([0-9.]+)s',out); return float(m.group(2))
def run(tokens,gen,spec):
 e=os.environ.copy()
 for k in list(e):
  if k.startswith('IRIS_'): e.pop(k,None)
 e['IRIS_DFLASH_SPEC_NMAX']='4'
 if spec: e.update({'IRIS_DFLASH':'1','IRIS_DFLASH_SPEC':'1','IRIS_D3_PERF_ASSERT':'1'})
 r=subprocess.run(['./build/iris-run','--model','models/iris/nemotron-q4.iris','--tokens',tokens,'--gen',str(gen),'--ignore-eos','1'],
                  capture_output=True,text=True,env=e,timeout=200)
 if r.returncode!=0: raise RuntimeError(r.stderr[-1000:])
 assert 'SPEC_VERIFY_PATH=decode_exact' in r.stderr or not spec
 return tm(r.stdout)
def med(xs): return statistics.median(xs)
# Chat
rows=[]
for r in range(3):
 bt=run(chat,24,False); st=run(chat,24,True); rows.append((bt,st))
 print(f"chat run{r}: base {24/bt:.2f} t/s ({bt:.2f}s) spec {24/st:.2f} t/s ({st:.2f}s)",flush=True)
bc=med([a for a,b in rows]); sc=med([b for a,b in rows])
print(f"CHAT_MEDIAN base={24/bc:.2f} t/s spec={24/sc:.2f} t/s ratio={(bc/sc):.3f} {'PASS' if bc>=sc else 'FAIL'}",flush=True)
# 5x128
all_base=[]; all_spec=[]; pass_med=True
for i,(name,toks) in enumerate(zip(names,lines)):
 b=[]; s=[]
 for r in range(3):
  bt=run(toks,128,False); st=run(toks,128,True); b.append(bt); s.append(st)
 bm=med(b); sm=med(s); all_base.append(bm); all_spec.append(sm)
 ok=bm>=sm; pass_med=pass_med and ok
 print(f"P128 {name}: base_med {128/bm:.2f} t/s ({bm:.2f}s) spec_med {128/sm:.2f} t/s ({sm:.2f}s) ratio={bm/sm:.3f} {'PASS' if ok else 'FAIL'}",flush=True)
mb=med(all_base); ms=med(all_spec)
print(f"P128_MEDIAN base={128/mb:.2f} t/s spec={128/ms:.2f} t/s ratio={mb/ms:.3f} {'PASS' if mb>=ms else 'FAIL'}",flush=True)
print(f"P128_ALL_PER_PROMPT_PASS={pass_med}",flush=True)
PY
