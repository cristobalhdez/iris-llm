#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
mkdir -p logs/staged_gate
run_tok() { # tag prompt_line gen nmax pmin forced staged
 local tag=$1 line=$2 gen=$3 nmax=$4 pmin=$5 fr=$6 st=$7
 local T; T=$(sed -n "${line}p" logs/d3_multi5_tokens.txt)
 rm -rf "logs/staged_gate/${tag}.kv"; mkdir -p "logs/staged_gate/${tag}.kv"
 local args=(./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen "$gen" --ignore-eos 1)
 env -u IRIS_DFLASH -u IRIS_DFLASH_SPEC -u IRIS_DFLASH_PMIN -u IRIS_DFLASH_SPEC_NMAX -u IRIS_SPEC_FORCE_ROUNDS -u IRIS_D3_PERF_ASSERT -u IRIS_D3_DUMP_KV -u IRIS_DFLASH_STAGED_VERIFY -u IRIS_DFLASH_STAGED_AUTO -u IRIS_DFLASH_SPEC_TRACE \
  IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_D3_PERF_ASSERT=1 IRIS_DFLASH_SPEC_NMAX="$nmax" ${pmin:+IRIS_DFLASH_PMIN=$pmin} ${fr:+IRIS_SPEC_FORCE_ROUNDS=$fr} IRIS_DFLASH_STAGED_VERIFY="$st" IRIS_D3_DUMP_KV="logs/staged_gate/${tag}.kv" \
  "${args[@]}" >"logs/staged_gate/${tag}.out" 2>"logs/staged_gate/${tag}.err"
}
run_text() { # tag prompt staged
 local tag=$1 p=$2 st=$3
 rm -rf "logs/staged_gate/${tag}.kv"; mkdir -p "logs/staged_gate/${tag}.kv"
 env -u IRIS_DFLASH -u IRIS_DFLASH_SPEC -u IRIS_DFLASH_PMIN -u IRIS_SPEC_FORCE_ROUNDS -u IRIS_NO_DFLASH_SPEC -u IRIS_NO_DFLASH_BLOCK -u IRIS_D3_PERF_ASSERT -u IRIS_D3_DUMP_KV -u IRIS_DFLASH_STAGED_VERIFY -u IRIS_DFLASH_STAGED_AUTO -u IRIS_DFLASH_SPEC_TRACE \
  IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_D3_PERF_ASSERT=1 IRIS_DFLASH_SPEC_NMAX=4 IRIS_DFLASH_STAGED_VERIFY="$st" IRIS_D3_DUMP_KV="logs/staged_gate/${tag}.kv" \
  ./build/iris-run --model models/iris/nemotron-q4.iris --tokenizer "$TOK" --chat-user "$p" --temp 0 --repeat-penalty 1 --n-predict 16 --ignore-eos 1 >"logs/staged_gate/${tag}.out" 2>"logs/staged_gate/${tag}.err"
}
# tokens-mode cases
run_tok tok_new_st0 1 32 4 "" "" 0; run_tok tok_new_st1 1 32 4 "" "" 1
run_tok tok_story_st0 3 32 4 "" "" 0; run_tok tok_story_st1 3 32 4 "" "" 1
# forced tokens rounds (tokens loop only)
FR="999,5,5,5;0,0,0,0;7,7,7,7"
run_tok force_st0 1 16 4 "" "$FR" 0; run_tok force_st1 1 16 4 "" "$FR" 1
# nmax0 and pmin m==0 cases
run_tok n0_st0 1 16 0 "" "" 0; run_tok n0_st1 1 16 0 "" "" 1
run_tok p50_st0 1 16 4 0.5 "" 0; run_tok p50_st1 1 16 4 0.5 "" 1
run_tok p99_st0 1 16 4 0.99 "" 0; run_tok p99_st1 1 16 4 0.99 "" 1
# determinism3 staged
run_tok det_a 1 16 4 "" "" 1; run_tok det_b 1 16 4 "" "" 1; run_tok det_c 1 16 4 "" "" 1
# chat-user text mode
run_text txt0_st0 "Write a short story about a robot." 0; run_text txt0_st1 "Write a short story about a robot." 1
run_text txt1_st0 "List three prime numbers." 0; run_text txt1_st1 "List three prime numbers." 1
.venv/bin/python - <<'PY'
import os,re,sys,numpy as np
ok=True
def tok_ids(p):
 s=open(p).read().strip().splitlines()[-1]
 assert ':' in s,(p,s[:100])
 return s.split(':',1)[1].strip()
def out_text(p):
 lines=open(p).read().splitlines()
 return [l for l in lines if l.startswith('OUTPUT:')]
def stats(p):
 s=open(p).read(); m=re.search(r'SPEC_STATS cycles=(\d+) drafted=(\d+) accepted_drafts=(\d+) tau=([0-9.]+).*?hist=([0-9,]+)',s)
 if not m: return None
 return m.groups()
def cmp_kv(a,b):
 if not(os.path.isdir(a) and os.path.isdir(b)): return False,1
 fa=sorted(os.listdir(a)); fb=sorted(os.listdir(b))
 if fa!=fb or len(fa)==0: print("KV_FILESET_FAIL",a,b,len(fa),len(fb)); return False,1
 bad=0
 for f in fa:
  x=np.fromfile(os.path.join(a,f),dtype=np.uint16); y=np.fromfile(os.path.join(b,f),dtype=np.uint16)
  if x.shape!=y.shape: bad+=1
  else: bad+=int((x!=y).sum())
 return bad==0,bad
def eng(name):
 e0=open(f'logs/staged_gate/{name}_st0.err').read(); e1=open(f'logs/staged_gate/{name}_st1.err').read()
 return ('STAGED_VERIFY=1' in e1) and ('STAGED_VERIFY=1' not in e0)
def chk_tok(name):
 global ok
 a=tok_ids(f'logs/staged_gate/{name}_st0.out'); b=tok_ids(f'logs/staged_gate/{name}_st1.out')
 sa=stats(f'logs/staged_gate/{name}_st0.err'); sb=stats(f'logs/staged_gate/{name}_st1.err')
 kvok,kvbad=cmp_kv(f'logs/staged_gate/{name}_st0.kv',f'logs/staged_gate/{name}_st1.kv')
 en=eng(name); good=(a==b and sa is not None and sa==sb and kvok and en); ok=ok and good
 print(f'STAGED_{name} {"PASS" if good else "FAIL"} tok_eq={a==b} stats_eq={sa==sb and sa is not None} kvbit={kvbad} engaged={en}')
def chk_text(name):
 global ok
 a=out_text(f'logs/staged_gate/{name}_st0.out'); b=out_text(f'logs/staged_gate/{name}_st1.out')
 sa=stats(f'logs/staged_gate/{name}_st0.err'); sb=stats(f'logs/staged_gate/{name}_st1.err')
 kvok,kvbad=cmp_kv(f'logs/staged_gate/{name}_st0.kv',f'logs/staged_gate/{name}_st1.kv')
 en=eng(name); good=(a==b and len(a)>0 and sa is not None and sa==sb and kvok and en); ok=ok and good
 print(f'STAGED_{name} {"PASS" if good else "FAIL"} out_eq={a==b} stats_eq={sa==sb and sa is not None} kvbit={kvbad} engaged={en}')
for n in ['tok_new','tok_story','force','n0','p50','p99']: chk_tok(n)
chk_text('txt0'); chk_text('txt1')
# determinism3
a=tok_ids('logs/staged_gate/det_a.out'); b=tok_ids('logs/staged_gate/det_b.out'); c=tok_ids('logs/staged_gate/det_c.out')
k1,b1=cmp_kv('logs/staged_gate/det_a.kv','logs/staged_gate/det_b.kv'); k2,b2=cmp_kv('logs/staged_gate/det_a.kv','logs/staged_gate/det_c.kv')
sa=stats('logs/staged_gate/det_a.err'); sb=stats('logs/staged_gate/det_b.err'); sc=stats('logs/staged_gate/det_c.err')
good=(a==b==c and k1 and k2 and sa==sb==sc); ok=ok and good
print(f'STAGED_DETERMINISM3 {"PASS" if good else "FAIL"} kvbit={b1+b2}')
print('STAGED_SPEC_GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
