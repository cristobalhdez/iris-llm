#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
D=logs/sel_trace; rm -rf "$D"; mkdir -p "$D"
CLEAN=(-u IRIS_NO_Q4_TILED -u IRIS_NO_Q4_WMMA -u IRIS_NO_Q4_BM64 -u IRIS_NO_Q4_SIDE -u IRIS_NO_FUSE_ATTN_MLP -u IRIS_NO_Q4_TBATCH -u IRIS_NO_Q8_TBATCH -u IRIS_NO_WMMA -u IRIS_NO_VERIFY_DECODE_ATTN -u IRIS_NO_DFLASH_BLOCK -u IRIS_NO_DFLASH_SPEC -u IRIS_DFLASH -u IRIS_DFLASH_SPEC -u IRIS_DFLASH_PMIN -u IRIS_DFLASH_SPEC_NMAX -u IRIS_SPEC_FORCE_ROUNDS -u IRIS_DFLASH_STAGED_VERIFY -u IRIS_DFLASH_STAGED_AUTO -u IRIS_DFLASH_SPEC_TRACE -u IRIS_D3_PREGATE_DIR -u IRIS_D3_DUMP_KV -u IRIS_D3_MULTI_FILE -u IRIS_D3_MULTI_GEN -u IRIS_REF_ATTN -u IRIS_REF_DECODE_ATTN -u IRIS_PROFILE -u IRIS_DUMP_DECODE_LOGITS -u IRIS_USE_Q4_TBATCH -u IRIS_USE_WMMA16_PREFETCH -u IRIS_USE_WMMA16_BN128 -u IRIS_TILED_Q4_FORCE_BASE -u IRIS_TILED_Q4_FORCE_PF -u IRIS_TILED_Q4_FORCE_FALLBACK -u IRIS_USE_Q4_TILED -u IRIS_Q4_GENERIC_TILED -u IRIS_D3_PERF_ASSERT -u IRIS_NO_Q4_WMMA64 -u IRIS_NO_SIDE_BATCH)
run_tok() { # tag line gen nmax pmin fr staged trace [npredict override]
 local tag=$1 line=$2 gen=$3 nmax=$4 pmin=$5 fr=$6 st=$7 tr=$8 np=${9:-}
 local T; T=$(sed -n "${line}p" logs/d3_multi5_tokens.txt)
 rm -rf "$D/${tag}.kv"; mkdir -p "$D/${tag}.kv"
 local args=(./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen "$gen" --ignore-eos 1)
 [ -n "$np" ] && args=(./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$T" --gen "$np" --ignore-eos 1)
 env "${CLEAN[@]}" IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_D3_PERF_ASSERT=1 IRIS_DFLASH_SPEC_NMAX="$nmax" ${pmin:+IRIS_DFLASH_PMIN=$pmin} ${fr:+IRIS_SPEC_FORCE_ROUNDS=$fr} IRIS_DFLASH_STAGED_VERIFY="$st" ${tr:+IRIS_DFLASH_SPEC_TRACE=1} IRIS_D3_DUMP_KV="$D/${tag}.kv" "${args[@]}" >"$D/${tag}.out" 2>"$D/${tag}.err"
}
run_text() { # tag prompt staged trace npredict
 local tag=$1 p=$2 st=$3 tr=$4 np=$5
 rm -rf "$D/${tag}.kv"; mkdir -p "$D/${tag}.kv"
 env "${CLEAN[@]}" IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_D3_PERF_ASSERT=1 IRIS_DFLASH_SPEC_NMAX=4 IRIS_DFLASH_STAGED_VERIFY="$st" ${tr:+IRIS_DFLASH_SPEC_TRACE=1} IRIS_D3_DUMP_KV="$D/${tag}.kv" ./build/iris-run --model models/iris/nemotron-q4.iris --tokenizer "$TOK" --chat-user "$p" --temp 0 --repeat-penalty 1 --n-predict "$np" --ignore-eos 1 >"$D/${tag}.out" 2>"$D/${tag}.err"
}
FR="999,5,5,5;0,0,0,0;7,7,7,7"
TOKCASES=(
 "tok_new 1 32 4 x x 0 x"
 "tok_story 3 32 4 x x 0 x"
 "force 1 16 4 x x 0 x"
 "force 1 16 4 x x 0 x"
 "n0 1 16 0 x x 0 x"
 "p50 1 16 4 0.5 x 0 x"
 "p99 1 16 4 0.99 x 0 x"
)
tokcase() { local tag=$1 line=$2 gen=$3 nmax=$4 pmin=$5 fr=$6 st=$7; [ "$pmin" = x ] && pmin=""; [ "$fr" = x ] && fr=""; if [ "$tag" = force ]; then fr="$FR"; fi; echo "$tag|$line|$gen|$nmax|$pmin|$fr|$st"; }
while IFS=' ' read -r tag line gen nmax pmin fr st; do
 [ "$pmin" = x ] && pmin=""; [ "$fr" = x ] && fr=""; [ "$tag" = force ] && fr="$FR"
 if [ "$tag" = det ]; then continue; fi
 run_tok "${tag}_off" "$line" "$gen" "$nmax" "$pmin" "$fr" "$st" ""
 run_tok "${tag}_on"  "$line" "$gen" "$nmax" "$pmin" "$fr" "$st" 1
done <<'CASES'
tok_new 1 32 4 x x 0
tok_story 3 32 4 x x 0
force 1 16 4 x x 0
n0 1 16 0 x x 0
p50 1 16 4 0.5 x 0
p99 1 16 4 0.99 x 0
det 1 16 4 x x 1
CASES
run_tok det_off 1 16 4 "" "" 1 ""
run_tok det_on  1 16 4 "" "" 1 1
run_tok probe_on 1 16 999 "" "" 0 1
run_tok c0_tok_off 1 0 4 "" "" 0 "" 0
run_tok c0_tok_on 1 0 4 "" "" 0 1 0
run_text t02_off "Write a short story about a robot." 0 "" 16
run_text t02_on  "Write a short story about a robot." 0 1 16
run_text txt1_off "List three prime numbers." 0 "" 16
run_text txt1_on  "List three prime numbers." 0 1 16
run_text c0_off "Write a short story about a robot." 0 "" 0
run_text c0_on  "Write a short story about a robot." 0 1 0
.venv/bin/python - <<'PY'
import os,re,sys
D='logs/sel_trace'; ok=True
def out_norm(p):
 ls=open(p).read().splitlines()
 for l in reversed(ls):
  m=re.match(r'^generated \d+ tokens .*?: (.*)$',l)
  if m: return 'TOK '+m.group(1)
 return '\n'.join([l for l in ls if l.startswith('OUTPUT:')])
def stats(p):
 s=open(p).read()
 m=re.search(r'SPEC_STATS cycles=(\d+) drafted=(\d+) accepted_drafts=(\d+) tau=([0-9.]+).*?draft_ms=([0-9.]+) verify_ms=([0-9.]+) total_ms=([0-9.]+) hist=([0-9,]+)',s)
 if not m: return None
 return m.groups()
def traces(p):
 xs=[]
 for l in open(p):
  if l.startswith('SEL_TRACE '):
   d=dict(re.findall(r'(\w+)=([-0-9.]+)',l))
   xs.append({k:float(v) for k,v in d.items()})
 return xs
def chk(name, forced_expect=None, nmax_exp=None, allowed_fail=False):
 global ok
 so=stats(f'{D}/{name}_off.err'); son=stats(f'{D}/{name}_on.err')
 oo=out_norm(f'{D}/{name}_off.out'); oon=out_norm(f'{D}/{name}_on.out')
 tro=traces(f'{D}/{name}_off.err'); trn=traces(f'{D}/{name}_on.err')
 good=(oo==oon and (so is not None and so[:4]==son[:4] if son else so is None) and len(tro)==0)
 msg=[f'out_eq={oo==oon}']
 if son:
  cyc=int(son[0]); good=good and len(trn)==cyc
  good=good and [int(x['cycle']) for x in trn]==list(range(cyc))
  good=good and int(sum(x['accepted'] for x in trn))==int(son[2]) and int(sum(x['drafted'] for x in trn))==int(son[1])
  good=good and all(x['drafted']<=x['nmax'] and x['c_draft_ms']>=0 and x['c_verify_ms']>=0 and x['c_total_ms']>=x['c_draft_ms']+x['c_verify_ms']-0.02 for x in trn)
  good=good and abs(sum(x['c_draft_ms'] for x in trn)-float(son[4]))<=0.5 and abs(sum(x['c_verify_ms'] for x in trn)-float(son[5]))<=0.5
  if forced_expect is not None:
   good=good and all(int(x['forced'])==forced_expect(i) for i,x in enumerate(trn))
  if nmax_exp is not None:
   good=good and all(int(x['nmax'])==nmax_exp(i,x) for i,x in enumerate(trn))
  msg.append(f'cycles={cyc} ntraces={len(trn)} sums_ok={int(sum(x["accepted"] for x in trn))==int(son[2])}')
 else:
  good=good and len(trn)==0; msg.append('no_stats')
 ok=ok and good
 print(f'TRACE_{name} {"PASS" if good else "FAIL"} '+' '.join(msg))
for base in ['tok_new','tok_story','n0','p50','p99']:
 chk(base,nmax_exp=lambda i,x: x['nmax'])
chk('force',forced_expect=lambda i: 1 if i<3 else 0)
chk('det')
chk('t02',forced_expect=lambda i:0)
chk('txt1',forced_expect=lambda i:0)
# cycles0 token/text
for base in ['c0_tok','c0']:
 tro=traces(f'{D}/{base}_off.err'); trn=traces(f'{D}/{base}_on.err'); so=stats(f'{D}/{base}_off.err'); sn=stats(f'{D}/{base}_on.err')
 g=(len(tro)==0 and len(trn)==0 and ((so is None or so[0]=='0') and (sn is None or sn[0]=='0')))
 ok=ok and g; print(f'TRACE_{base} {"PASS" if g else "FAIL"} cycles0 traces_off={len(tro)} traces_on={len(trn)}')
# forced probe nmax clamp and staged trace present
p=traces(f'{D}/probe_on.err'); g=len(p)>0 and all(int(x['nmax'])==7 for x in p)
ok=ok and g; print(f'TRACE_NMAX_PROBE {"PASS" if g else "FAIL"} max={max([int(x["nmax"]) for x in p], default=None)}')
print('SEL_TRACE_CHECK','PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
