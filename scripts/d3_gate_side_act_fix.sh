#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
TOK=$(sed -n 's/^TOK="\(.*\)"/\1/p' scripts/d3_gate_pregate.sh)
CH=$(cat logs/d3_chat64_tokens.txt | tr -d '\n')
run_pre() { # tag model extra
 local tag=$1 model=$2 extra=$3
 rm -rf "logs/side_act_$tag"; mkdir -p "logs/side_act_$tag"
 set +e
 ( for v in $(compgen -e | grep '^IRIS_' || true); do unset "$v" || true; done
   [ -n "$extra" ] && eval "export $extra"
   IRIS_D3_PREGATE_DIR="logs/side_act_$tag" ./build/iris-run --model "$model" --tokens "$TOK" --gen 1 --ignore-eos 1 >"logs/side_act_$tag.out" 2>"logs/side_act_$tag.err" )
 echo $? >"logs/side_act_$tag.rc"; set -e
}
run_pre def models/iris/nemotron-q4-out1.iris ""
run_pre nofuse models/iris/nemotron-q4-out1.iris "IRIS_NO_FUSE_ATTN_MLP=1"
run_pre bdef models/iris/nemotron-q4.iris ""
run_pre bnofuse models/iris/nemotron-q4.iris "IRIS_NO_FUSE_ATTN_MLP=1"
run_dec() { # tag model extra
 local tag=$1 model=$2 extra=$3
 set +e
 ( for v in $(compgen -e | grep '^IRIS_' || true); do unset "$v" || true; done
   [ -n "$extra" ] && eval "export $extra"
   ./build/iris-run --model "$model" --tokens "$CH" --gen 4 --ignore-eos 1 >"logs/side_act_dec_$tag.out" 2>"logs/side_act_dec_$tag.err" )
 echo $? >"logs/side_act_dec_$tag.rc"; set -e
}
run_dec def models/iris/nemotron-q4-out1.iris ""
run_dec nofuse models/iris/nemotron-q4-out1.iris "IRIS_NO_FUSE_ATTN_MLP=1"
run_dec bdef models/iris/nemotron-q4.iris ""
run_dec bnofuse models/iris/nemotron-q4.iris "IRIS_NO_FUSE_ATTN_MLP=1"
.venv/bin/python - <<'PY'
import os,json,sys,numpy as np
D="logs"; res={}
def rc(t): return int(open(f"{D}/side_act_{t}.rc").read().strip())
def rcd(t): return int(open(f"{D}/side_act_dec_{t}.rc").read().strip())
def cmp_dirs(a,b):
 bad=0; miss=0; kvn=0; ln=0
 for T in [2,5,8,17,33,64,65,128]:
  for kind in ["batch","seq"]:
   pa=f"{D}/side_act_{a}/{kind}_{T}.logits"; pb=f"{D}/side_act_{b}/{kind}_{T}.logits"
   if not(os.path.exists(pa) and os.path.exists(pb)): miss+=1; continue
   x=np.fromfile(pa,dtype=np.uint32); y=np.fromfile(pb,dtype=np.uint32)
   if x.shape!=y.shape or not np.array_equal(x,y): bad+=1; print("LOGIT_DIFF",a,b,kind,T)
   else: ln+=1
   da=f"{D}/side_act_{a}/{kind}_{T}"; db=f"{D}/side_act_{b}/{kind}_{T}"
   if not(os.path.isdir(da) and os.path.isdir(db)): miss+=1; continue
   fa=sorted(os.listdir(da)); fb=sorted(os.listdir(db))
   if fa!=fb: bad+=1; print("KV_FILESET_DIFF",a,b,kind,T); continue
   for f in fa:
    u=np.fromfile(os.path.join(da,f),dtype=np.uint16); v=np.fromfile(os.path.join(db,f),dtype=np.uint16)
    if u.shape!=v.shape or (u!=v).any(): bad+=1; print("KV_DIFF",a,b,kind,T,f)
    kvn+=1
 return bad,miss,kvn,ln
def toks(p): return open(p).read().strip().split(":",1)[1].strip()
marker_nf="IRIS_NO_FUSE_ATTN_MLP=1 active" in open(f"{D}/side_act_nofuse.err").read()
marker_def="IRIS_NO_FUSE_ATTN_MLP=1 active" not in open(f"{D}/side_act_def.err").read()
bad,miss,kvn,ln=cmp_dirs("def","nofuse")
tok=toks(f"{D}/side_act_dec_def.out")==toks(f"{D}/side_act_dec_nofuse.out")
good=(rc("def")==0 and rc("nofuse")==0 and bad==0 and miss==0 and kvn==768 and ln==16 and tok and marker_nf and marker_def)
print(f"SIDE_ACT_FIX side {'PASS' if good else 'FAIL'} bad={bad} miss={miss} kvfiles={kvn} logits_eq_rows={ln} tok_eq={tok} marker={marker_nf and marker_def}")
res["side"]={"bad":bad,"miss":miss,"kv_files":kvn,"pregate_logits_eq":ln,"tok_eq":tok,"marker":marker_nf and marker_def,"pass":good}
bad2,miss2,kvn2,ln2=cmp_dirs("bdef","bnofuse")
tok2=toks(f"{D}/side_act_dec_bdef.out")==toks(f"{D}/side_act_dec_bnofuse.out")
good2=(rc("bdef")==0 and rc("bnofuse")==0 and rcd("bdef")==0 and rcd("bnofuse")==0 and bad2==0 and miss2==0 and kvn2==768 and ln2==16 and tok2)
print(f"SIDE_ACT_FIX base_canary {'PASS' if good2 else 'FAIL'} bad={bad2} miss={miss2} kvfiles={kvn2} logits_eq_rows={ln2} tok_eq={tok2}")
res["base_canary"]={"bad":bad2,"miss":miss2,"kv_files":kvn2,"pregate_logits_eq":ln2,"tok_eq":tok2,"pass":good2}
ok=good and good2
json.dump({"pass":ok,"tests":res},open(f"{D}/d3_side_act_fix_results.json","w"),indent=1)
print("SIDE_ACT_FIX_GATE","PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
PY
