#!/usr/bin/env python3
import os, re, sys, json, time, statistics, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
NORM=["IRIS_NO_Q4_TILED","IRIS_NO_Q4_WMMA","IRIS_NO_Q4_BM64","IRIS_NO_Q4_SIDE","IRIS_NO_FUSE_ATTN_MLP","IRIS_NO_Q4_TBATCH","IRIS_NO_Q8_TBATCH","IRIS_NO_WMMA","IRIS_NO_VERIFY_DECODE_ATTN","IRIS_NO_DFLASH_BLOCK","IRIS_NO_DFLASH_SPEC","IRIS_DFLASH","IRIS_DFLASH_SPEC","IRIS_DFLASH_PMIN","IRIS_DFLASH_SPEC_NMAX","IRIS_SPEC_FORCE_ROUNDS","IRIS_DFLASH_STAGED_VERIFY","IRIS_DFLASH_STAGED_AUTO","IRIS_DFLASH_SPEC_TRACE","IRIS_D3_PREGATE_DIR","IRIS_D3_DUMP_KV","IRIS_D3_MULTI_FILE","IRIS_D3_MULTI_GEN","IRIS_REF_ATTN","IRIS_REF_DECODE_ATTN","IRIS_PROFILE","IRIS_DUMP_DECODE_LOGITS","IRIS_USE_Q4_TBATCH","IRIS_USE_WMMA16_PREFETCH","IRIS_USE_WMMA16_BN128","IRIS_TILED_Q4_FORCE_BASE","IRIS_TILED_Q4_FORCE_PF","IRIS_TILED_Q4_FORCE_FALLBACK","IRIS_USE_Q4_TILED","IRIS_Q4_GENERIC_TILED","IRIS_D3_PERF_ASSERT","IRIS_NO_Q4_WMMA64"]
WIN=os.environ.get("IRIS_PERF_WINDOW",time.strftime("win%Y%m%d-%H%M%S"))
STATE=os.environ.get("IRIS_PERF_STATE","logs/d3_perf_bm64_state.json")
OUT=os.environ.get("IRIS_PERF_OUT","logs/d3_perf_bm64_results.json")
chat=open("logs/d3_chat64_tokens.txt").read().strip()
p128=[l.strip() for l in open("logs/d3_multi5_tokens.txt") if l.strip()]
P128_LENS=[len(x.split(",")) for x in p128]
if P128_LENS != [54,52,50,129,100]: raise SystemExit(f"PERF_FIXTURE_FAIL p128 lengths {P128_LENS} != [54,52,50,129,100]")
state={}
if os.path.exists(STATE):
 state=json.load(open(STATE))
 if state.get("window")!=WIN:
  arch=STATE+f".{state.get('window','old')}.bak"
  os.replace(STATE,arch); state={}
state.setdefault("window",WIN); state.setdefault("pairs",{})
def save():
 t=STATE+".tmp"; json.dump(state,open(t,"w"),indent=1); os.replace(t,STATE)
def arm_env(arm):
 e=os.environ.copy()
 for k in NORM: e.pop(k,None)
 if arm=="B": e["IRIS_NO_Q4_BM64"]="1"
 return e
def run_one(arm,tokstr,gen):
 cmd=["./build/iris-run","--model","models/iris/nemotron-q4.iris","--tokens",tokstr,"--gen",str(gen),"--ignore-eos","1"]
 r=subprocess.run(cmd,capture_output=True,text=True,env=arm_env(arm),timeout=300)
 if r.returncode!=0: raise RuntimeError(r.stderr[-800:])
 m=re.search(r"generated (\d+) tokens in ([0-9.]+)s",r.stdout)
 toks=r.stdout.strip().split(":",1)[-1].strip()
 c=re.search(r"q4 counters .*tiled_bm64=(\d+) rowmajor_bm64=(\d+) counters_version=(\d+)",r.stderr)
 b128=re.search(r"q4 counters .*tiled_bm128=(\d+)",r.stderr); r128=re.search(r"q4 counters .*rowmajor_bm128=(\d+)",r.stderr)
 counters={"bm64_t":int(c.group(1)),"bm64_r":int(c.group(2)),"ver":int(c.group(3)),"bm128_t":int(b128.group(1)),"bm128_r":int(r128.group(1))} if c and b128 and r128 else None
 return float(m.group(2)), toks, counters
def key(cfg,pair,conf): return f"{'conf:' if conf else ''}{cfg}:{pair}"
def run_config(cfg,conf,confirmation):
 npairs=8
 for i in range(npairs):
  k=key(cfg,i,conf)
  if k in state["pairs"]: continue
  order="AB" if i%2==0 else "BA"; rec={"cfg":cfg,"pair":i,"order":order,"conf":conf,"win":WIN}
  for arm in order:
   if cfg=="chat64":
    t,toks,c=run_one(arm,chat,1)
    rec[f"t{arm}"]=t; rec[f"tok{arm}"]=toks; rec[f"ct{arm}"]=c
   else:
    ts=[]; oks=[]; cts=[]
    for pt in p128:
     t,toks,c=run_one(arm,pt,1); ts.append(t); oks.append(toks); cts.append(c)
    rec[f"t{arm}"]=sum(ts); rec[f"tok{arm}"]=oks; rec[f"ct{arm}"]=cts
  if rec["tokA"]!=rec["tokB"]: print(f"PERF_IDENTITY_FAIL {cfg} pair={i}",flush=True); raise SystemExit(1)
  # counter assertions
  if cfg=="chat64":
   ca=[rec["ctA"]]; cb=[rec["ctB"]]
  else:
   ca=rec["ctA"]; cb=rec["ctB"]
  if any(x is None for x in ca+cb): print("PERF_COUNTER_MISSING",cfg,i,flush=True); raise SystemExit(1)
  if not all(x["ver"]==2 for x in ca+cb): print("PERF_VERSION_FAIL",flush=True); raise SystemExit(1)
  if cfg=="chat64":
   okA=all(x["bm64_t"]>0 and x["bm64_r"]>0 and x["bm128_t"]==0 and x["bm128_r"]==0 for x in ca)
   okB=all(x["bm64_t"]==0 and x["bm64_r"]==0 and x["bm128_t"]>0 and x["bm128_r"]>0 for x in cb)
  else:
   okA=True; okB=True
   for j,L in enumerate(P128_LENS):
    a=ca[j]; b=cb[j]
    if 17<=L<=64:
     okA = okA and (a["bm64_t"]>0 and a["bm64_r"]>0 and a["bm128_t"]==0 and a["bm128_r"]==0)
    else:
     okA = okA and (a["bm64_t"]==0 and a["bm64_r"]==0 and a["bm128_t"]>0 and a["bm128_r"]>0) and (a==b)
    okB = okB and (b["bm64_t"]==0 and b["bm64_r"]==0 and b["bm128_t"]>0 and b["bm128_r"]>0)
  if not (okA and okB): print("PERF_COUNTER_FAIL",cfg,i,"lens",P128_LENS if cfg=="p128" else 64,"armA",ca,"armB",cb,flush=True); raise SystemExit(1)
  rec["ratio"]=rec["tB"]/rec["tA"]
  print(f"BM64_PAIR {cfg} conf={int(conf)} pair={i} order={order} tA={rec['tA']:.3f} tB={rec['tB']:.3f} ratio={rec['ratio']:.3f} tok_eq=1 ctA={ca if cfg=='p128' else ca[0]} ctB={cb if cfg=='p128' else cb[0]}",flush=True)
  state["pairs"][k]=rec; save()
def metrics(conf):
 res={}
 for cfg in ["chat64","p128"]:
  recs=[r for k,r in state["pairs"].items() if r["cfg"]==cfg and r["conf"]==conf and r.get("win")==WIN]
  if not recs: continue
  rs=[r["ratio"] for r in recs]
  res[cfg]={"n":len(rs),"median":statistics.median(rs),"min":min(rs)}
 return res
for cfg,conf in [("chat64",True),("p128",True)]: pass
run_config("chat64",False,False); run_config("p128",False,False)
m=metrics(False); print("BM64_BASE_METRICS",json.dumps(m),flush=True)
ok=(m["chat64"]["n"]==8 and m["chat64"]["median"]>1.00 and m["p128"]["n"]==8 and m["p128"]["median"]>=1.00)
status="PASS" if ok else "FAIL"
if not ok:
 run_config("chat64",True,True); run_config("p128",True,True)
 mc=metrics(True); print("BM64_CONF_METRICS",json.dumps(mc),flush=True)
 if mc["chat64"]["median"]>1.00 and mc["p128"]["median"]>=1.00: status="PASS_NOT_REPRODUCED"
 else: status="CONFIRMED_FAIL"
json.dump({"window":WIN,"status":status,"base":m,"confirmation":metrics(True) if status!="PASS" else None},open(OUT,"w"),indent=1)
print("D3_PERF_BM64_STATUS",status,flush=True)
sys.exit(0 if status=="PASS" else 1)
