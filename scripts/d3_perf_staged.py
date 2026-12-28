#!/usr/bin/env python3
# Pre-registered fresh-state paired gate: A=staged verify, B=batch verify, spec-on.
import os,re,sys,json,time,fcntl,hashlib,subprocess,statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
CHAT64_SHA="70493242818d02ff5a5502e75e16ad794c7b82cd310198a6afbf21675ec9bc12"
NORM=["IRIS_NO_Q4_TILED","IRIS_NO_Q4_WMMA","IRIS_NO_Q4_BM64","IRIS_NO_Q4_SIDE","IRIS_NO_FUSE_ATTN_MLP","IRIS_NO_Q4_TBATCH","IRIS_NO_Q8_TBATCH","IRIS_NO_WMMA","IRIS_NO_VERIFY_DECODE_ATTN","IRIS_NO_DFLASH_BLOCK","IRIS_NO_DFLASH_SPEC","IRIS_DFLASH","IRIS_DFLASH_SPEC","IRIS_DFLASH_PMIN","IRIS_DFLASH_SPEC_NMAX","IRIS_SPEC_FORCE_ROUNDS","IRIS_DFLASH_STAGED_VERIFY","IRIS_DFLASH_STAGED_AUTO","IRIS_DFLASH_SPEC_TRACE","IRIS_D3_PREGATE_DIR","IRIS_D3_DUMP_KV","IRIS_D3_MULTI_FILE","IRIS_D3_MULTI_GEN","IRIS_REF_ATTN","IRIS_REF_DECODE_ATTN","IRIS_PROFILE","IRIS_DUMP_DECODE_LOGITS","IRIS_USE_Q4_TBATCH","IRIS_USE_WMMA16_PREFETCH","IRIS_USE_WMMA16_BN128","IRIS_TILED_Q4_FORCE_BASE","IRIS_TILED_Q4_FORCE_PF","IRIS_TILED_Q4_FORCE_FALLBACK","IRIS_USE_Q4_TILED","IRIS_Q4_GENERIC_TILED","IRIS_D3_PERF_ASSERT"]
SMOKE=os.environ.get("IRIS_PERF_SMOKE")=="1"
STATE=os.environ.get("IRIS_PERF_STATE","logs/d3_perf_staged_state.json")
OUT=os.environ.get("IRIS_PERF_OUT","logs/d3_perf_staged_results.json")
WIN=os.environ.get("IRIS_PERF_WINDOW",time.strftime("win%Y%m%d-%H%M%S"))
chat=open("logs/d3_chat64_tokens.txt").read().strip()
assert hashlib.sha256((chat+"\n").encode()).hexdigest()==CHAT64_SHA,"chat64 sha mismatch"
p128=[l.strip() for l in open("logs/d3_multi5_tokens.txt") if l.strip()]
assert len(p128)==5
lockfd=os.open("logs/d3_gate.lock",os.O_CREAT|os.O_RDWR,0o644)
try: fcntl.flock(lockfd,fcntl.LOCK_EX|fcntl.LOCK_NB)
except OSError: print("PERF_LOCK_BUSY",flush=True); sys.exit(3)
state={}
if os.path.exists(STATE):
 state=json.load(open(STATE))
 if state.get("window")!=WIN:
  os.replace(STATE,STATE+f".{state.get('window','old')}.bak"); state={}
state.setdefault("window",WIN); state.setdefault("pairs",{})
def save():
 t=STATE+".tmp"; json.dump(state,open(t,"w"),indent=1); os.replace(t,STATE)
def arm_env(arm):
 e=os.environ.copy()
 for k in NORM: e.pop(k,None)
 e.update({"IRIS_DFLASH":"1","IRIS_DFLASH_SPEC":"1","IRIS_D3_PERF_ASSERT":"1","IRIS_DFLASH_SPEC_NMAX":"4","IRIS_DFLASH_STAGED_VERIFY":"1" if arm=="A" else "0"})
 return e
def spec_stats(s):
 m=re.search(r"SPEC_STATS cycles=(\d+) drafted=(\d+) accepted_drafts=(\d+) tau=([0-9.]+).*?hist=([0-9,]+)",s)
 return m.groups() if m else None
def run_one(arm,tokstr,gen):
 cmd=["./build/iris-run","--model","models/iris/nemotron-q4.iris","--tokens",tokstr,"--gen",str(gen),"--ignore-eos","1"]
 r=subprocess.run(cmd,capture_output=True,text=True,env=arm_env(arm),timeout=300)
 if r.returncode!=0: print("PERF_RUN_FAIL",arm,r.stderr[-500:],flush=True); raise SystemExit(1)
 m=re.search(r"generated (\d+) tokens in ([0-9.]+)s",r.stdout)
 if not m: print("PERF_PARSE_FAIL",arm,flush=True); raise SystemExit(1)
 toks=r.stdout.strip().split(":",1)[-1].strip(); st=spec_stats(r.stderr)
 if st is None: print("PERF_SPEC_STATS_MISSING",arm,flush=True); raise SystemExit(1)
 return float(m.group(2)),toks,st
def key(cfg,pair,conf): return f"{'conf:' if conf else ''}{cfg}:{pair}"
def run_config(cfg,tokstr,gen,conf):
 for i in range(8):
  k=key(cfg,i,conf)
  if k in state["pairs"]: continue
  order="AB" if i%2==0 else "BA"; rec={"cfg":cfg,"pair":i,"order":order,"conf":conf,"win":WIN}
  for arm in order:
   if cfg=="chat64":
    t,toks,st=run_one(arm,tokstr,gen); rec[f"t{arm}"]=t; rec[f"tok{arm}"]=toks; rec[f"st{arm}"]=st
   else:
    ts=[]; oks=[]; sts=[]
    for pi,pt in enumerate(p128):
     t,toks,st=run_one(arm,pt,gen); ts.append(t); oks.append(toks); sts.append(st); rec[f"p{pi}_t{arm}"]=t
    rec[f"t{arm}"]=sum(ts); rec[f"tok{arm}"]=oks; rec[f"st{arm}"]=sts
  if rec["tokA"]!=rec["tokB"] or rec["stA"]!=rec["stB"]:
   print(f"PERF_IDENTITY_FAIL {cfg} pair={i} tok_eq={rec['tokA']==rec['tokB']} stats_eq={rec['stA']==rec['stB']}",flush=True); raise SystemExit(1)
  if cfg=="chat64":
   rec["ratio"]=rec["tB"]/rec["tA"] # batch_time / staged_time >1 staged faster
   print(f"STAGED_PAIR {cfg} conf={int(conf)} pair={i} order={order} tA_staged={rec['tA']:.3f} tB_batch={rec['tB']:.3f} ratio={rec['ratio']:.3f} tok_eq=1 stats_eq=1",flush=True)
  else:
   rs=[rec[f"p{pi}_tB"]/rec[f"p{pi}_tA"] for pi in range(5)]
   rec["ratios"]=rs
   print(f"STAGED_PAIR {cfg} conf={int(conf)} pair={i} order={order} suite_tA_staged={rec['tA']:.3f} suite_tB_batch={rec['tB']:.3f} ratios="+",".join(f"{x:.3f}" for x in rs),flush=True)
  state["pairs"][k]=rec; save()
def metrics(conf):
 res={}
 for cfg in ["chat64","p128"]:
  recs=[r for k,r in state["pairs"].items() if r["cfg"]==cfg and r.get("conf",False)==conf and r.get("win")==WIN]
  if not recs: continue
  if cfg=="chat64":
   rs=[r["ratio"] for r in recs]
   res[cfg]={"n":len(rs),"median":statistics.median(rs),"worst":min(rs),"pass":len(rs)==8 and statistics.median(rs)>1.00}
  else:
   per=[[r["ratios"][pi] for r in recs] for pi in range(5)]
   allr=[x for row in per for x in row]; pmed=[statistics.median(row) for row in per]
   res[cfg]={"n":len(allr),"median":statistics.median(allr),"worst":min(allr),"prompt_med":pmed,"pass":len(recs)==8 and statistics.median(allr)>1.00 and min(pmed)>=0.98}
 return res
if SMOKE:
 run_config("chat64",chat,64,False); m=metrics(False); print("STAGED_SMOKE_METRICS",json.dumps(m),flush=True); sys.exit(0 if m["chat64"]["n"]==1 else 1)
run_config("chat64",chat,64,False); run_config("p128",None,128,False)
m=metrics(False); print("STAGED_BASE_METRICS",json.dumps(m),flush=True)
ok=all(m.get(c,{}).get("pass",False) for c in ["chat64","p128"])
status="PASS" if ok else "FAIL"
if not ok:
 run_config("chat64",chat,64,True); run_config("p128",None,128,True)
 mc=metrics(True); print("STAGED_CONF_METRICS",json.dumps(mc),flush=True)
 if all(mc.get(c,{}).get("pass",False) for c in ["chat64","p128"]): status="PASS_NOT_REPRODUCED"
 else: status="CONFIRMED_FAIL"
json.dump({"window":WIN,"status":status,"base":m,"confirmation":metrics(True) if status!="PASS" else None},open(OUT,"w"),indent=1)
print("D3_PERF_STAGED_STATUS",status,flush=True)
sys.exit(0 if status=="PASS" else 1)
