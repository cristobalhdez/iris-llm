#!/usr/bin/env python3
import os, re, sys, json, time, fcntl, statistics, subprocess, pathlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
NORM=["IRIS_NO_Q4_TILED","IRIS_NO_Q4_WMMA","IRIS_NO_Q4_BM64","IRIS_NO_Q4_SIDE","IRIS_NO_FUSE_ATTN_MLP","IRIS_NO_Q4_TBATCH","IRIS_NO_Q8_TBATCH","IRIS_NO_WMMA","IRIS_NO_VERIFY_DECODE_ATTN","IRIS_NO_DFLASH_BLOCK","IRIS_NO_DFLASH_SPEC","IRIS_DFLASH","IRIS_DFLASH_SPEC","IRIS_DFLASH_PMIN","IRIS_DFLASH_SPEC_NMAX","IRIS_SPEC_FORCE_ROUNDS","IRIS_DFLASH_STAGED_VERIFY","IRIS_DFLASH_STAGED_AUTO","IRIS_DFLASH_SPEC_TRACE","IRIS_D3_PREGATE_DIR","IRIS_D3_DUMP_KV","IRIS_D3_MULTI_FILE","IRIS_D3_MULTI_GEN","IRIS_REF_ATTN","IRIS_REF_DECODE_ATTN","IRIS_PROFILE","IRIS_DUMP_DECODE_LOGITS","IRIS_USE_Q4_TBATCH","IRIS_USE_WMMA16_PREFETCH","IRIS_USE_WMMA16_BN128","IRIS_TILED_Q4_FORCE_BASE","IRIS_TILED_Q4_FORCE_PF","IRIS_TILED_Q4_FORCE_FALLBACK","IRIS_USE_Q4_TILED","IRIS_Q4_GENERIC_TILED","IRIS_D3_PERF_ASSERT","IRIS_NO_Q4_WMMA64"]
WIN=os.environ.get("IRIS_PERF_WINDOW",time.strftime("win%Y%m%d-%H%M%S"))
STATE=os.environ.get("IRIS_PERF_STATE","logs/d3_perf_ab_state.json")
OUT=os.environ.get("IRIS_PERF_OUT","logs/d3_perf_ab_results.json")
chat=open("logs/d3_chat64_tokens.txt").read().strip()
p128=[l.strip() for l in open("logs/d3_multi5_tokens.txt") if l.strip()]
P128_LENS=[len(x.split(",")) for x in p128]
if P128_LENS != [54,52,50,129,100]: raise SystemExit(f"PERF_FIXTURE_FAIL p128 lengths {P128_LENS}")
BINS={"A":("./build/iris-run","build/shaders"),"B":("./build/iris-run_rev1422","build/shaders_rev1422")}
for b,s in BINS.values():
 if not os.path.exists(b): raise SystemExit(f"PERF_BIN_MISSING {b}")
 if not os.path.isdir(s): raise SystemExit(f"PERF_SHADER_DIR_MISSING {s}")
# --- lock + concurrency preflight ---
lockfd=os.open("logs/d3_gate.lock", os.O_CREAT|os.O_RDWR, 0o644)
try: fcntl.flock(lockfd, fcntl.LOCK_EX|fcntl.LOCK_NB)
except OSError: print("PERF_LOCK_BUSY logs/d3_gate.lock",flush=True); sys.exit(3)
def proc_cmd(pid):
 try: return open(f"/proc/{pid}/cmdline","rb").read().replace(b"\0",b" ").decode(errors="replace")
 except: return ""
def proc_ppid(pid):
 try:
  st=open(f"/proc/{pid}/stat").read(); return int(st[st.rfind(")")+2:].split()[1])
 except: return 0
def is_tree_member(pid, me):
 tree=set([me]); p=me
 for _ in range(16):
  p=proc_ppid(p)
  if p<=1: break
  tree.add(p)
 # descendants
 changed=True
 while changed:
  changed=False
  for d in pathlib.Path("/proc").iterdir():
   if d.name.isdigit():
    q=int(d.name)
    if q not in tree and proc_ppid(q) in tree:
     tree.add(q); changed=True
 return pid in tree
me=os.getpid()
pats=("iris-run","iris-bench","d3_gate_","d3_perf_")
for d in pathlib.Path("/proc").iterdir():
 if not d.name.isdigit(): continue
 q=int(d.name)
 if is_tree_member(q,me): continue
 cmd=proc_cmd(q)
 if any(p in cmd for p in pats):
  print(f"PERF_PREFLIGHT_BUSY pid={q} cmd={cmd[:160]}",flush=True); sys.exit(4)
state={}
if os.path.exists(STATE):
 state=json.load(open(STATE))
 if state.get("window")!=WIN:
  arch=STATE+f".{state.get('window','old')}.bak"; os.replace(STATE,arch); state={}
state.setdefault("window",WIN); state.setdefault("pairs",{}); state.setdefault("warmups",{})
def save():
 t=STATE+".tmp"; json.dump(state,open(t,"w"),indent=1); os.replace(t,STATE)
def arm_env(arm):
 e=os.environ.copy()
 for k in NORM: e.pop(k,None)
 return e
def run_one(arm,tokstr):
 b,s=BINS[arm]
 cmd=[b,"--shaders",s,"--model","models/iris/nemotron-q4.iris","--tokens",tokstr,"--gen","1","--ignore-eos","1"]
 r=subprocess.run(cmd,capture_output=True,text=True,env=arm_env(arm),timeout=300)
 if r.returncode!=0: raise RuntimeError(r.stderr[-800:])
 m=re.search(r"generated (\d+) tokens in ([0-9.]+)s",r.stdout); toks=r.stdout.strip().split(":",1)[-1].strip()
 if not m: print("PERF_PARSE_FAIL stdout_tail="+r.stdout[-200:],flush=True); sys.exit(1)
 c=re.search(r"q4 counters .*tiled_bm64=(\d+) rowmajor_bm64=(\d+) counters_version=(\d+)",r.stderr)
 b128=re.search(r"q4 counters .*tiled_bm128=(\d+)",r.stderr); r128=re.search(r"q4 counters .*rowmajor_bm128=(\d+)",r.stderr)
 ct={"bm64_t":int(c.group(1)),"bm64_r":int(c.group(2)),"ver":int(c.group(3)),"bm128_t":int(b128.group(1)),"bm128_r":int(r128.group(1))} if c and b128 and r128 else None
 return float(m.group(2)), toks, ct
# P1: drift-retry must use a fresh window compared with failed results window.
if os.environ.get("IRIS_PERF_DRIFT_RETRY") and os.path.exists(OUT):
 try:
  prev=json.load(open(OUT)).get("window")
  if prev and prev==WIN:
   print(f"PERF_DRIFT_RETRY_NOT_FRESH prev={prev} win={WIN}",flush=True); sys.exit(5)
 except Exception as e:
  print(f"PERF_DRIFT_RETRY_FRESHNESS_FAIL {e}",flush=True); sys.exit(5)
def key(cfg,pair,conf): return f"{'conf:' if conf else ''}{cfg}:{pair}"
def assert_counters(cfg,ca,cb,where):
 if any(x is None for x in ca+cb): print("PERF_COUNTER_MISSING",where,flush=True); raise SystemExit(1)
 if not all(x["ver"]==2 for x in ca+cb): print("PERF_VERSION_FAIL",where,flush=True); raise SystemExit(1)
 if cfg=="chat64":
  okA=all(x["bm64_t"]>0 and x["bm64_r"]>0 and x["bm128_t"]==0 and x["bm128_r"]==0 for x in ca)
  okB=all(x["bm64_t"]>0 and x["bm64_r"]>0 and x["bm128_t"]==0 and x["bm128_r"]==0 for x in cb)
 else:
  okA=True; okB=True
  for j,L in enumerate(P128_LENS):
   a=ca[j]; b=cb[j]
   if L<=64:
    okA=okA and (a["bm64_t"]>0 and a["bm64_r"]>0 and a["bm128_t"]==0 and a["bm128_r"]==0)
    okB=okB and (b["bm64_t"]>0 and b["bm64_r"]>0 and b["bm128_t"]==0 and b["bm128_r"]==0)
   else:
    okA=okA and (a["bm64_t"]==0 and a["bm64_r"]==0 and a["bm128_t"]>0 and a["bm128_r"]>0)
    okB=okB and (b["bm64_t"]==0 and b["bm64_r"]==0 and b["bm128_t"]>0 and b["bm128_r"]>0)
   if a!=b: print(f"PERF_COUNTER_ARM_MISMATCH {where} j={j} L={L} A={a} B={b}",flush=True); raise SystemExit(1)
 if not (okA and okB): print("PERF_COUNTER_FAIL",where,"A",ca,"B",cb,flush=True); raise SystemExit(1)
# warmups one per arm before pair0
for arm in ["A","B"]:
 if arm not in state["warmups"]:
  t,toks,ct=run_one(arm,chat)
  state["warmups"][arm]={"t":t,"toks":toks,"ct":ct}; save()
  print(f"PERF_WARMUP {arm} t={t:.3f}s bin={BINS[arm][0]} shaders={BINS[arm][1]}",flush=True)
def run_config(cfg,conf):
 for i in range(8):
  k=key(cfg,i,conf)
  if k in state["pairs"]: continue
  order="AB" if i%2==0 else "BA"; rec={"cfg":cfg,"pair":i,"order":order,"conf":conf,"win":WIN,"arms":{a:{"bin":BINS[a][0],"shaders":BINS[a][1]} for a in BINS}}
  for arm in order:
   if cfg=="chat64":
    t,toks,ct=run_one(arm,chat); rec[f"t{arm}"]=t; rec[f"tok{arm}"]=toks; rec[f"ct{arm}"]=ct
   else:
    ts=[]; oks=[]; cts=[]
    for pt in p128:
     t,toks,ct=run_one(arm,pt); ts.append(t); oks.append(toks); cts.append(ct)
    rec[f"t{arm}"]=sum(ts); rec[f"nt{arm}"]=ts; rec[f"tok{arm}"]=oks; rec[f"ct{arm}"]=cts
  if rec["tokA"]!=rec["tokB"]: print(f"PERF_IDENTITY_FAIL {cfg} pair={i}",flush=True); raise SystemExit(1)
  assert_counters(cfg,[rec["ctA"]] if cfg=="chat64" else rec["ctA"],[rec["ctB"]] if cfg=="chat64" else rec["ctB"],f"{cfg}:{i}")
  if cfg=="p128":
   rec["pratio"]=[rec["ntB"][j]/rec["ntA"][j] for j in range(5)]
  rec["ratio"]=rec["tB"]/rec["tA"]  # old/new; >1 means new faster
  print(f"BM64_AB {cfg} conf={int(conf)} pair={i} order={order} tA={rec['tA']:.3f} tB={rec['tB']:.3f} ratio={rec['ratio']:.3f} tok_eq=1" + (f" pratio={[round(x,3) for x in rec['pratio']]}" if cfg=="p128" else ""),flush=True)
  state["pairs"][k]=rec; save()
def metrics(conf):
 res={}
 for cfg in ["chat64","p128"]:
  recs=[r for k,r in state["pairs"].items() if r["cfg"]==cfg and r["conf"]==conf and r.get("win")==WIN]
  if not recs: continue
  res[cfg]={"n":len(recs),"median":statistics.median([r["ratio"] for r in recs]),"min":min(r["ratio"] for r in recs)}
 if res.get("p128",{}).get("n")==8:
  p128recs=[r for k,r in state["pairs"].items() if r["cfg"]=="p128" and r["conf"]==conf and r.get("win")==WIN]
  drift={}
  for j in [3,4]:
   rs=[r["pratio"][j] for r in p128recs]
   drift[str(j)]={"n":len(rs),"median":statistics.median(rs),"all":rs}
  res["drift"]=drift
 return res
def perf_ok(m):
 return m.get("chat64",{}).get("n")==8 and m["chat64"]["median"]>1.00 and m.get("p128",{}).get("n")==8 and m["p128"]["median"]>=1.00
def drift_ok(m):
 d=m.get("drift",{})
 return all(k in d and d[k]["n"]==8 and abs(d[k]["median"]-1.0)<=0.03 for k in ["3","4"])
run_config("chat64",False); run_config("p128",False)
m=metrics(False); print("BM64_AB_BASE_METRICS",json.dumps(m),flush=True)
if not drift_ok(m):
 status="DRIFT_RETRY_REQUIRED" if not os.environ.get("IRIS_PERF_DRIFT_RETRY") else "CONFIRMED_FAIL"
elif perf_ok(m): status="PASS"
else:
 run_config("chat64",True); run_config("p128",True)
 mc=metrics(True); print("BM64_AB_CONF_METRICS",json.dumps(mc),flush=True)
 if not drift_ok(mc): status="CONFIRMED_FAIL"
 elif perf_ok(mc): status="PASS_NOT_REPRODUCED"
 else: status="CONFIRMED_FAIL"
json.dump({"window":WIN,"status":status,"base":m,"confirmation":metrics(True) if status in ("PASS_NOT_REPRODUCED","CONFIRMED_FAIL") else None,"arms":BINS},open(OUT,"w"),indent=1)
print("D3_PERF_AB_STATUS",status,flush=True)
sys.exit(0 if status=="PASS" else (2 if status=="DRIFT_RETRY_REQUIRED" else 1))
