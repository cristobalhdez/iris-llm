import subprocess,os,re,statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
chat=open("logs/d3_chat64_tokens.txt").read().strip()
def run(arm):
 e=os.environ.copy()
 for k in list(e):
  if k.startswith("IRIS_"): e.pop(k,None)
 model="models/iris/nemotron-q4.iris" if arm=="base" else "models/iris/nemotron-q4-out1.iris"
 if arm=="nofuse": e["IRIS_NO_FUSE_ATTN_MLP"]="1"
 r=subprocess.run(["./build/iris-run","--model",model,"--tokens",chat,"--gen","64","--ignore-eos","1"],capture_output=True,text=True,env=e,timeout=300)
 if r.returncode!=0: raise RuntimeError(r.stderr[-500:])
 m=re.search(r"generated (\d+) tokens in ([0-9.]+)s",r.stdout); return float(m.group(2)), r.stdout.strip().split(":",1)[1].strip()
res={a:[] for a in ["base","fused","nofuse"]}; toks={}
orders=[["base","fused","nofuse"],["nofuse","fused","base"],["base","nofuse","fused"],["fused","base","nofuse"]]
for i,order in enumerate(orders):
 for a in order:
  t,tk=run(a); res[a].append(t); toks.setdefault(a,set()).add(tk)
  print(f"SIDEFIX_PAIR {i} arm={a} t={t:.3f}s",flush=True)
for a in res: print(f"SIDEFIX_MED {a} med={statistics.median(res[a]):.3f}s all={res[a]} tok_unique={len(toks[a])}",flush=True)
b=statistics.median(res["base"]); f=statistics.median(res["fused"]); n=statistics.median(res["nofuse"])
print(f"SIDEFIX_RATIO fused/base={f/b:.3f} nofuse/base={n/b:.3f} nofuse/fused={n/f:.3f}",flush=True)
