#!/usr/bin/env python3
import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
TAGS={"base":("q4_r1","nemotron-q4.iris"),"side":("side_r1","nemotron-q4-out1.iris"),"q8":("q8_r1","nemotron-q8.iris")}
TS=[17,33,64]
def cmp_logits(a,b):
 if not(os.path.exists(a) and os.path.exists(b)):
  print(f"MISSING {a} or {b}"); return False
 if os.path.getsize(a)==0 or os.path.getsize(b)==0:
  print(f"EMPTY {a} or {b}"); return False
 x=np.fromfile(a,dtype=np.float32).view(np.uint32); y=np.fromfile(b,dtype=np.float32).view(np.uint32)
 if x.shape!=y.shape or not np.array_equal(x,y):
  md=float(np.abs(np.fromfile(a,dtype=np.float32)-np.fromfile(b,dtype=np.float32)).max()) if x.size==y.size else -1
  print(f"MISMATCH {a} vs {b} maxdiff={md}"); return False
 return True
def cmp_kv(d1,d2,tag):
 bad=0; missing=0
 for kind in ["batch","seq"]:
  da=f"{d1}/{kind}_{tag}"; db=f"{d2}/{kind}_{tag}"
  if not (os.path.isdir(da) and os.path.isdir(db)):
   print(f"KV_DIR_MISSING {da} or {db}"); missing+=1; continue
  fa=sorted(os.listdir(da)); fb=sorted(os.listdir(db))
  if len(fa)<48: print(f"KV_TOO_FEW {da} n={len(fa)}"); missing+=1; continue
  if fa!=fb:
   print(f"KV_FILESET_MISMATCH {da} vs {db}: {set(fa)^set(fb)}"); missing+=1; continue
  for name in fa:
   a=os.path.join(da,name); b=os.path.join(db,name)
   x=np.fromfile(a,dtype=np.uint16); y=np.fromfile(b,dtype=np.uint16)
   if x.shape!=y.shape: bad+=1; continue
   bad+=int((x!=y).sum())
 return bad,missing
ok=True
for tag,(base,m) in TAGS.items():
 nd=f"logs/prefill_bm64new_{tag}"; bd=f"logs/prefill_baseline/{base}"
 errp=nd+".stderr"
 if os.path.exists(errp):
  errtxt=open(errp,errors="replace").read()
  if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in errtxt:
   print(f"RADV_DEVICE_FAIL {tag} {errp}"); ok=False; continue
 else:
  print(f"MISSING_CAPTURE_STDERR {errp}"); ok=False; continue
 for T in TS:
  gl=cmp_logits(f"{bd}/batch_{T}.logits",f"{nd}/batch_{T}.logits")
  gl2=cmp_logits(f"{bd}/seq_{T}.logits",f"{nd}/seq_{T}.logits")
  bad,miss=cmp_kv(bd,nd,T)
  good=gl and gl2 and bad==0 and miss==0; ok=ok and good
  print(f"PREFILL_BITEXACT {tag} T={T} logits_eq={gl and gl2} kvbit={bad} miss={miss} {'PASS' if good else 'FAIL'}")
print("PREFILL_BITEXACT_SUMMARY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
