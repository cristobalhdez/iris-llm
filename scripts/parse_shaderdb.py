#!/usr/bin/env python3
import re, sys, os
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv)!=2:
 print("usage: parse_shaderdb.py <log>"); sys.exit(2)
p=sys.argv[1]
if not os.path.isabs(p): p=os.path.join(root,p)
if not os.path.exists(p): print("PARSE_FAIL missing",p); sys.exit(1)
txt=open(p,errors="replace").read()
if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in txt:
 print("PARSE_FAIL RADV PHOENIX not selected"); sys.exit(1)
lines=txt.splitlines(); idx=[i for i,l in enumerate(lines) if l.strip()=="Compute Shader:"]
if not idx: print("PARSE_FAIL no Compute Shader sections"); sys.exit(1)
sections=[]
for k,i in enumerate(idx):
 blk=lines[i:i+55]
 def g(pat):
  for l in blk:
   m=re.match(pat,l)
   if m: return int(m.group(1))
  return None
 d={"idx":k,"vgpr":g(r"VGPRs: (\d+)"),"spill_vgpr":g(r"Spilled VGPRs: (\d+)"),"spill_sgpr":g(r"Spilled SGPRs: (\d+)"),"lds":g(r"LDS size: (\d+)"),"scratch":g(r"Scratch size: (\d+)"),"code":g(r"Code size: (\d+)"),"inst":g(r"Instructions: (\d+)"),"subgroups":g(r"Subgroups per SIMD: (\d+)")}
 if any(v is None for v in d.values()): print("PARSE_FAIL incomplete fields section",k,d); sys.exit(1)
 sections.append(d)
bm=[d for d in sections if d["lds"]==19456]
if len(bm)!=1:
 print("PARSE_FAIL expected unique LDS=19456 matmul_q4_wmma64, found",len(bm),[ (d["idx"],d["lds"]) for d in sections]); sys.exit(1)
d=bm[0]
print(f"PIPE_STAT matmul_q4_wmma64 vgpr={d['vgpr']} spill_vgpr={d['spill_vgpr']} spill_sgpr={d['spill_sgpr']} lds={d['lds']} scratch={d['scratch']} code={d['code']} inst={d['inst']} subgroups={d['subgroups']} sections={len(sections)}")
if d["spill_vgpr"] != 0 or d["spill_sgpr"] != 0:
 print("PARSE_ABORT spills nonzero", file=sys.stderr); sys.exit(1)
if d["lds"] != 19456:
 print("PARSE_ABORT LDS changed from single-buffer 19456", file=sys.stderr); sys.exit(1)
if d["subgroups"] < 5:
 print(f"PARSE_ABORT occupancy collapse subgroups={d['subgroups']} < 5 (baseline 6)", file=sys.stderr); sys.exit(1)
