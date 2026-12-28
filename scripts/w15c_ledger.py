#!/usr/bin/env python3
import sys, struct, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs/phaseq"))
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from outlier_eval import IrisFile

MODELS = "models/iris/"
variants = ["nemotron-q4.iris","nemotron-q4bal.iris","nemotron-q4emb.iris","nemotron-q4-out1.iris","nemotron-q8.iris"]
led = {}
for v in variants:
    iris = IrisFile(MODELS + v)
    rows = [(e["name"], e["dtype"], e["dims"], e["nbytes"]) for e in iris.entries]
    led[v] = rows
    print(f"== {v}: {len(rows)} entries, header={iris.header_bytes}")
    print("cfg:", iris.cfg[:300])
    for r in rows[:8]:
        print("  ", r)
    # dtype histogram
    from collections import Counter
    c = Counter(d for _,d,_,_ in rows)
    print("dtype hist:", dict(c))
    # names of q8 tensors (dtype==1?) - show which role names are q8
    dts = set(d for _,d,_,_ in rows)
print(json.dumps({v: [r[0] for r in led[v] if r[1] != 2] for v in variants}, indent=0)[:2000])
with open(os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".worktrees/t_d7b59065/logs_kl/ledgers.json"),"w") as f:
    json.dump(led, f)
