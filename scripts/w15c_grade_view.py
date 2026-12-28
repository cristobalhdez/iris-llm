#!/usr/bin/env python3
import os
import json
WS = os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".worktrees/t_d7b59065/logs_eval")
g = json.load(open(f"{WS}/graded.json"))
for tag in ("q8", "q4emb", "q4bal"):
    r = g[tag]
    print("==", tag, r["tps_range"])
    print(" toolcall:", json.dumps(r["toolcall"]))
    print(" cls:", r["classify_pass"], {k: v["got"] for k, v in r["classify"].items()},
          [v["head"][:60] for v in r["classify"].values()])
    print(" spanish:", r["spanish"]["n_hits"], r["spanish"]["text"][:120])
    print(" math:", r["math"]["answer"], r["math"]["text_tail"][-120:])
