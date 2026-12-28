#!/usr/bin/env python3
"""Offline regrade of logs_eval2/*/tasks_v2.json with the fixed classify/math extraction."""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w15c_serve_client2 import grade  # noqa: E402

ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ws)
summary = {}
for tag in ("q4", "q4-out1", "q4bal", "q4emb", "q8"):
    p = f"logs_eval2/{tag}/tasks_v2.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    g = {}
    for name, row in d.items():
        if not isinstance(row, dict) or row.get("error") or "content" not in row:
            continue
        g[name] = grade(name, row)
    cls = [g.get(n, {}).get("pass") for n in ("classify1", "classify2", "classify3")]
    summary[tag] = {
        "toolcall_called": g.get("toolcall", {}).get("called"),
        "classify_pass": sum(1 for x in cls if x), "classify_n": len(cls),
        "spanish_hits": g.get("spanish", {}).get("n_hits"),
        "spanish_pass": g.get("spanish", {}).get("pass"),
        "math_answer": g.get("math", {}).get("answer"),
        "math_pass": g.get("math", {}).get("pass"),
        "grades": {k: v for k, v in g.items()},
    }
json.dump(summary, open("logs_eval2/regrade_summary.json", "w"), indent=1)
for tag, s in summary.items():
    print(tag, "toolcall:", s["toolcall_called"], "| classify:", s["classify_pass"], "/", s["classify_n"],
          "| spanish:", s["spanish_hits"], s["spanish_pass"], "| math:", s["math_answer"], s["math_pass"])
