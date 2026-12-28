#!/usr/bin/env python3
"""Summarize tensor_werr_summary.json: top-KL / top-WERR tensors per variant."""
import json, os, sys

ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ws)
d = json.load(open('logs_kl/tensor_werr_summary.json'))
print('type:', type(d).__name__)
if isinstance(d, dict):
    for k in list(d)[:8]:
        v = d[k]
        print('KEY', k, type(v).__name__, (len(v) if isinstance(v, (list, dict)) else v))
else:
    print('len', len(d))
    print(json.dumps(d[0])[:800])
