#!/usr/bin/env python3
"""Print top-30 tensors by WERR plus by_layer/by_role/firstlast summaries."""
import json, os

ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ws)
d = json.load(open('logs_kl/tensor_werr_summary.json'))
print('== top30 ==')
for e in d['top30']:
    print(json.dumps(e))
print('== firstlast ==')
print(json.dumps(d['firstlast'], indent=1))
print('== by_short ==')
for k, v in d['by_short'].items():
    print(k, json.dumps(v)[:300])
print('== by_role keys ==')
for k, v in list(d['by_role'].items())[:12]:
    print(k, json.dumps(v)[:300])
