#!/usr/bin/env python3
"""Print per-family GB for each variant (for the mixed-precision recipe math)."""
import json, os

ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ws)
t = json.load(open('logs_kl/variant_table.json'))
fams = ['ple_embed', 'ple_proj', 'embed', 'attn_q', 'attn_k', 'attn_v', 'attn_output',
        'ffn_gate', 'ffn_up', 'ffn_down', 'norm', 'lm_head', 'other']
hdr = 'family'.ljust(12) + ''.join(v.replace('nemotron-', '').ljust(10) for v in t)
print(hdr)
for f in fams:
    row = f.ljust(12)
    for v in t:
        d = t[v]['family'].get(f)
        row += (f"{d['GB']:.3f}" if d else '-').ljust(10)
    print(row)
