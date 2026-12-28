#!/usr/bin/env python3
"""Compute per-variant param totals, bytes, bpw, and PLE-embed share from ledgers.json."""
import json, os

ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ws)
led = json.load(open('logs_kl/ledgers.json'))
out = {}
for variant, tensors in led.items():
    def _numel(t):
        p = 1
        for d in t[2]:
            p *= d
        return p

    numel = sum(_numel(t) for t in tensors)
    nbytes = sum(t[3] for t in tensors)
    fam = {}
    for t in tensors:
        n = t[0]
        if 'embed_tokens_per_layer' in n: k = 'ple_embed'
        elif n.endswith('embed_tokens.weight'): k = 'embed'
        elif 'per_layer_projection' in n: k = 'ple_proj'
        elif 'attn.q_proj' in n: k = 'attn_q'
        elif 'attn.k_proj' in n: k = 'attn_k'
        elif 'attn.v_proj' in n: k = 'attn_v'
        elif 'attn.o_proj' in n: k = 'attn_output'
        elif 'down_proj' in n: k = 'ffn_down'
        elif 'gate_proj' in n: k = 'ffn_gate'
        elif 'up_proj' in n: k = 'ffn_up'
        elif 'layernorm' in n or 'norm' in n: k = 'norm'
        elif 'lm_head' in n: k = 'lm_head'
        else: k = 'other'
        e = _numel(t)
        fam[k] = [fam.get(k, [0, 0, 0])[0] + 1, fam.get(k, [0, 0, 0])[1] + t[3], fam.get(k, [0, 0, 0])[2] + e]
    out[variant] = {
        'n_tensors': len(tensors),
        'numel_M': round(numel / 1e6, 1),
        'nbytes_GB': round(nbytes / 1e9, 3),
        'bpw': round(8 * nbytes / numel, 2),
        'family': {k: {'n': v[0], 'GB': round(v[1] / 1e9, 3), 'share_pct': round(100 * v[1] / nbytes, 1)}
                   for k, v in sorted(fam.items(), key=lambda kv: -kv[1][1])},
    }
json.dump(out, open('logs_kl/variant_table.json', 'w'), indent=1)
for v, d in out.items():
    print(v, d['n_tensors'], 'tensors', d['numel_M'], 'M params', d['nbytes_GB'], 'GB', d['bpw'], 'bpw')
    for k, f in list(d['family'].items())[:6]:
        print('   ', k, f)
