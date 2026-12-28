#!/usr/bin/env python3
import os
import json
cfg = json.load(open(os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models/src/nemotron-3.5-bolt-e4b-bf16/config.json")))
lc = cfg.get('text_config') or cfg.get('language_config') or cfg
lt = lc.get('layer_types')
n_layers = lc['num_hidden_layers']; n_kv = lc['num_key_value_heads']
n_kv_shared = lc.get('num_kv_shared_layers', 18)
first_shared = n_layers - n_kv_shared
D_map = {'full_attention': lc['global_head_dim'], 'sliding_attention': lc['head_dim']}
kv_tok = 0; full_in_first = 0
for i in range(first_shared):
    d = D_map[lt[i]]
    kv_tok += n_kv * d * 2 * 2  # K+V, f16
    if lt[i] == 'full_attention': full_in_first += 1
print(f"first_shared={first_shared} full_in_first={full_in_first} sliding_in_first={first_shared-full_in_first}")
print(f"kv bytes/token = {kv_tok} ({kv_tok/1024:.1f} KiB)")
for ms in (8192, 16384, 32768):
    print(f"MAX_SEQ={ms}: KV arenas (kv_slots=1) = {kv_tok*ms/2**30:.2f} GiB")
# fa2 scores scratch (per token row): n_heads * MAX_SEQ * 4
for ms in (8192, 16384, 32768):
    print(f"MAX_SEQ={ms}: b_fa2_scores one-token-row = {lc['num_attention_heads']*ms*4/2**20:.1f} MiB; Tt=64 rows = {lc['num_attention_heads']*ms*4*64/2**30:.2f} GiB")
