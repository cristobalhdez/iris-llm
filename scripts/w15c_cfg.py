#!/usr/bin/env python3
import os
import json
from collections import Counter
cfg = json.load(open(os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models/src/nemotron-3.5-bolt-e4b-bf16/config.json")))
lc = cfg.get('text_config') or cfg.get('language_config') or cfg
for k in ('num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim','global_head_dim','hidden_size','intermediate_size','sliding_window','vocab_size'):
    print(k, lc.get(k, cfg.get(k)))
attn = lc.get('layer_types') or []
print('layer_types hist', Counter(attn))
