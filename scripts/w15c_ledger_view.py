#!/usr/bin/env python3
"""Wave15-C report data prep: variant table (size, bpw, t/s, KL), WERR shares, KV math."""
import json, os

ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ws)

# --- tensor ledger: shapes -> total params ---
led = json.load(open('logs_kl/ledgers.json'))
print('ledger type', type(led).__name__, len(led) if isinstance(led, (list, dict)) else '')
sample = led if isinstance(led, list) else list(led.items())[:3]
print(json.dumps(sample)[:600])
