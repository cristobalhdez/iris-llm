#!/usr/bin/env python3
import os
import json
s = json.load(open(os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".worktrees/t_d7b59065/logs_kl/tensor_werr_summary.json")))
print("== by_role ==")
for k, v in sorted(s['by_role'].items(), key=lambda kv: -kv[1]['q4']):
    print(f"{k:22s} n={v['n']:3d} q4={v['q4']:10.0f} q8={v['q8']:8.1f} bal={v['bal']:10.0f} out1={v['out1']:10.0f}")
print("== by_short ==")
for k, v in sorted(s['by_short'].items(), key=lambda kv: -kv[1]['q4']):
    print(f"{k:14s} n={v['n']:3d} q4={v['q4']:10.0f} q8={v['q8']:8.1f} bal={v['bal']:10.0f} out1={v['out1']:10.0f}")
print("== firstlast ==")
for k, v in s['firstlast'].items():
    print(f"{k:10s} n={v['n']:3d} q4={v['q4']:10.0f} q8={v['q8']:8.1f} bal={v['bal']:10.0f} out1={v['out1']:10.0f}")
print("== top15 by q4 werr ==")
for r in s['top30'][:15]:
    print(f"{r['name'][:62]:62s} q4={r['werr_q4']:9.0f} rel={r['werr_rel_q4']:.4f} bal={r['werr_bal']:9.0f} out1={r['werr_out1']:9.0f} q8={r['werr_q8']:7.1f}")
rows = json.load(open(os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".worktrees/t_d7b59065/logs_kl/tensor_werr.json")))
tot = {k: sum(x['werr_' + k] for x in rows) for k in ('q4', 'q8', 'bal', 'out1')}
print("totals:", {k: round(v, 0) for k, v in tot.items()})
# q4bal vs out1: which remaining error dominates each
bal_rest = sorted([r for r in rows], key=lambda r: -r['werr_bal'])[:10]
print("== top10 residual in q4bal ==")
for r in bal_rest:
    print(f"{r['name'][:62]:62s} bal={r['werr_bal']:9.0f} rel={r['werr_rel_bal']:.4f} role={r['role']} short={r['short']} L{r['layer']}")
out_rest = sorted([r for r in rows], key=lambda r: -r['werr_out1'])[:10]
print("== top10 residual in q4-out1 ==")
for r in out_rest:
    print(f"{r['name'][:62]:62s} out1={r['werr_out1']:9.0f} rel={r['werr_rel_out1']:.4f} role={r['role']} short={r['short']} L{r['layer']}")
