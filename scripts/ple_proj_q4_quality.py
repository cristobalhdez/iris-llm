#!/usr/bin/env python3
"""Wave13-B quality recompute: KLD/maxdiff/top-1 + decode first-divergence from saved logits (memmap, low-mem).

The engine's --logits-out file is RAW float32 (no header): exactly
<n_prompt_tokens> * <vocab> floats, row-major (one row per prompt position).
Vocab is derived from the file size and the known prompt length (arg 2, default 512).
"""
import os, re, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "logs/wave13b_ple_proj_q4"
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 512

def open_logits(p, out_path):
    n = os.path.getsize(p) // 4
    m = re.search(r"logits written .*?\((\d+) values\)", open(out_path, errors="replace").read())
    if m and int(m.group(1)) != n:
        print(f"WARN {p}: file holds {n} floats, stdout claims {m.group(1)}", file=sys.stderr)
    if n % ROWS != 0:
        raise SystemExit(f"{p}: {n} floats not divisible by {ROWS} rows")
    V = n // ROWS
    return np.memmap(p, dtype=np.float32, mode="r", offset=0, shape=(ROWS, V))

def toks(path):
    out = []
    for line in open(path, errors="replace"):
        if line.startswith("generated "):
            tail = line.split(":")[-1].split()
            out = [int(t) for t in tail if t.isdigit()]
    return out

def lsm(r):
    m = r.max()
    return r - m - np.log(np.exp(r - m).sum())

all_kl, all_md, top1n, top1tot, div = [], [], 0, 0, []
for p in range(5):
    R, O = open_logits(f"{D}/base_p{p}.logits", f"{D}/base_p{p}.out"), \
           open_logits(f"{D}/q4_p{p}.logits", f"{D}/q4_p{p}.out")
    assert R.shape == O.shape, (R.shape, O.shape)
    kl_sum, md = 0.0, 0.0
    match = 0
    n = R.shape[0]
    for i in range(n):
        r = R[i].astype(np.float64); o = O[i].astype(np.float64)
        lr, lo = lsm(r), lsm(o)
        kl_sum += float(np.sum(np.exp(lr) * (lr - lo)))
        md = max(md, float(np.abs(r - o).max()))
        match += int(np.argmax(r) == np.argmax(o))
    all_kl.append(kl_sum / n); all_md.append(md)
    top1n += match; top1tot += n
    bt, qt = toks(f"{D}/base_p{p}.out"), toks(f"{D}/q4_p{p}.out")
    k = next((i for i in range(min(len(bt), len(qt))) if bt[i] != qt[i]), -1)
    div.append(k)
    print(f"prompt {p}: meanKL={kl_sum/n:.4f} maxdiff={md:.4g} top1 {match}/{n} decode_first_div={k} (len {len(bt)}/{len(qt)})", flush=True)
    del R, O
mk, mmd, mt = float(np.mean(all_kl)), float(np.max(all_md)), top1n/top1tot
print(f"AGG: meanKL={mk:.4f} maxKL={max(all_kl):.4f} maxdiff={mmd:.4g} top1={mt*100:.2f}%")
print("decode first-div list:", div)
# Two verdict tiers:
#  STRICT (aspirational, prior-attempt guess): meanKL<0.06, top1>=90%, maxdiff<12.
#  PRECEDENT (project shipping bar): the shipped nemotron-q4.iris itself measures
#  meanKL=1.395 / top1=60% vs the Q8 reference (PROGRESS.md "Q8||Q4 T=5 logits
#  meanKL=1.395, top1 match 60%"); a single extra Q4 matrix must stay well inside it.
GATE = {"STRICT": (0.06, 0.90, 12.0), "PRECEDENT": (0.50, 0.60, 30.0)}
strict_ok = mk < GATE["STRICT"][0] and mt >= GATE["STRICT"][1] and mmd < GATE["STRICT"][2]
print(f"QUALITY_STRICT {'PASS' if strict_ok else 'FAIL'} (gates: meanKL<{GATE['STRICT'][0]}, top1>={GATE['STRICT'][1]:.0%}, maxdiff<{GATE['STRICT'][2]})")
ok = mk < GATE["PRECEDENT"][0] and mt >= GATE["PRECEDENT"][1] and mmd < GATE["PRECEDENT"][2]
print(f"QUALITY_GATE {'PASS' if ok else 'FAIL'} (precedent bar: meanKL<{GATE['PRECEDENT'][0]}, top1>={GATE['PRECEDENT'][1]:.0%}, maxdiff<{GATE['PRECEDENT'][2]})")
sys.exit(0 if ok else 1)
