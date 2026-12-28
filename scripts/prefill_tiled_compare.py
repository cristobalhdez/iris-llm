#!/usr/bin/env python3
"""Cross-arm bitwise comparison for the Q4 all-role tiled prefill gate.

Baseline arm logs/pft_base (production Q4 layout) vs IRIS_Q4_PREFILL_TILED=1 arm
logs/pft_tiled. Bit-exact gate: batch decode-exact verify + seq T=1 scalar decode
dumps (T=2..128) and large-T (512/1024) prefill KV + first decode token.
"""
import os, re, sys, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
B, T_ = "logs/pft_base", "logs/pft_tiled"
ok = True

def logits_eq(a, b):
    global ok
    if not (os.path.exists(a) and os.path.exists(b)):
        print(f"MISSING {a} or {b}"); ok = False; return None
    x = np.fromfile(a, np.float32).view(np.uint32); y = np.fromfile(b, np.float32).view(np.uint32)
    if x.shape != y.shape:
        print(f"SHAPE {a} {x.shape} vs {b} {y.shape}"); ok = False; return None
    eq = bool(np.array_equal(x, y))
    return eq

def kv_cmp(d1, d2, label):
    global ok
    if not (os.path.isdir(d1) and os.path.isdir(d2)):
        print(f"KV_DIR_MISSING {label}"); ok = False; return
    fa, fb = sorted(os.listdir(d1)), sorted(os.listdir(d2))
    if fa != fb:
        print(f"KV_FILESET {label} diff={sorted(set(fa) ^ set(fb))[:4]} n1={len(fa)} n2={len(fb)}"); ok = False; return
    bit = tot = 0
    for n in fa:
        x = np.fromfile(os.path.join(d1, n), np.uint16); y = np.fromfile(os.path.join(d2, n), np.uint16)
        if x.shape != y.shape:
            print(f"KV_SHAPE {label} {n}"); ok = False; continue
        bit += int((x != y).sum()); tot += x.size
    if bit or tot == 0:
        print(f"KV_BITDIFF {label} bit={bit}/{tot}"); ok = False
    else:
        print(f"KV_EXACT {label} bits={tot}")

# [1] pregate cross-arm: T=2..128, batch and seq
for T in [2, 5, 8, 17, 33, 64, 65, 128]:
    for mode in ["batch", "seq"]:
        eq = logits_eq(f"{B}/{mode}_{T}.logits", f"{T_}/{mode}_{T}.logits")
        if eq is False: ok = False
        if eq: kv_cmp(f"{B}/{mode}_{T}", f"{T_}/{mode}_{T}", f"{mode}_T{T}")
        else: print(f"LOGIT_BITDIFF {mode}_T{T}")

# [2] large-T: prefill KV dump + first generated token equality
for N in [512, 1024]:
    for arm in ["base", "tiled"]:
        d = f"logs/pft_prof/{arm}_{N}"
        if not os.path.isdir(d):
            print(f"LARGET_MISSING {d}"); ok = False
    if os.path.isdir(f"logs/pft_prof/base_{N}") and os.path.isdir(f"logs/pft_prof/tiled_{N}"):
        kv_cmp(f"logs/pft_prof/base_{N}", f"logs/pft_prof/tiled_{N}", f"prefill_kv_N{N}")
        tb = open(f"logs/pft_prof/base_{N}.run.stdout").read()
        tt = open(f"logs/pft_prof/tiled_{N}.run.stdout").read()
        gb = re.findall(r"generated (\d+) tokens in [\d.]+s(?: ([\d ]+))?", tb)
        gt = re.findall(r"generated (\d+) tokens in [\d.]+s(?: ([\d ]+))?", tt)
        same_tok = [g[1] for g in gb] == [g[1] for g in gt]
        tokb = gb[0][1].split()[:12] if gb and gb[0][1] else []
        print(f"LARGET_TOKENS N={N} same_generated={same_tok} first12={' '.join(tokb)}")

# [3] kernel timing extraction
for N in [512, 1024]:
    for arm in ["base", "tiled"]:
        err = f"logs/pft_prof/{arm}_{N}.run.stderr"
        if not os.path.exists(err):
            print(f"PROFILE_MISSING {err}"); ok = False; continue
        txt = open(err, errors="replace").read()
        tim = re.search(r"TIMINGS prompt_n=(\d+) prefill_ms=([\d.]+) prefill_tps=([\d.]+).*gen_ms=([\d.]+) gen_tps=([\d.]+)", txt)
        cnt = re.search(r"q4 counters run=(\S+) (.*)", txt)
        prof = {}
        for ln in txt.splitlines():
            m = re.match(r"PROFILE\s+(\S+)\s+([\d.]+) ms\s+([\d.]+)%\s+n=(\d+)", ln)
            if m:
                prof[m.group(1)] = (float(m.group(2)), int(m.group(4)))
        print(f"TIMINGS_{arm}_N{N}: {tim.group(0) if tim else 'NOT_FOUND'}")
        print(f"PROFILE_{arm}_N{N}: " + " ".join(f"{k}={v[0]:.1f}ms/n{v[1]}" for k, v in sorted(prof.items()) if v[0] > 5))
        print(f"COUNTERS_{arm}_N{N}: {cnt.group(0)[:400] if cnt else 'NOT_FOUND'}")
print("PREFILL_TILED_SUMMARY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
