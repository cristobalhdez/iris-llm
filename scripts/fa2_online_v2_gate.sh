#!/usr/bin/env bash
# FA2 online V2 gate (task t_447b650a):
# arm v1 = IRIS_FA2_ONLINE=1, arm v2 = IRIS_FA2_ONLINE_V2=1 (v2 startup selftest
# already bit-compares v1 vs v2 on 6 synthetic cases).
# Phase parity: T=65 and T=512 logits + KV bit-exact cross-arm (T=512 also profiled).
# Phase profile: T=1024 (two 512 chunks via text mode) IRIS_PROFILE=1 FA2 timing.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
MODE=${1:-all}
mkdir -p logs/fa2v2_gate

gen_tok() {
  .venv/bin/python - "$1" <<'PY'
import sys
T = int(sys.argv[1])
print(",".join(str(100 + (i * 37) % 2000) for i in range(T)))
PY
}

make_prompt() { # target ~1024 tokens for two 512-token prefill chunks
  .venv/bin/python - "$WS/logs/fa2v2_gate/prompt_1024.txt" <<'PY'
import sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file("models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json")
sentence = "The quick brown fox jumps over the lazy dog. "
text = sentence * 200
ids = tok.encode(text, add_special_tokens=False).ids[:1024]
text2 = tok.decode(ids, skip_special_tokens=False)
ids2 = tok.encode(text2, add_special_tokens=False).ids
print("prompt_tokens", len(ids), len(ids2))
open(sys.argv[1], "w").write(text2)
PY
}

run_arm() { # $1=arm(v1/v2) $2=T $3=dump(0/1) $4=profile(0/1)
  local ARM=$1 T=$2 DUMP=$3 PROF=$4
  local D="$WS/logs/fa2v2_gate/${ARM}_T${T}"
  if [ "$PROF" = 1 ]; then D="${D}_prof"; fi
  rm -rf "$D"; mkdir -p "$D/kv"
  local EV
  if [ "$ARM" = v1 ]; then EV="IRIS_FA2_ONLINE=1"; else EV="IRIS_FA2_ONLINE_V2=1"; fi
  local EXTRA=""
  if [ "$DUMP" = 1 ]; then EXTRA="$EXTRA IRIS_D3_DUMP_KV=$D/kv"; fi
  if [ "$PROF" = 1 ]; then EXTRA="$EXTRA IRIS_PROFILE=1"; fi
  local TOK; TOK=$(gen_tok "$T")
  env $EV $EXTRA ./build/iris-run --model models/iris/nemotron-q4.iris \
    --tokens "$TOK" --logits-out "$D/logits.bin" --gen 1 --ignore-eos 1 \
    --temp 0 --repeat-penalty 1 --max-seq 8192 \
    >"$D/stdout" 2>"$D/stderr"
  echo "arm=$ARM T=$T dump=$DUMP profile=$PROF rc=$?"
}

run_text_arm() { # $1=arm(v1/v2), T=1024 text mode (two 512-token prefill chunks)
  local ARM=$1
  local D="$WS/logs/fa2v2_gate/${ARM}_T1024_prof"
  rm -rf "$D"; mkdir -p "$D"
  local EV
  if [ "$ARM" = v1 ]; then EV="IRIS_FA2_ONLINE=1"; else EV="IRIS_FA2_ONLINE_V2=1"; fi
  env $EV IRIS_PROFILE=1 ./build/iris-run --model models/iris/nemotron-q4.iris \
    --tokenizer models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json \
    --raw 1 --prompt-file "$WS/logs/fa2v2_gate/prompt_1024.txt" --n-predict 0 \
    --max-seq 8192 >"$D/stdout" 2>"$D/stderr"
  echo "arm=$ARM T=1024(text) profile=1 rc=$?"
}

if [ "$MODE" = all ] || [ "$MODE" = parity ]; then
  for T in 65 512; do
    for ARM in v1 v2; do
      if [ "$T" = 512 ]; then run_arm "$ARM" "$T" 1 1; else run_arm "$ARM" "$T" 1 0; fi
    done
  done
fi

if [ "$MODE" = all ] || [ "$MODE" = profile ]; then
  make_prompt
  for ARM in v1 v2; do run_text_arm "$ARM"; done
fi

.venv/bin/python - "$MODE" <<'PY'
import os, re, sys
import numpy as np
mode = sys.argv[1]
ok = True
base = "logs/fa2v2_gate"

def dir_for(arm, T):
    d = f"{base}/{arm}_T{T}"
    if os.path.isdir(d + "_prof"):
        return d + "_prof"
    return d

def check_arm_log(arm, d):
    global ok
    e = open(f"{d}/stderr", errors="replace").read()
    if "model cfg: layers=42" not in e or "loaded 665 weight tensors" not in e:
        print(f"RUN_FAIL {d}"); ok = False
    if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
        print(f"DEVICE_FAIL {d}"); ok = False
    if arm == "v2":
        lines = [l for l in e.splitlines() if "fa2_online_v2 selftest" in l]
        if not any("selftest PASS (bit-exact" in l for l in lines) or any("FAIL" in l for l in lines):
            print(f"V2_SELFTEST_FAIL {d}: {lines[:2]}"); ok = False
        bad = [l for l in lines if "selftest (" in l and "bitdiff=0/" not in l]
        if bad:
            print(f"V2_SELFTEST_BITDIFF {d}: {bad[:3]}"); ok = False
        if "IRIS_FA2_ONLINE_V2=1 active" not in e:
            print(f"V2_NOT_ACTIVE {d}"); ok = False
    else:
        if "IRIS_FA2_ONLINE=1 active" not in e:
            print(f"V1_NOT_ACTIVE {d}"); ok = False
        if "IRIS_FA2_ONLINE_V2=1 active" in e:
            print(f"V1_UNEXPECTED_V2 {d}"); ok = False
    return e

def cmp_bits(tag, a_path, b_path):
    global ok
    if not (os.path.exists(a_path) and os.path.exists(b_path)):
        print(f"{tag} MISSING"); ok = False; return
    x = np.fromfile(a_path, np.float32).view(np.uint32)
    y = np.fromfile(b_path, np.float32).view(np.uint32)
    if x.shape != y.shape or x.size == 0:
        print(f"{tag} SHAPE {x.shape} vs {y.shape}"); ok = False; return
    bit = int((x != y).sum())
    md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32))))
    print(f"{tag} bitdiff={bit}/{x.size} maxdiff={md:.3g} {'PASS' if bit == 0 else 'FAIL'}")
    if bit != 0:
        ok = False

def cmp_kv(tag, da, db):
    global ok
    if not (os.path.isdir(da) and os.path.isdir(db)):
        print(f"{tag} MISSING_DIR"); ok = False; return
    fa, fb = sorted(os.listdir(da)), sorted(os.listdir(db))
    if fa != fb or not fa:
        print(f"{tag} FILES diff={sorted(set(fa) ^ set(fb))[:4]} n1={len(fa)} n2={len(fb)}"); ok = False; return
    bit = tot = 0
    for n in fa:
        u = np.fromfile(os.path.join(da, n), np.uint16)
        v = np.fromfile(os.path.join(db, n), np.uint16)
        if u.shape != v.shape:
            print(f"{tag} SHAPE {n}"); ok = False; continue
        bit += int((u != v).sum()); tot += u.size
    print(f"{tag} files={len(fa)} bitdiff={bit}/{tot} {'PASS' if bit == 0 and tot > 0 else 'FAIL'}")
    if bit != 0 or tot == 0:
        ok = False

if mode in ("all", "parity"):
    for T in (65, 512):
        d1, d2 = dir_for("v1", T), dir_for("v2", T)
        check_arm_log("v1", d1)
        check_arm_log("v2", d2)
        cmp_bits(f"LOGITS T={T}", f"{d1}/logits.bin", f"{d2}/logits.bin")
        cmp_kv(f"KV T={T}", f"{d1}/kv", f"{d2}/kv")

def fa2_times(e):
    tot = {}
    for l in e.splitlines():
        m = re.match(r"\s*PROFILE\s+(fa2_d\d+_online(?:_v2)?)\s+([0-9.]+) ms\s+.*?n=(\d+)\s+avg=([0-9.]+) ms", l)
        if m:
            tot[m.group(1)] = (float(m.group(2)), int(m.group(3)), float(m.group(4)))
    return tot

if mode in ("all", "profile"):
    Ts = [512, 1024] if mode == "all" else [1024]
    for T in Ts:
        if T == 512:
            d1, d2 = dir_for("v1", 512), dir_for("v2", 512)
        else:
            d1, d2 = f"{base}/v1_T1024_prof", f"{base}/v2_T1024_prof"
        e1 = check_arm_log("v1", d1)
        e2 = check_arm_log("v2", d2)
        if T == 1024:
            for d in (d1, d2):
                out = open(f"{d}/stdout", errors="replace").read()
                m = re.search(r"TIMINGS prompt_n=(\d+)", out)
                print(f"  {os.path.basename(d)} TIMINGS: {m.group(0) if m else 'n/a'}")
        t1, t2 = fa2_times(e1), fa2_times(e2)
        print(f"=== FA2 PROFILE T={T} ===")
        for tag, t in (("v1", t1), ("v2", t2)):
            for k in sorted(t):
                ms, n, avg = t[k]
                print(f"  {tag} {k}: total={ms:.3f} ms n={n} avg={avg:.4f} ms")
        s1 = sum(v[0] for v in t1.values()); s2 = sum(v[0] for v in t2.values())
        if s1 > 0 and s2 > 0:
            print(f"FA2_TOTAL T={T} v1={s1:.3f} ms v2={s2:.3f} ms speedup={s1/s2:.3f}x")
        else:
            print(f"FA2_PROFILE_MISSING T={T} v1={s1} v2={s2}"); ok = False

print("FA2_ONLINE_V2_GATE", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
