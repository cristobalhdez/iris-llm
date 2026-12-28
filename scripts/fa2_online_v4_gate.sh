#!/usr/bin/env bash
# FA2 Online V4 gate (Wave10-B, task t_d28302e4): IRIS_FA2_ONLINE_V4=1 (fused
# 4-barrier softmax + K/V register prefetch, strictly opt-in) vs IRIS_FA2_ONLINE_V3=1,
# bit-identical (bitdiff=0), V4 default OFF.
#  1. Default-off: a plain run must NOT load/activate any FA2 online V4 kernel.
#  2. Startup selftests: fa2_online_v3 (vs V2) and fa2_online_v4 (vs V3) kernel
#     bitdiff=0 on 8 synthetic shapes each — D=512 causal + D=256 sliding window
#     (sliding-window d256 layers are this model's only sliding config; d512 layers
#     are causal, so end-to-end sliding coverage rides the d256 path).
#  3. End-to-end --logits-out parity: T=512 (causal) and T=2304 under IRIS_MAX_T=2304
#     (covers the sliding d256 layers and the full d512 layers over multi-thousand-token KV).
#  4. Prefill timing on 4096 tokens (Wave 9 profile = IRIS_FAST=1): forward() wall time
#     + IRIS_PROFILE fa2_d512/fa2_d256 kernel rows for V3 vs V4.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
D=logs/wave10b_fa2v4; rm -rf "$D"; mkdir -p "$D"
M="models/iris/nemotron-q4.iris"

gen_tok() { # $1=N
  .venv/bin/python scripts/gen_tok_list.py "$1"
}

run_arm() { # $1=tag $2=tokens $3=extra_env $4=logits(0/1)
  local TAG=$1 TOKS=$2 EV=$3 LOUT=$4
  local OUT="$D/${TAG}"
  mkdir -p "$OUT"
  local LO=""
  if [ "$LOUT" = 1 ]; then LO="--logits-out $OUT/logits.bin"; fi
  env $EV \
    ./build/iris-run --model "$M" --tokens "$TOKS" $LO \
    --gen 1 --ignore-eos 1 --temp 0 --repeat-penalty 1 --max-seq 8192 \
    >"$OUT/stdout" 2>"$OUT/stderr"
  echo "arm=$TAG rc=$?"
}

# ---- 1) default OFF: no FA2 online V4 selftest/activation without the env ----
# (bare env: IRIS_FAST=1 legitimately auto-enables V3, so it must not run here)
TOK8=$(gen_tok 8)
run_arm "default_off" "$TOK8" "" 0

# ---- 3) end-to-end logits parity (selftests run at startup in these same runs) ----
TOK512=$(gen_tok 512)
TOK2304=$(gen_tok 2304)
run_arm "v3_T512"  "$TOK512"  "IRIS_FAST=1 IRIS_FA2_ONLINE_V3=1" 1
run_arm "v4_T512"  "$TOK512"  "IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1" 1
run_arm "v3_T2304" "$TOK2304" "IRIS_MAX_T=2304 IRIS_FAST=1 IRIS_FA2_ONLINE_V3=1" 1
run_arm "v4_T2304" "$TOK2304" "IRIS_MAX_T=2304 IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1" 1

# ---- 4) prefill timing, 4096 tokens (forward wall time; + profiled kernel rows) ----
TOK4096=$(gen_tok 4096)
for ARM in v3 v4; do
  EV="IRIS_FA2_ONLINE_V3=1"; [ "$ARM" = v4 ] && EV="IRIS_FA2_ONLINE_V4=1"
  for R in 1 2; do
    run_arm "timing_${ARM}_${R}" "$TOK4096" "IRIS_MAX_T=4096 IRIS_FAST=1 $EV" 1
  done
  run_arm "timing_${ARM}_prof" "$TOK4096" "IRIS_MAX_T=4096 IRIS_FAST=1 $EV IRIS_PROFILE=1" 0
done

.venv/bin/python - <<'PY'
import os, re, sys
import numpy as np
D = "logs/wave10b_fa2v4"
ok = True

def err(p):
    return open(f"{D}/{p}/stderr", errors="replace").read()

# 1) default OFF
e = err("default_off")
if "IRIS_FA2_ONLINE_V4=1 active" in e or "fa2_online_v4 selftest" in e \
   or "IRIS_FA2_ONLINE_V3=1 active" in e or "fa2_online_v3 selftest" in e \
   or "fa2_online_v2 selftest" in e:
    print("DEFAULT_OFF_FAIL: FA2 online kernels active without opt-in env"); ok = False
else:
    print("DEFAULT_OFF PASS (no FA2 online kernels without opt-in env)")

def check_arm(arm, ver):
    e = err(arm)
    if "using Vulkan device: AMD Radeon 780M Graphics" not in e:
        print(f"DEVICE_FAIL {arm}"); ok = False; return
    if "model cfg: layers=42" not in e or "loaded 665 weight tensors" not in e:
        print(f"RUN_FAIL {arm}"); ok = False
    n_pass = len(re.findall(rf"fa2_online_{ver} selftest \(.*PASS", e))
    fails = [l for l in e.splitlines() if f"fa2_online_{ver} selftest (" in l and "PASS" not in l]
    if n_pass != 8 or fails:
        print(f"SELFTEST_{ver}_FAIL {arm} n_pass={n_pass} fails={fails[:2]}"); ok = False
    else:
        print(f"SELFTEST_{ver} PASS via {arm} (8/8 shapes, kernel bitdiff=0)")
    if f"IRIS_FA2_ONLINE_{ver.upper()}=1 active" not in e:
        print(f"{ver.upper()}_NOT_ACTIVE {arm}"); ok = False
    other = "v3" if ver == "v4" else "v4"
    if f"fa2_online_{other} selftest (" in e or f"IRIS_FA2_ONLINE_{other.upper()}=1 active" in e:
        print(f"UNEXPECTED_{other.upper()} {arm}"); ok = False

# 2/3) arm selftests + activation (the v3 selftest is skipped inside load() when only
#      IRIS_FA2_ONLINE_V4=1 is set: the V3 kernels are still loaded as the selftest
#      reference, but the v3-vs-v2 comparison belongs to the V3 arm's own run)
check_arm("v3_T512", "v3")
check_arm("v4_T512", "v4")

def cmp_bits(tag, a, b):
    global ok
    if not (os.path.exists(a) and os.path.exists(b)):
        print(f"{tag} MISSING"); ok = False; return
    x = np.fromfile(a, np.uint32); y = np.fromfile(b, np.uint32)
    if x.shape != y.shape or x.size == 0:
        print(f"{tag} SHAPE {x.shape} vs {y.shape}"); ok = False; return
    bit = int((x != y).sum())
    md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32)))) if bit else 0.0
    print(f"{tag} bitdiff={bit}/{x.size} maxdiff={md:.3g} {'PASS' if bit == 0 else 'FAIL'}")
    if bit != 0: ok = False

cmp_bits("LOGITS T=512 (causal, d256+512 layers)",
         f"{D}/v3_T512/logits.bin", f"{D}/v4_T512/logits.bin")
cmp_bits("LOGITS T=2304 IRIS_MAX_T=2304 (sliding d256 + causal d512)",
         f"{D}/v3_T2304/logits.bin", f"{D}/v4_T2304/logits.bin")

# 4) timing: forward() wall (2 runs each) + IRIS_PROFILE fa2 kernel rows
walls = {}; fa2tot = {}
for arm in ("v3", "v4"):
    wall = []
    for r in (1, 2):
        te = open(f"{D}/timing_{arm}_{r}/stderr", errors="replace").read()
        m = re.search(r"forward\([0-9.]+ tok\) took ([0-9.]+)s", te)
        if m: wall.append(float(m.group(1)))
    e = open(f"{D}/timing_{arm}_prof/stderr", errors="replace").read()
    rows = re.findall(r"PROFILE\s+(fa2_d\d+_online_v\d)\s+([0-9.]+) ms.*?n=(\d+)\s+avg=([0-9.]+)", e)
    tot = {n: float(ms) for n, ms, _, _ in rows}
    avg = sum(wall)/len(wall) if wall else float("nan")
    if not wall or not rows: ok = False
    print(f"TIMING {arm}: forward_wall={avg:.3f}s "
          f"fa2_d512={tot.get(f'fa2_d512_online_{arm}', float('nan')):.1f}ms "
          f"fa2_d256={tot.get(f'fa2_d256_online_{arm}', float('nan')):.1f}ms "
          f"fa2_total={sum(tot.values()):.1f}ms")
    walls[arm] = avg; fa2tot[arm] = sum(tot.values())

if walls["v3"] > 0:
    print(f"PREFILL_WALL_4096TOK v3={walls['v3']:.3f}s v4={walls['v4']:.3f}s speedup={walls['v3']/walls['v4']:.3f}x")
if fa2tot["v3"] > 0:
    print(f"FA2_KERNEL_TOTAL v3={fa2tot['v3']:.1f}ms v4={fa2tot['v4']:.1f}ms speedup={fa2tot['v3']/fa2tot['v4']:.3f}x")

print("FA2_ONLINE_V4_GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
