#!/usr/bin/env bash
# Wave7-B gate (task t_990d473b): fused pre-attn rmsnorm_quant_q4 (IRIS_FUSE_PREATTN_QUANT=1)
# + add_rmsnorm_quant_q4 write_yn skip + L2 M-grouped BK32 swizzle (IRIS_Q4_BK32_SWIZZLE).
# Parity: T=65 and T=512 logits bit-exact across off/fuse/swz1/swz8/both/both8 under the
# Wave 6 env; side-plane model (nemotron-q4-out1.iris, write_y=1 path) bit-exact off vs both.
# Selftests (startup): rmsnorm_quant_q4 fused-vs-sequential bitdiff=0 on QD/QM/YN for both
# write_y values; q4 wmma_bk32 group_n=6 swizzle cases vs CPU + BM128 reference.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
MODE=${1:-all}
mkdir -p logs/w7b_gate

gen_tok() {
  .venv/bin/python - "$1" <<'PY'
import sys
T = int(sys.argv[1])
print(",".join(str(100 + (i * 37) % 2000) for i in range(T)))
PY
}

W6="IRIS_Q4_PREFILL_TILED=1 IRIS_FA2_ONLINE_V3=1 IRIS_FUSE_NORM_ADD=1 IRIS_PREFILL_FLUSH_STRIDE=42 IRIS_USE_Q4_WMMA_BK32=1"

run_arm() { # $1=arm $2=T $3=model
  local ARM=$1 T=$2 MODEL=$3
  local D="$WS/logs/w7b_gate/${ARM}_T${T}"
  rm -rf "$D"; mkdir -p "$D"
  local EV=""
  case "$ARM" in
    fuse)  EV="IRIS_FUSE_PREATTN_QUANT=1";;
    swz1)  EV="IRIS_Q4_BK32_SWIZZLE=1";;
    swz8)  EV="IRIS_Q4_BK32_SWIZZLE=8";;
    both)  EV="IRIS_FUSE_PREATTN_QUANT=1 IRIS_Q4_BK32_SWIZZLE=1";;
    both8) EV="IRIS_FUSE_PREATTN_QUANT=1 IRIS_Q4_BK32_SWIZZLE=8";;
  esac
  local TOK; TOK=$(gen_tok "$T")
  env $W6 $EV ./build/iris-run --model "$MODEL" \
    --tokens "$TOK" --logits-out "$D/logits.bin" --gen 1 --ignore-eos 1 \
    --temp 0 --repeat-penalty 1 --max-seq 8192 \
    >"$D/stdout" 2>"$D/stderr"
  echo "arm=$ARM T=$T model=$MODEL rc=$?"
}

if [ "$MODE" = all ] || [ "$MODE" = parity ]; then
  M="models/iris/nemotron-q4.iris"
  for T in 65 512; do
    for ARM in off fuse swz1 swz8 both both8; do run_arm "$ARM" "$T" "$M"; done
  done
fi

if [ "$MODE" = all ] || [ "$MODE" = side ]; then
  run_arm off 128 models/iris/nemotron-q4-out1.iris
  run_arm both 128 models/iris/nemotron-q4-out1.iris
fi

.venv/bin/python - "$MODE" <<'PY'
import os, re, sys
import numpy as np
mode = sys.argv[1]
ok = True
base = "logs/w7b_gate"
ARMS = ["fuse", "swz1", "swz8", "both", "both8"]

def check_log(d):
    global ok
    e = open(f"{d}/stderr", errors="replace").read()
    if not re.search(r"loaded \d+ weight tensors", e):
        print(f"RUN_FAIL {d}"); ok = False
    if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
        print(f"DEVICE_FAIL {d}"); ok = False
    if not re.search(r"rmsnorm_quant_q4 selftest PASS \(bit-exact", e):
        print(f"RQQ_SELFTEST_FAIL {d}"); ok = False
    if re.search(r"rmsnorm_quant_q4 selftest \(.*FAIL", e):
        print(f"RQQ_CASE_FAIL {d}"); ok = False
    bad = [l for l in e.splitlines() if "FAIL" in l or ("selftest (" in l and "PASS" not in l)]
    if bad:
        print(f"SELFTEST_FAIL {d}: {bad[:3]}"); ok = False
    return e

def cmp_bits(tag, a_path, b_path):
    global ok
    if not (os.path.exists(a_path) and os.path.exists(b_path)):
        print(f"{tag} MISSING"); ok = False; return
    x = np.fromfile(a_path, np.uint32)
    y = np.fromfile(b_path, np.uint32)
    if x.shape != y.shape or x.size == 0:
        print(f"{tag} SHAPE {x.shape} vs {y.shape}"); ok = False; return
    bit = int((x != y).sum())
    md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32)))) if bit else 0.0
    print(f"{tag} bitdiff={bit}/{x.size} maxdiff={md:.3g} {'PASS' if bit == 0 else 'FAIL'}")
    if bit != 0: ok = False

if mode in ("all", "parity"):
    for T in (65, 512):
        for arm in ARMS:
            d = f"{base}/{arm}_T{T}"
            check_log(d)
            cmp_bits(f"LOGITS T={T} {arm}", f"{base}/off_T{T}/logits.bin", f"{d}/logits.bin")

if mode in ("all", "side"):
    for arm in ("off", "both"):
        check_log(f"{base}/{arm}_T128")
    cmp_bits("SIDE out1 T=128 both", f"{base}/off_T128/logits.bin", f"{base}/both_T128/logits.bin")

print("WAVE7B_GATE", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
