#!/usr/bin/env bash
# Wave9-A gate (task t_d1ba3d69): fused qkv_norm_rope_kv16 (IRIS_FUSE_QKV_NORM_ROPE=1)
# + fused rmsnorm_add_quant_q4 (IRIS_FUSE_POSTFF_PLE=1) + zero-alloc Cmd::dispatch.
# Parity: T=129 and T=512 logits bit-exact across off/qkv/postff/both under the Wave 8 env;
# selftests (startup): qkv_norm_rope_kv16 and rmsnorm_add_quant_q4 bitdiff=0 vs sequential.
set -uo pipefail
cd "$(dirname "$0")/.."
unset IRIS_FAST IRIS_NO_FAST
WS=$(pwd)
MODE=${1:-all}
mkdir -p logs/w9a_gate

gen_tok() {
  .venv/bin/python - "$1" <<'PY'
import sys
T = int(sys.argv[1])
print(",".join(str(100 + (i * 37) % 2000) for i in range(T)))
PY
}

W8="IRIS_Q4_PREFILL_TILED=1 IRIS_FA2_ONLINE_V3=1 IRIS_FUSE_NORM_ADD=1 IRIS_PREFILL_FLUSH_STRIDE=42 IRIS_FAST_BARRIERS=1 IRIS_FUSE_PREATTN_QUANT=1 IRIS_USE_Q4_WMMA_BK64=1 IRIS_FUSE_INTERLAYER=1 IRIS_MAX_T=2304"

run_arm() { # $1=arm $2=T $3=model
  local ARM=$1 T=$2 MODEL=$3
  local D="$WS/logs/w9a_gate/${ARM}_T${T}"
  rm -rf "$D"; mkdir -p "$D"
  local EV=""
  case "$ARM" in
    qkv)   EV="IRIS_FUSE_QKV_NORM_ROPE=1";;
    postff) EV="IRIS_FUSE_POSTFF_PLE=1";;
    both)  EV="IRIS_FUSE_QKV_NORM_ROPE=1 IRIS_FUSE_POSTFF_PLE=1";;
  esac
  local TOK; TOK=$(gen_tok "$T")
  env $W8 $EV ./build/iris-run --model "$MODEL" \
    --tokens "$TOK" --logits-out "$D/logits.bin" --gen 1 --ignore-eos 1 \
    --temp 0 --repeat-penalty 1 --max-seq 8192 \
    >"$D/stdout" 2>"$D/stderr"
  echo "arm=$ARM T=$T model=$MODEL rc=$?"
}

if [ "$MODE" = all ] || [ "$MODE" = parity ]; then
  M="models/iris/nemotron-q4.iris"
  for T in 129 512; do
    for ARM in off qkv postff both; do run_arm "$ARM" "$T" "$M"; done
  done
fi

.venv/bin/python - "$MODE" <<'PY'
import os, re, sys
import numpy as np
mode = sys.argv[1]
ok = True
base = "logs/w9a_gate"

def check_log(d, need_fuse):
    global ok
    e = open(f"{d}/stderr", errors="replace").read()
    if not re.search(r"loaded \d+ weight tensors", e):
        print(f"RUN_FAIL {d}"); ok = False
    if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
        print(f"DEVICE_FAIL {d}"); ok = False
    bad = [l for l in e.splitlines() if "FAIL" in l or ("selftest (" in l and "PASS" not in l)]
    if bad:
        print(f"SELFTEST_FAIL {d}: {bad[:3]}"); ok = False
    for tag in need_fuse:
        if tag == "qkv" and "IRIS_FUSE_QKV_NORM_ROPE=1 active" not in e:
            print(f"FUSE_QKV_INACTIVE {d}"); ok = False
        if tag == "postff" and "IRIS_FUSE_POSTFF_PLE=1 active" not in e:
            print(f"FUSE_POSTFF_INACTIVE {d}"); ok = False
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
    for T in (129, 512):
        check_log(f"{base}/off_T{T}", [])
        for arm, need in (("qkv", ["qkv"]), ("postff", ["postff"]), ("both", ["qkv", "postff"])):
            check_log(f"{base}/{arm}_T{T}", need)
            cmp_bits(f"LOGITS T={T} {arm}", f"{base}/off_T{T}/logits.bin", f"{base}/{arm}_T{T}/logits.bin")

print("WAVE9A_GATE", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
