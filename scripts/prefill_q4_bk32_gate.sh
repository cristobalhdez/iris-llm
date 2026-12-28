#!/usr/bin/env bash
# Bit-exactness + perf gate for IRIS_USE_Q4_WMMA_BK32 (task t_2a185c43):
# arm0 = IRIS_USE_Q4_WMMA_BK32=0 (BM128 matmul_q4_wmma), arm1 = 1 (matmul_q4_wmma_bk32);
# both arms with IRIS_Q4_PREFILL_TILED=1.
# Phase 1: T=128 and T=512 logits & KV bitdiff (must be 0).
# Phase 2: IRIS_PROFILE=1 T=512 kernel timing (1 run each arm, informational).
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
MODE=${1:-all}
mkdir -p logs/bk32_gate

run_arm() { # $1=arm(0/1) $2=T $3=profile(0/1)
  local ARM=$1 T=$2 PROF=$3
  local D="$WS/logs/bk32_gate/arm${ARM}_T${T}"
  if [ "$PROF" = 1 ]; then D="${D}_prof"; fi
  mkdir -p "$D/kv_$T"
  local TOK
  TOK=$(.venv/bin/python - "$T" <<'PY'
import sys
T=int(sys.argv[1]); print(','.join(str(100+(i*37)%2000) for i in range(T)))
PY
)
  if [ "$PROF" = 1 ]; then
    env IRIS_USE_Q4_WMMA_BK32=$ARM IRIS_Q4_PREFILL_TILED=1 IRIS_PROFILE=1 \
      IRIS_D3_DUMP_KV="$D/kv_$T" ./build/iris-run --model models/iris/nemotron-q4.iris \
      --tokens "$TOK" --logits-out "$D/logits_$T.bin" --gen 1 --ignore-eos 1 --temp 0 --repeat-penalty 1 \
      >"$D/run_$T.stdout" 2>"$D/run_$T.stderr"
  else
    env IRIS_USE_Q4_WMMA_BK32=$ARM IRIS_Q4_PREFILL_TILED=1 \
      IRIS_D3_DUMP_KV="$D/kv_$T" ./build/iris-run --model models/iris/nemotron-q4.iris \
      --tokens "$TOK" --logits-out "$D/logits_$T.bin" --gen 1 --ignore-eos 1 --temp 0 --repeat-penalty 1 \
      >"$D/run_$T.stdout" 2>"$D/run_$T.stderr"
  fi
  echo "arm=$ARM T=$T profile=$PROF rc=$?"
}

if [ "$MODE" = "all" ] || [ "$MODE" = "exact" ]; then
  for T in 128 512; do
    for ARM in 0 1; do run_arm $ARM $T 0; done
  done
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "exact" ] || [ "$MODE" = "check" ]; then
  .venv/bin/python - <<'PY'
import os, re, numpy as np
ok = True
for T in (128, 512):
    D0 = f"logs/bk32_gate/arm0_T{T}"; D1 = f"logs/bk32_gate/arm1_T{T}"
    for D in (D0, D1):
        e = open(f"{D}/run_{T}.stderr", errors="replace").read()
        if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
            print(f"DEVICE_FAIL {D}"); ok = False
        cs = re.findall(r"q4 counters .*", e)
        if not cs: print(f"NO_COUNTERS {D}"); ok = False
        else: print(f"COUNTERS arm={os.path.basename(D)} {cs[-1]}")
        if os.path.basename(D).startswith("arm1"):
            if "q4 wmma bk32 selftest PASS (rowmajor PASS / tiled PASS)" not in e:
                print(f"SELFTEST_SUMMARY_FAIL {D}"); ok = False
            fails = [l for l in e.splitlines() if "wmma_bk32" in l and ("FAIL" in l or "mismatch=0 maxerr=0" not in l)]
            if fails:
                print(f"SELFTEST_FAIL_LINES {D}: {fails[:3]}"); ok = False
            n = sum(1 for l in e.splitlines() if "wmma_bk32" in l and "y_mismatch=0 maxerr=0" in l)
            print(f"SELFTEST arm=arm1_T{T} bk32_pass_cases={n}")
            if n == 0: ok = False
    x = np.fromfile(f"{D0}/logits_{T}.bin", np.float32).view(np.uint32)
    y = np.fromfile(f"{D1}/logits_{T}.bin", np.float32).view(np.uint32)
    if x.shape != y.shape or x.size == 0:
        print(f"LOGITS_SHAPE T={T} {x.shape} vs {y.shape}"); ok = False
    else:
        bit = int((x != y).sum())
        md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32))))
        print(f"LOGITS T={T} bitdiff={bit}/{x.size} maxdiff={md:.3g} {'PASS' if bit==0 else 'FAIL'}")
        ok = ok and bit == 0
    da, db = f"{D0}/kv_{T}", f"{D1}/kv_{T}"
    fa, fb = sorted(os.listdir(da)), sorted(os.listdir(db))
    if fa != fb or not fa:
        print(f"KV_FILES T={T} diff={sorted(set(fa)^set(fb))[:4]} n1={len(fa)} n2={len(fb)}"); ok = False; continue
    bit = tot = 0
    for n in fa:
        u = np.fromfile(os.path.join(da, n), np.uint16); v = np.fromfile(os.path.join(db, n), np.uint16)
        if u.shape != v.shape:
            print(f"KV_SHAPE T={T} {n}"); ok = False; continue
        bit += int((u != v).sum()); tot += u.size
    print(f"KV T={T} files={len(fa)} bitdiff={bit}/{tot} {'PASS' if bit==0 and tot>0 else 'FAIL'}")
    ok = ok and bit == 0 and tot > 0
print("Q4_WMMA_BK32_BITEXACT_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "profile" ]; then
  for ARM in 0 1; do run_arm $ARM 512 1; done
  .venv/bin/python - <<'PY'
import re
for arm in (0, 1):
    e = open(f"logs/bk32_gate/arm{arm}_T512_prof/run_512.stderr", errors="replace").read()
    lines = [l for l in e.splitlines() if "matmul_q4_wmma" in l or "PROFILE" in l or "TIMINGS" in l or "prefill" in l.lower()]
    print(f"=== arm{arm} profile lines ===")
    for l in lines[:40]: print(l)
PY
fi
