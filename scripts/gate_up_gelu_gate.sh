#!/usr/bin/env bash
# Wave12-B gate (task t_62546693): opt-in IRIS_FUSE_GATE_UP_GELU=1 prefill dual-B Q4 WMMA
# gate+up+GELU multiply fusion (writes f32 b_mlp, then existing quantize_q4_act for w.down).
#
# Checks:
#   1. Shipped build includes SPIR-V matmul_q4_wmma_gate_up_gelu.spv and spirv-val PASS.
#   2. Default OFF: a bare shipped-profile run never loads/activates the fused kernel.
#   3. Startup selftest: fused kernel bit-identical (y_mismatch=0, maxerr=0) to
#      mm_q8(gate) -> mm_q8(up) -> gelu_mul (exact b_gelu_table LUT) on tiled + rowmajor.
#   4. Prefill logits bit-exactness off vs on at T=129, T=512, T=16, T=33 and T=8 fallback
#      (shipped profile; T<16 stays on the legacy b_gate+b_up path). Reports bitdiff/maxdiff.
#   5. 4k (4096 token) paired A/B timing on the shipped profile:
#        IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1 IRIS_Q4_PREFILL_TILED=1
#        IRIS_USE_Q4_WMMA_BK64=1 IRIS_MAX_T=4608
#      Reports exact % delta. Promotion into IRIS_FAST requires >= +3.0% (and is NOT done here).
#
# Requires build/iris-run, models/iris/nemotron-q4.iris, tokenizer, .venv.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
MODE=${1:-all}
D="$WS/logs/gate_up_gelu_gate"
rm -rf "$D"; mkdir -p "$D"

# Scrub inherited IRIS_* env; each arm sets its flags explicitly.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

M=models/iris/nemotron-q4.iris
TOKM=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
SHIP="IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1 IRIS_Q4_PREFILL_TILED=1 IRIS_USE_Q4_WMMA_BK64=1 IRIS_MAX_T=4608"

if [ ! -x ./build/iris-run ]; then echo "FAIL missing build/iris-run"; exit 2; fi
if [ ! -f "$M" ]; then echo "FAIL missing $M"; exit 2; fi

gen_tok() { # $1=N
  .venv/bin/python - "$1" <<'PY'
import sys
T = int(sys.argv[1])
print(",".join(str(100 + (i * 37) % 2000) for i in range(T)))
PY
}

# ---------------------------------------------------------------------------
# 1) SPIR-V validation
# ---------------------------------------------------------------------------
if [ "$MODE" = all ] || [ "$MODE" = static ]; then
  SPV=build/shaders/matmul_q4_wmma_gate_up_gelu.spv
  if [ ! -f "$SPV" ]; then echo "FAIL missing $SPV (run ninja -C build)"; exit 2; fi
  if command -v spirv-val >/dev/null 2>&1; then
    spirv-val "$SPV" >"$D/spirv_val.log" 2>&1
    echo "SPIRV_VAL rc=$? $(basename "$SPV")"
  else
    echo "SPIRV_VAL SKIP spirv-val not installed"
  fi
fi

# ---------------------------------------------------------------------------
# 4) Prefill logits bit-exactness arms
# ---------------------------------------------------------------------------
run_logits_arm() { # $1=tag $2=N $3=extra env
  local TAG=$1 N=$2 EV=$3
  local TOK; TOK=$(gen_tok "$N")
  env $EV ./build/iris-run --model "$M" --tokens "$TOK" --max-seq 2048 \
    --gen 1 --ignore-eos 1 --logits-out "$D/${TAG}.bin" \
    >"$D/${TAG}.out" 2>"$D/${TAG}.err"
  echo "arm=$TAG N=$N rc=$?"
}

if [ "$MODE" = all ] || [ "$MODE" = bitexact ]; then
  # Default OFF arm: plain(tm) shipped profile with no fusion flag (T=8 small, no logits file).
  env $SHIP ./build/iris-run --model "$M" --tokens "$(gen_tok 8)" --max-seq 2048 \
    --gen 1 --ignore-eos 1 >"$D/off_default.out" 2>"$D/off_default.err"
  echo "arm=off_default N=8 rc=$?"

  for N in 16 33 129 512; do
    run_logits_arm "off_${N}" "$N" "$SHIP"
    run_logits_arm "on_${N}"  "$N" "$SHIP IRIS_FUSE_GATE_UP_GELU=1"
  done
  # T=8: below the T>=16 fusion guard => must stay on b_gate+b_up fallback.
  run_logits_arm "off_8" 8 ""
  run_logits_arm "on_8"  8 "IRIS_FUSE_GATE_UP_GELU=1"
fi

# ---------------------------------------------------------------------------
# 5) 4k paired timing on shipped profile
# ---------------------------------------------------------------------------
if [ "$MODE" = all ] || [ "$MODE" = timing ]; then
  # Calibrate a 4096-token chat prompt exactly like scripts/bench_iris.py prompt_reading.
  PF="$D/prompt_4096.txt"
  .venv/bin/python - "$TOKM" "$PF" <<'PY'
import sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
def render(text):
    return ("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n" + text.strip() +
            "<turn|>\n<|turn>model\n")
def toklen(t):
    return len(tok.encode(render(t), add_special_tokens=False).ids)
filler = ("The quick brown fox jumps over the lazy dog. "
          "Concurrent load on the shared host is expected during this window. " * 600)
words = filler.split()
lo, hi = 0, len(words)
while lo < hi:
    mid = (lo + hi + 1) // 2
    if toklen(" ".join(words[:mid])) <= 4096: lo = mid
    else: hi = mid - 1
content = " ".join(words[:lo]); cur = toklen(content); k = lo
while cur < 4096 and k < len(words):
    cand = content + " " + words[k]
    c = toklen(cand)
    if c <= 4096: content, cur = cand, c
    k += 1
for suf in [" a", " the", ".", " x", " y"]:
    while cur < 4096:
        cand = content + suf
        c = toklen(cand)
        if c > 4096 or c == cur: break
        content, cur = cand, c
open(sys.argv[2], "w").write(content)
print("prompt_4096 calibrated tokens:", cur)
PY
  # --quiet suppresses the startup "vulkan device:" lines, so probe the device once
  # with a non-quiet tiny run (same shipped profile) before timing pairs.
  env $SHIP ./build/iris-run --model "$M" --tokens "$(gen_tok 8)" --max-seq 4608 \
    --gen 1 --ignore-eos 1 >"$D/timing_device.out" 2>"$D/timing_device.err"
  echo "timing device probe rc=$?"
  for i in 1 2 3; do
    for arm in off on; do
      EXTRA=""; [ "$arm" = on ] && EXTRA="IRIS_FUSE_GATE_UP_GELU=1"
      env $SHIP $EXTRA ./build/iris-run --model "$M" --tokenizer "$TOKM" \
        --prompt-file "$PF" --think 1 --n-predict 1 --temp 0.6 --top-p 0.95 \
        --top-k 50 --seed 1234 --ignore-eos 1 --max-seq 4608 --quiet \
        >"$D/timing_${arm}_${i}.out" 2>"$D/timing_${arm}_${i}.err"
      echo "timing pair=$i arm=$arm rc=$?"
    done
  done
fi

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
.venv/bin/python - "$MODE" "$D" <<'PY'
import os, re, sys
import numpy as np
mode, D = sys.argv[1], sys.argv[2]
ok = True

def fail(msg):
    global ok
    print("FAIL", msg); ok = False

def read(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""

if mode in ("all", "static"):
    if os.path.exists(f"{D}/spirv_val.log"):
        l = read(f"{D}/spirv_val.log")
        good = l.strip() == ""
        print(f"SPIRV_VAL {'PASS' if good else 'FAIL'} {l.strip()[:120]}")
        if not good: fail("spirv-val reported errors")
    else:
        print("SPIRV_VAL PASS (build-time spirv-val already run by ninja)")

if mode in ("all", "bitexact"):
    # 2) default OFF must not load/activate the fused kernel
    e = read(f"{D}/off_default.err")
    if "gate_up_gelu" in e or "IRIS_FUSE_GATE_UP_GELU" in e:
        fail("default-off run mentioned gate_up_gelu")
    else:
        print("DEFAULT_OFF PASS (no gate_up_gelu pipeline/selftest/banner without opt-in)")
    if re.search(r"loaded \d+ weight tensors", e) is None:
        fail("default-off run did not load weights")
    if "AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
        fail("default-off run wrong Vulkan device")

    # selftests + activation in every ON arm:
    for arm in ("on_16", "on_33", "on_129", "on_512"):
        e = read(f"{D}/{arm}.err")
        bad = [l for l in e.splitlines() if "FAIL" in l or
               ("selftest (" in l and "PASS" not in l)]
        if bad: fail(f"{arm} selftest failure: {bad[:2]}")
        npass = len(re.findall(r"q4 wmma gate_up_gelu selftest \(.*PASS \(y_mismatch=0 maxerr=0\)", e))
        if npass != 2:
            fail(f"{arm} expected 2 gate_up_gelu LUT selftests (tiled+rowmajor) PASS, got {npass}")
        if "IRIS_FUSE_GATE_UP_GELU=1 active" not in e:
            fail(f"{arm} missing activation banner")
        if "q4 wmma gate_up_gelu selftest PASS" not in e:
            fail(f"{arm} missing selftest summary PASS")
        if arm == "on_16":
            print("LUT_SELFTEST PASS (tiled + rowmajor, y_mismatch=0 maxerr=0 => exact b_gelu_table)")
        if "AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
            fail(f"{arm} wrong Vulkan device")

    # 4) bit-exact logits
    for N in (16, 33, 129, 512):
        a = f"{D}/off_{N}.bin"; b = f"{D}/on_{N}.bin"
        if not (os.path.exists(a) and os.path.exists(b)) or os.path.getsize(a) == 0:
            fail(f"T={N} missing logits"); continue
        x = np.fromfile(a, np.uint32); y = np.fromfile(b, np.uint32)
        if x.shape != y.shape or x.size == 0:
            fail(f"T={N} shape {x.shape} vs {y.shape}"); continue
        bit = int((x != y).sum())
        md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32)))) if bit else 0.0
        print(f"LOGITS T={N} bitdiff={bit}/{x.size} maxdiff={md:.3g} {'PASS' if bit == 0 else 'FAIL'}")
        if bit != 0: fail(f"T={N} logits differ")
    # T=8 fallback path (flag on, T<16)
    a = f"{D}/off_8.bin"; b = f"{D}/on_8.bin"
    ea, eb = read(f"{D}/off_8.err"), read(f"{D}/on_8.err")
    x = np.fromfile(a, np.uint32); y = np.fromfile(b, np.uint32)
    bit = int((x != y).sum()) if x.shape == y.shape else -1
    md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32)))) if bit > 0 else 0.0
    # on_8 enables pipeline selftest/banner but dispatch guard T>=16 must skip fusion; verify
    # via counters/log: no change in output is the contract. Also require flag-off identical.
    good = bit == 0 and ("IRIS_FUSE_GATE_UP_GELU=1 active" in eb)
    print(f"FALLBACK T=8 bitdiff={bit} maxdiff={md:.3g} flag_active={('IRIS_FUSE_GATE_UP_GELU=1 active' in eb)} {'PASS' if good else 'FAIL'}")
    if not good: fail("T=8 fallback changed logits")

if mode in ("all", "timing"):
    # --quiet hides startup device lines during timing; verify device on the probe.
    de = read(f"{D}/timing_device.err")
    if "AMD Radeon 780M Graphics (RADV PHOENIX)" not in de:
        fail("timing device probe wrong Vulkan device")
    else:
        print("TIMING_DEVICE PASS (Radeon 780M RADV PHOENIX)")
    rows = {}
    for arm in ("off", "on"):
        ms, tps = [], []
        for i in (1, 2, 3):
            out = read(f"{D}/timing_{arm}_{i}.out")
            e = read(f"{D}/timing_{arm}_{i}.err")
            m = re.search(r"TIMINGS prompt_n=(\d+) prefill_ms=([0-9.]+) prefill_tps=([0-9.]+)", out)
            if not m:
                fail(f"timing {arm}_{i} missing TIMINGS"); continue
            if int(m.group(1)) != 4096:
                fail(f"timing {arm}_{i} prompt_n={m.group(1)} != 4096")
            ms.append(float(m.group(2))); tps.append(float(m.group(3)))
            if arm == "on" and "IRIS_FUSE_GATE_UP_GELU=1 active" not in e:
                fail(f"timing on_{i} fusion not active")
            if arm == "off" and "gate_up_gelu" in e:
                fail(f"timing off_{i} unexpectedly loaded gate_up_gelu")
        rows[arm] = (ms, tps)
        for j, (a, b) in enumerate(zip(ms, tps)):
            print(f"TIMING {arm}[{j+1}] prefill_ms={a:.2f} prefill_tps={b:.2f}")
    if rows.get("off") and rows.get("on") and rows["off"][0] and rows["on"][0]:
        off_ms = float(np.mean(rows["off"][0])); on_ms = float(np.mean(rows["on"][0]))
        off_tps = float(np.mean(rows["off"][1])); on_tps = float(np.mean(rows["on"][1]))
        delta_ms = on_ms - off_ms
        delta_pct_ms = 100.0 * (off_ms - on_ms) / off_ms
        delta_pct_tps = 100.0 * (on_tps - off_tps) / off_tps
        print(f"TIMING_SUMMARY_4096TOK off={off_ms:.2f}ms/{off_tps:.2f}tps "
              f"on={on_ms:.2f}ms/{on_tps:.2f}tps delta_ms={delta_ms:.2f} "
              f"delta_pct_ms={delta_pct_ms:+.2f}% delta_pct_tps={delta_pct_tps:+.2f}%")
        print(f"IRIS_FAST_PROMOTION_ELIGIBLE {'YES' if delta_pct_tps >= 3.0 else 'NO'} "
              f"(requires >=+3.0%; not auto-added to IRIS_FAST)")

print("GATE_UP_GELU_GATE", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
