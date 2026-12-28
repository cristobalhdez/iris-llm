#!/usr/bin/env bash
# Wave11-B gate (task t_7dccfbf9): opt-in IRIS_READBACK_CACHED=1 in src/vk.cpp.
# Contract:
#   - Default (flag unset / =0) keeps legacy host_required allocation byte-for-byte:
#     HOST_VISIBLE|HOST_COHERENT|DEVICE_LOCAL (uncached WC) when its heap has room.
#   - IRIS_READBACK_CACHED=1 makes host_required buffers require
#     HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (no DEVICE_LOCAL bias), landing on a
#     HOST_CACHED heap/memtype (e.g. memtype[5]/[6]/[10] heap 0 on RADV 780M),
#     with a HOST_VISIBLE|HOST_COHERENT fallback if the cached budget is exhausted.
#   - Bit-exact outputs flag-off vs flag-on for:
#       * iris-run text generation --temp 0.6 (sampled decode logits dump + OUTPUT)
#       * iris-run text generation --temp 0 (greedy decode logits dump + OUTPUT)
#       * iris-run token prefill logits dump (--logits-out; plus IRIS_DUMP_DECODE_LOGITS
#         in the sample arms covers the decode-logits dump path)
#   - Existing gates scripts/d3_gate_oob.sh, scripts/d3_text_spec_gate.sh and
#     scripts/prefix_kv_gate.sh PASS with IRIS_READBACK_CACHED=1.
#   - Standalone 1 MiB mapped-readback microbench compiled into logs/ by this
#     script shows the HOST_CACHED speedup and the startup log confirms the
#     host_required buffers landed on a HOST_CACHED memtype.
# Requires build/iris-run, models/iris/nemotron-q4.iris (+ dflash-q8.iris), .venv.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags; every arm sets what it needs explicitly.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

MODE=${1:-all}   # all | bitexact | gates | bench
BASE="$WS/logs/readback_cached_gate"
rm -rf "$BASE"
mkdir -p "$BASE"

MODEL=models/iris/nemotron-q4.iris
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
TOKTS=$(seq 0 95 | awk '{printf "%s%d", (NR>1?"," : ""), 100+($1*37)%2000}')

if [ ! -x ./build/iris-run ]; then echo "FAIL missing build/iris-run"; exit 2; fi
if [ ! -f "$MODEL" ]; then echo "FAIL missing $MODEL"; exit 2; fi

# ---------------------------------------------------------------------------
# 1) Bit-exactness flag-off vs flag-on
# ---------------------------------------------------------------------------
if [ "$MODE" = all ] || [ "$MODE" = bitexact ]; then
  # temp 0.6 sampled text generation, 16 tokens, fixed seed; dump decode logits.
  for arm in t06 t0; do
    if [ "$arm" = t06 ]; then TEMP=0.6; else TEMP=0; fi
    env IRIS_DUMP_DECODE_LOGITS="$BASE/${arm}_off.dlog" \
      ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --chat-user "Write a short story about a robot." --temp "$TEMP" --seed 1234 \
      --n-predict 16 --ignore-eos 1 >"$BASE/${arm}_off.out" 2>"$BASE/${arm}_off.err"
    echo "arm=$arm off rc=$?"
    env IRIS_READBACK_CACHED=1 IRIS_DUMP_DECODE_LOGITS="$BASE/${arm}_on.dlog" \
      ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --chat-user "Write a short story about a robot." --temp "$TEMP" --seed 1234 \
      --n-predict 16 --ignore-eos 1 >"$BASE/${arm}_on.out" 2>"$BASE/${arm}_on.err"
    echo "arm=$arm on rc=$?"
  done

  # Prefill logits dump arm (the CLI logits dump is --logits-out).
  env ./build/iris-run --model "$MODEL" --tokens "$TOKTS" --max-seq 2048 \
    --logits-out "$BASE/logits_off.bin" >"$BASE/logits_off.out" 2>"$BASE/logits_off.err"
  echo "arm=logits off rc=$?"
  env IRIS_READBACK_CACHED=1 ./build/iris-run --model "$MODEL" --tokens "$TOKTS" --max-seq 2048 \
    --logits-out "$BASE/logits_on.bin" >"$BASE/logits_on.out" 2>"$BASE/logits_on.err"
  echo "arm=logits on rc=$?"

  .venv/bin/python - "$BASE" <<'PY'
import os, sys, numpy as np
base = sys.argv[1]
ok = True

def fail(m):
    global ok
    print("FAIL", m); ok = False

def filtered(p):
    out = []
    if not os.path.exists(p): return None
    for l in open(p, errors="replace"):
        if l.startswith("LOAD ") or l.startswith("TIMINGS "): continue
        out.append(l)
    return out

def err(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""

def cmp_f32(tag, a, b):
    if not (os.path.exists(a) and os.path.exists(b)):
        fail(f"{tag} missing dump {a} or {b}"); return
    x = np.fromfile(a, np.float32); y = np.fromfile(b, np.float32)
    if x.size == 0 or x.shape != y.shape:
        fail(f"{tag} shape {x.shape} vs {y.shape}"); return
    bit = int((x.view(np.uint32) != y.view(np.uint32)).sum())
    print(f"BITEXACT {tag} values={x.size} bitdiff={bit} tol=0 {'PASS' if bit==0 else 'FAIL'}")
    if bit != 0: fail(f"{tag} not bit-exact")

# temp 0.6 / temp 0 sampled and greedy text arms
for arm, name in (("t06", "temp0.6"), ("t0", "temp0")):
    eo, en = err(f"{base}/{arm}_off.err"), err(f"{base}/{arm}_on.err")
    if "ERROR:" in eo or "ERROR:" in en:
        fail(f"{arm} runtime error off/on")
    so, sn = filtered(f"{base}/{arm}_off.out"), filtered(f"{base}/{arm}_on.out")
    good = (so is not None and so == sn and any(l.startswith("OUTPUT:") for l in so))
    print(f"STDOUT {name} equal={so==sn} {'PASS' if good else 'FAIL'}")
    if not good: fail(f"{name} stdout mismatch/missing OUTPUT")
    cmp_f32(f"{name} decode-logits", f"{base}/{arm}_off.dlog", f"{base}/{arm}_on.dlog")
    # startup log assertions: off has no readback banner, on has banner + cached memtype
    if "readback: IRIS_READBACK_CACHED=1" in eo:
        fail(f"{name} off arm unexpectedly logged readback banner")
    if "readback: IRIS_READBACK_CACHED=1 enabled -> host_required buffers prefer memtype[" not in en:
        fail(f"{name} on arm missing readback selection banner")
    if not any("readback: host_required buffer bytes=" in l and "HOST_CACHED" in l for l in en.splitlines()):
        fail(f"{name} on arm host_required buffer did not land on HOST_CACHED memtype")
    if not any("memtype[" in l and "HOST_CACHED" in l and l.strip().startswith("readback: host_required") for l in en.splitlines()):
        fail(f"{name} on arm missing host_required HOST_CACHED allocation line")
    # b_logits = LM_CHUNK(16) * vocab(262144) * 4 = 16777216 bytes must land HOST_CACHED
    if not any("bytes=16777216" in l and "HOST_CACHED" in l for l in en.splitlines()):
        fail(f"{name} on arm b_logits-size host_required buffer (16777216 B) not on HOST_CACHED memtype")
    print(f"READBACK_LOG {name} {'PASS' if ('readback: IRIS_READBACK_CACHED=1 enabled' in en and 'HOST_CACHED' in en) else 'FAIL'}")

# prefill logits dump arm
cmp_f32("prefill-logits", f"{base}/logits_off.bin", f"{base}/logits_on.bin")
eo, en = err(f"{base}/logits_off.err"), err(f"{base}/logits_on.err")
if "readback: IRIS_READBACK_CACHED=1" in eo: fail("logits off arm unexpectedly logged readback banner")
if "readback: IRIS_READBACK_CACHED=1 enabled" not in en: fail("logits on arm missing readback banner")
if not any("readback: host_required buffer bytes=" in l and "HOST_CACHED" in l for l in en.splitlines()):
    fail("logits on arm host_required buffer not on HOST_CACHED memtype")
if not any("bytes=16777216" in l and "HOST_CACHED" in l for l in en.splitlines()):
    fail("logits on arm b_logits-size host_required buffer (16777216 B) not on HOST_CACHED memtype")
# specifically show the readback allocation lines for the log/diagnostic
for tag in ("t06_on", "logits_on"):
    for l in err(f"{base}/{tag}.err").splitlines():
        if l.strip().startswith("readback:"):
            print(f"LOG[{tag}] {l.strip()}")
print("READBACK_BITEXACT", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
  RC_BITEXACT=$?
else
  RC_BITEXACT=99
fi

# ---------------------------------------------------------------------------
# 2) Existing gates under IRIS_READBACK_CACHED=1
# ---------------------------------------------------------------------------
if [ "$MODE" = all ] || [ "$MODE" = gates ]; then
  echo "=== d3_gate_oob.sh with IRIS_READBACK_CACHED=1 ==="
  env IRIS_READBACK_CACHED=1 GATE_TMP="$BASE" bash scripts/d3_gate_oob.sh \
    >"$BASE/d3_oob.log" 2>&1
  RC_OOB=$?
  grep -q "D3_OOB_REGRESSION PASS" "$BASE/d3_oob.log" || RC_OOB=$((RC_OOB==0?1:RC_OOB))
  echo "gate=d3_gate_oob rc=$RC_OOB"

  echo "=== d3_text_spec_gate.sh with IRIS_READBACK_CACHED=1 ==="
  env IRIS_READBACK_CACHED=1 bash scripts/d3_text_spec_gate.sh \
    >"$BASE/d3_text_spec.log" 2>&1
  RC_TEXT=$?
  grep -q "TEXT_SPEC_GATE PASS" "$BASE/d3_text_spec.log" || RC_TEXT=$((RC_TEXT==0?1:RC_TEXT))
  echo "gate=d3_text_spec rc=$RC_TEXT"

  echo "=== prefix_kv_gate.sh with IRIS_READBACK_CACHED=1 ==="
  env IRIS_READBACK_CACHED=1 bash scripts/prefix_kv_gate.sh \
    >"$BASE/prefix_kv.log" 2>&1
  RC_PREF=$?
  grep -q "PREFIX_KV_GATE_SUMMARY PASS" "$BASE/prefix_kv.log" || RC_PREF=$((RC_PREF==0?1:RC_PREF))
  echo "gate=prefix_kv rc=$RC_PREF"

  # Confirm the nested gate runs actually used the cached path.
  for f in "$WS/logs/prefix_kv_gate/harness.stderr" "$BASE/d3_oob512.err"; do
    if [ -f "$f" ] && grep -q "readback: host_required buffer bytes=.*HOST_CACHED" "$f"; then
      echo "CACHED_PATH_CONFIRMED $(basename "$f") PASS"
    else
      echo "CACHED_PATH_CONFIRMED $(basename "$f") FAIL (missing cached log in $f)"
      RC_PREF=$((RC_PREF==0?1:RC_PREF))
    fi
  done
else
  RC_OOB=99; RC_TEXT=99; RC_PREF=99
fi

# ---------------------------------------------------------------------------
# 3) Standalone 1 MiB host_required readback benchmark (helper generated here)
# ---------------------------------------------------------------------------
if [ "$MODE" = all ] || [ "$MODE" = bench ]; then
  cat > "$BASE/readback_bench.cpp" <<'CPP'
#include "vk.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
// Times CPU reads over a mapped 1 MiB host_required buffer (the b_logits/b_argmax
// readback size class). A cached HOST_CACHED mapping avoids slow WC reads.
int main() {
    iris::VkCtx ctx;
    ctx.init(false);
    iris::VkBuf b = ctx.create_buffer(1u << 20, true);
    if (!b.mapped) { std::fprintf(stderr, "bench: buffer not mapped\n"); return 1; }
    const size_t n = (1u << 20) / sizeof(float);
    volatile double sink = 0.0;
    for (int r = 0; r < 3; ++r) {
        const float* p = (const float*)b.mapped;
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += p[i];
        sink += s;
    }
    std::vector<double> ms;
    const int reps = 50;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        const float* p = (const float*)b.mapped;
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += p[i];
        auto t1 = std::chrono::steady_clock::now();
        sink += s;
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("BENCH 1MiB mapped-sum reps=%d min_ms=%.4f median_ms=%.4f sink=%.1f\n",
                reps, ms.front(), ms[reps / 2], (double)sink);
    ctx.destroy_buffer(b);
    ctx.shutdown();
    return 0;
}
CPP
  g++ -O2 -std=c++20 -I src src/vk.cpp "$BASE/readback_bench.cpp" \
    -o "$BASE/readback_bench" -lvulkan >"$BASE/bench_build.log" 2>&1
  RC_BENCH=$?
  if [ $RC_BENCH -ne 0 ]; then
    echo "bench compile FAIL"; tail -20 "$BASE/bench_build.log"; RC_BENCH=1
  else
    env -u IRIS_READBACK_CACHED "$BASE/readback_bench" \
      >"$BASE/bench_off.out" 2>"$BASE/bench_off.err"
    RC_BO=$?
    env IRIS_READBACK_CACHED=1 "$BASE/readback_bench" \
      >"$BASE/bench_on.out" 2>"$BASE/bench_on.err"
    RC_BN=$?
    cat "$BASE/bench_off.out" "$BASE/bench_off.err"
    cat "$BASE/bench_on.out" "$BASE/bench_on.err"
    .venv/bin/python - "$BASE" "$RC_BO" "$RC_BN" <<'PY'
import re, sys
base, rcb, rcn = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def bench(tag):
    txt = open(f"{base}/bench_{tag}.out").read()
    m = re.search(r"BENCH 1MiB mapped-sum reps=(\d+) min_ms=([0-9.]+) median_ms=([0-9.]+)", txt)
    return (int(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None
a, b = bench("off"), bench("on")
ok = (rcb == 0 and rcn == 0 and a is not None and b is not None and a[2] > 0 and b[2] > 0)
if ok:
    sp = a[2] / b[2]
    # expect cached path to be decisively faster; require at least 5x median speedup
    ok = sp >= 5.0
    print(f"READBACK_BENCH off_median_ms={a[2]:.4f} on_median_ms={b[2]:.4f} speedup={sp:.1f}x {'PASS' if ok else 'FAIL'}")
else:
    print("READBACK_BENCH FAIL (missing BENCH lines or nonzero rc)")
sys.exit(0 if ok else 1)
PY
    if [ $? -ne 0 ]; then RC_BENCH=1; fi
    # readback on-arm must confirm HOST_CACHED; off should have no banner
    if grep -q "readback: IRIS_READBACK_CACHED=1" "$BASE/bench_off.err"; then
      echo "BENCH_LOG off FAIL (unexpected banner)"; RC_BENCH=1
    else
      echo "BENCH_LOG off PASS (default legacy path)"
    fi
    if grep -q "readback: host_required buffer bytes=.*HOST_CACHED" "$BASE/bench_on.err"; then
      echo "BENCH_LOG on PASS (host_required on HOST_CACHED)"
    else
      echo "BENCH_LOG on FAIL"; RC_BENCH=1
    fi
  fi
else
  RC_BENCH=99
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
FAIL=0
[ "$RC_BITEXACT" = 99 ] || [ "$RC_BITEXACT" = 0 ] || FAIL=1
[ "$RC_OOB" = 99 ] || [ "$RC_OOB" = 0 ] || FAIL=1
[ "$RC_TEXT" = 99 ] || [ "$RC_TEXT" = 0 ] || FAIL=1
[ "$RC_PREF" = 99 ] || [ "$RC_PREF" = 0 ] || FAIL=1
[ "$RC_BENCH" = 99 ] || [ "$RC_BENCH" = 0 ] || FAIL=1
echo "READBACK_CACHED_GATE rc bitexact=$RC_BITEXACT d3_oob=$RC_OOB d3_text_spec=$RC_TEXT prefix_kv=$RC_PREF bench=$RC_BENCH"
if [ $FAIL -eq 0 ]; then echo "READBACK_CACHED_GATE PASS"; exit 0; else echo "READBACK_CACHED_GATE FAIL"; exit 1; fi
