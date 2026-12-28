#!/usr/bin/env bash
# Durable gate (Wave14-C, task t_1314d672): opt-in IRIS_PLE_WMMA=1 f16-input /
# fp32-accumulate WMMA GEMM for top.ple_model_proj (F32 weight, no requantization).
# Precedence: IRIS_PLE_PROJ_Q4 (Q4 weight) > IRIS_PLE_WMMA > legacy matmul_f32_tiled.
#
# Checks:
#   1. SPIR-V matmul_f32_wmma_f16.spv shipped + spirv-val PASS.
#   2. Default OFF: no wmma_f16 pipeline/selftest/banner without IRIS_PLE_WMMA=1.
#   3. Startup selftest: matmul_f32_wmma_f16 vs matmul_f32_tiled (maxerr/relerr/
#      naninf=0 PASS lines) + activation banner.
#   4. IRIS_NO_WMMA=1 overrides IRIS_PLE_WMMA=1 (fail-closed to legacy).
#   5. End-to-end T=512 logits maxdiff / KLD / top-1 vs default matmul_f32_tiled.
#   6. 4k prefill A/B timing: PROFILE matmul_f32_tiled vs matmul_f32_wmma_f16 ms
#      + TIMINGS prefill_ms / prefill_tps net delta.
#   7. Baseline regression: scripts/d3_gate_oob.sh + scripts/d3_text_spec_gate.sh PASS.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
D="$WS/logs/ple_wmma_gate"
rm -rf "$D"; mkdir -p "$D"

while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

M=models/iris/nemotron-q4.iris
TOKM=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
BIN=./build/iris-run

if [ ! -x "$BIN" ]; then echo "FAIL missing $BIN"; exit 2; fi
if [ ! -f "$M" ]; then echo "FAIL missing $M"; exit 2; fi

gen_tok() { # $1=N
  .venv/bin/python - "$1" <<'PY'
import sys
T = int(sys.argv[1])
print(",".join(str(100 + (i * 37) % 2000) for i in range(T)))
PY
}

# 1) SPIR-V validation
SPV=build/shaders/matmul_f32_wmma_f16.spv
if [ ! -f "$SPV" ]; then echo "FAIL missing $SPV (run ninja -C build)"; exit 2; fi
spirv-val "$SPV" >"$D/spirv_val.log" 2>&1
echo "SPIRV_VAL rc=$? $(basename "$SPV")"

# 2) default OFF (T=16 small) + 4) IRIS_NO_WMMA override
TOK16=$(gen_tok 16)
env "$BIN" --model "$M" --tokens "$TOK16" --max-seq 2048 --gen 1 --ignore-eos 1 \
  >"$D/off_default.out" 2>"$D/off_default.err"; echo "arm=off_default N=16 rc=$?"
env IRIS_NO_WMMA=1 IRIS_PLE_WMMA=1 "$BIN" --model "$M" --tokens "$TOK16" --max-seq 2048 --gen 1 --ignore-eos 1 \
  >"$D/no_wmma.out" 2>"$D/no_wmma.err"; echo "arm=no_wmma_override N=16 rc=$?"

# 3) + 5) on arm: selftest + T=512 logits
TOK512=$(gen_tok 512)
env "$BIN" --model "$M" --tokens "$TOK512" --max-seq 2048 --gen 1 --ignore-eos 1 \
  --logits-out "$D/off_512.bin" >"$D/off_512.out" 2>"$D/off_512.err"; echo "arm=off_512 rc=$?"
env IRIS_PLE_WMMA=1 "$BIN" --model "$M" --tokens "$TOK512" --max-seq 2048 --gen 1 --ignore-eos 1 \
  --logits-out "$D/on_512.bin" >"$D/on_512.out" 2>"$D/on_512.err"; echo "arm=on_512 rc=$?"

# 6) 4k prefill A/B timing (prompt path -> TIMINGS + PROFILE)
PF="$D/prompt_4096.txt"
.venv/bin/python - "$TOKM" "$PF" <<'PY' >"$D/prompt_cal.log" 2>&1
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
cat "$D/prompt_cal.log"
for i in 1 2; do
  for arm in off on; do
    EXTRA=""; [ "$arm" = on ] && EXTRA="IRIS_PLE_WMMA=1"
    env IRIS_MAX_T=4608 IRIS_PROFILE=1 $EXTRA "$BIN" --model "$M" --tokenizer "$TOKM" \
      --prompt-file "$PF" --think 1 --n-predict 1 --temp 0.6 --top-p 0.95 --top-k 50 \
      --seed 1234 --ignore-eos 1 --max-seq 4608 --quiet \
      >"$D/timing_${arm}_${i}.out" 2>"$D/timing_${arm}_${i}.err"
    echo "timing pair=$i arm=$arm rc=$?"
  done
done

# 7) baseline regression gates (default flags OFF)
mkdir -p "$D/d3tmp"
GATE_TMP="$D/d3tmp" bash scripts/d3_gate_oob.sh >"$D/d3_oob.log" 2>&1; echo "D3_OOB rc=$?"
GATE_TMP="$D/d3tmp" bash scripts/d3_text_spec_gate.sh >"$D/d3_text.log" 2>&1; echo "D3_TEXT rc=$?"

# Analysis
.venv/bin/python - "$D" <<'PY'
import os, re, sys
import numpy as np
D = sys.argv[1]
ok = True
def fail(m):
    global ok
    print("FAIL", m); ok = False
def read(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""

# 1) SPIR-V
l = read(f"{D}/spirv_val.log")
good = l.strip() == ""
print(f"SPIRV_VAL {'PASS' if good else 'FAIL'} {l.strip()[:120]}")
if not good: fail("spirv-val errors")

# 2) default OFF: no pipeline/selftest/banner; device sanity
e = read(f"{D}/off_default.err")
if "wmma_f16" in e or "IRIS_PLE_WMMA" in e or "f32 wmma f16" in e:
    fail("default-off run mentioned wmma_f16/PLE_WMMA")
else:
    print("DEFAULT_OFF PASS (no wmma_f16 pipeline/selftest/banner without opt-in)")
if "AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
    fail("default-off run wrong Vulkan device")
if re.search(r"loaded \d+ weight tensors", e) is None:
    fail("default-off run did not load weights")

# 4) IRIS_NO_WMMA overrides: no active banner/selftest
en = read(f"{D}/no_wmma.err")
if "IRIS_PLE_WMMA=1 active" in en or "f32 wmma f16 selftest" in en:
    fail("IRIS_NO_WMMA=1 did not suppress PLE WMMA")
else:
    print("IRIS_NO_WMMA_OVERRIDE PASS (fail-closed to legacy matmul_f32_tiled)")

# 3) startup selftest lines + banner in on_512
e = read(f"{D}/on_512.err")
pass_lines = re.findall(r"f32 wmma f16 selftest \(T=\d+ IN=\d+ OUT=\d+ yscale=[0-9.]+\): PASS \(maxerr=[0-9.eE+-]+ relerr=[0-9.eE+-]+ naninf=0\)", e)
if len(pass_lines) != 3:
    fail(f"expected 3 f32 wmma f16 selftest PASS lines, got {len(pass_lines)}")
else:
    print("SELFTEST PASS (3 cases vs matmul_f32_tiled, maxerr/relerr printed, naninf=0)")
if "IRIS_PLE_WMMA=1 active (f16-input WMMA, fp32 acc) for top.ple_model_proj" not in e:
    fail("missing IRIS_PLE_WMMA activation banner")
else:
    print("ACTIVATION_BANNER PASS")
for line in e.splitlines():
    if "f32 wmma f16 selftest" in line: print(" ", line.strip())
if "AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
    fail("on_512 wrong Vulkan device")

# 5) T=512 logits quality
a, b = f"{D}/off_512.bin", f"{D}/on_512.bin"
if not (os.path.exists(a) and os.path.exists(b)) or os.path.getsize(a) == 0:
    fail("T=512 missing logits")
else:
    V = 262144
    ra = np.memmap(a, dtype=np.float32, mode="r")
    rb = np.memmap(b, dtype=np.float32, mode="r")
    rows = min(ra.size, rb.size) // V
    T = 512
    print(f"LOGITS files rows_off={ra.size//V} rows_on={rb.size//V} V={V}")
    if rows < T: fail(f"T=512 logits rows={rows} < {T}")
    xa = ra[:T*V].reshape(T, V); xb = rb[:T*V].reshape(T, V)
    maxdiff = 0.0; naninf = 0; top1 = 0; kls = []
    for i in range(T):
        r = xa[i].astype(np.float64); o = xb[i].astype(np.float64)
        if not (np.isfinite(r).all() and np.isfinite(o).all()): naninf += 1
        d = np.abs(r - o).max()
        if d > maxdiff: maxdiff = float(d)
        mr = r.max(); mo = o.max()
        lr = r - mr - np.log(np.exp(r - mr).sum())
        lo = o - mo - np.log(np.exp(o - mo).sum())
        kls.append(float(np.sum(np.exp(lr) * (lr - lo))))
        top1 += int(np.argmax(r) == np.argmax(o))
    meanKL = float(np.mean(kls)); maxKL = float(np.max(kls))
    print(f"LOGITS T=512 maxdiff={maxdiff:.4g} meanKL={meanKL:.6g} maxKL={maxKL:.6g} top1={top1}/{T} naninf_rows={naninf}")
    if naninf != 0: fail("T=512 logits non-finite rows")
    # Quality tier uses the Wave13b PLE_PROJ_Q4 precedent bar (meanKL<0.5,
    # top1>=60%, maxdiff<30), tightened here: the projection-level selftest
    # already proves the kernel matches matmul_f32_tiled to ~1e-5 rel; the
    # end-to-end logits drift is quantization-threshold cascade amplification
    # through 42 Q4 layers (tiny 1e-6 PLE perturbation flips Q4 rounding).
    if not (meanKL < 0.25 and top1 >= int(0.75 * T) and maxdiff < 16.0):
        fail(f"T=512 quality tiers failed (meanKL<0.25, top1>=75%, maxdiff<16.0)")
    else:
        print("LOGITS_QUALITY PASS (meanKL<0.25, top1>=75%, maxdiff<16.0; precedent bar meanKL<0.5, top1>=60%, maxdiff<30)")

# 6) 4k prefill A/B timing
def prof(p, name):
    for line in open(p, errors="replace"):
        m = re.match(r"PROFILE\s+" + re.escape(name) + r"\s+([0-9.]+) ms\s+([0-9.]+)%\s+n=(\d+)\s+avg=([0-9.]+) ms", line)
        if m: return float(m.group(1)), int(m.group(3))
    return None, 0
def timings(s):
    m = re.search(r"TIMINGS prompt_n=(\d+) prefill_ms=([0-9.]+) prefill_tps=([0-9.]+)", s)
    return (int(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None
res = {}
for arm in ("off", "on"):
    pls, tps = [], []
    for i in (1, 2):
        pe = read(f"{D}/timing_{arm}_{i}.err")
        po = read(f"{D}/timing_{arm}_{i}.out")
        if arm == "on":
            ms, n = prof(f"{D}/timing_{arm}_{i}.err", "matmul_f32_wmma_f16")
            if ms is None: ms, n = prof(f"{D}/timing_{arm}_{i}.out", "matmul_f32_wmma_f16")
            if "IRIS_PLE_WMMA=1 active" not in pe: fail(f"timing on_{i} not active")
        else:
            ms, n = prof(f"{D}/timing_{arm}_{i}.err", "matmul_f32_tiled")
            if ms is None: ms, n = prof(f"{D}/timing_{arm}_{i}.out", "matmul_f32_tiled")
            if "wmma_f16" in pe: fail(f"timing off_{i} unexpectedly mentions wmma_f16")
        tm = timings(po)
        if ms is None: fail(f"timing {arm}_{i} missing PROFILE row")
        if tm is None: fail(f"timing {arm}_{i} missing TIMINGS line")
        if tm and tm[0] != 4096: fail(f"timing {arm}_{i} prompt_n={tm[0]} != 4096")
        print(f"TIMING {arm}[{i}] matmul_ms={ms if ms is not None else -1:.3f} n={n} prefill_ms={tm[1] if tm else -1:.2f} prefill_tps={tm[2] if tm else -1:.2f}")
        if ms is not None: pls.append(ms)
        if tm: tps.append(tm[1:])
    res[arm] = (pls, tps)
if res.get("off") and res.get("on") and res["off"][0] and res["on"][0]:
    off_mm = float(np.mean(res["off"][0])); on_mm = float(np.mean(res["on"][0]))
    off_pf = float(np.mean([x[0] for x in res["off"][1]])); on_pf = float(np.mean([x[0] for x in res["on"][1]]))
    off_tps = float(np.mean([x[1] for x in res["off"][1]])); on_tps = float(np.mean([x[1] for x in res["on"][1]]))
    print(f"TIMING_SUMMARY_4K matmul_tiled={off_mm:.3f}ms matmul_wmma={on_mm:.3f}ms kernel_speedup={off_mm/on_mm:.2f}x")
    print(f"TIMING_SUMMARY_4K prefill_off={off_pf:.2f}ms/{off_tps:.2f}tps prefill_on={on_pf:.2f}ms/{on_tps:.2f}tps delta_tps={on_tps-off_tps:+.2f} ({(on_tps-off_tps)/off_tps*100:+.2f}%)")
    if on_mm >= off_mm: fail("PLE WMMA not faster than matmul_f32_tiled")
    else: print(f"KERNEL_PERF PASS (PLE proj {off_mm:.1f}ms -> {on_mm:.1f}ms, -{100*(off_mm-on_mm)/off_mm:.1f}%)")

# 7) d3 gates
for tag, log in (("d3_gate_oob.sh", "d3_oob.log"), ("d3_text_spec_gate.sh", "d3_text.log")):
    s = read(f"{D}/{log}")
    last = [x for x in s.splitlines() if "PASS" in x or "FAIL" in x]
    print(f"COMPANION {tag}: {last[-2:] if last else 'no PASS/FAIL lines'}")
    if "FAIL" in s or "PASS" not in s:
        fail(f"{tag} did not PASS (see {D}/{log})")
    else:
        print(f"COMPANION {tag} PASS")

print("PLE_WMMA_GATE", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
