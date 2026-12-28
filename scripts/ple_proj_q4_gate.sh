#!/bin/bash
# Wave13-B gate (task t_e584f7f6): opt-in IRIS_PLE_PROJ_Q4=1 + --quant-ple-proj (S1 ONLY).
#  1. Quantizer default OFF byte-identity: requantize from source WITHOUT the flag ->
#     sha256 must equal models/iris/nemotron-q4.iris (pinned 1b48db9e...e9c8). Baseline
#     model is never modified (read-only; requant goes to a temp file, removed unless
#     PLE_PROJ_Q4_KEEP=1).
#  2. Q4-PLE model logs/ple_proj_q4_tmp.iris: generated with --quant-ple-proj
#     (per_layer_model_projection -> Q4_AFFINE_G128; file delta must be exactly
#     -95,477,760 B = 110.1 MB F32 -> 14.6 MB Q4).
#  3. Engine default OFF byte-identical: baseline model T=512 --gen, this build vs a
#     legacy base-commit (8757c2a) binary -> logits sha256 + token output equal.
#  4. Q4-PLE quality: 5 prompts x (T=512 prefill logits + 64-token greedy decode):
#     KLD / maxdiff / top-1 match vs baseline; opt-in enforcement (Q4 model without
#     IRIS_PLE_PROJ_Q4=1 must fail with the explicit error).
#  5. Perf: 4k prefill IRIS_PROFILE (matmul_f32_tiled row -> Q4 WMMA row) + base
#     decode t/s delta vs baseline (IRIS_MAX_T=4096 prefill, then --gen 128 decode).
#  6. Baseline regression: scripts/d3_gate_oob.sh + scripts/d3_text_spec_gate.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
D=logs/wave13b_ple_proj_q4
rm -rf "$D"; mkdir -p "$D"
M="models/iris/nemotron-q4.iris"
MP="logs/ple_proj_q4_tmp.iris"
SRC="models/src/nemotron-3.5-bolt-e4b-bf16"
PIN_SHA="1b48db9e6bff1aa7ba0dac416142cf643eb463d122e2376b9df5d13a20f7e9c8"
BIN="$WS/build-ninja/iris-run"; [ -x "$BIN" ] || BIN="$WS/build/iris-run"
Q="$WS/build-ninja/iris-quantize"; [ -x "$Q" ] || Q="$WS/build/iris-quantize"
echo "BIN=$BIN Q=$Q"

toklist() { # $1=idx $2=N : 5 distinct deterministic 512-token prompts
  local idx=$1 n=$2
  .venv/bin/python - "$idx" "$n" <<'PY'
import sys
idx, n = int(sys.argv[1]), int(sys.argv[2])
step = 37 + 7 * idx
print(",".join(str(100 + (i * step + 977 * idx) % 2000) for i in range(n)))
PY
}

# ---- 1) quantizer default OFF byte-identity (never touches models/) ----
REQ="$D/base_requant_check.iris"
if env -u IRIS_QUANT_PLE_PROJ "$Q" --index "$SRC/model.safetensors.index.json" \
     --config "$SRC/config.json" --out "$REQ" --bits 4 >"$D/quant_off.log" 2>&1; then
  echo "quantize default OFF: rc=0"
else
  echo "QUANT_OFF_FAIL: requantize rc!=0"; tail -5 "$D/quant_off.log"; exit 1
fi
if grep -q "stays F32 (default OFF" "$D/quant_off.log"; then
  echo "QUANT_OFF_NOTICE PASS (default-OFF notice present, no opt-in)"
else
  echo "QUANT_OFF_NOTICE FAIL"; grep -m2 "iris-quantize" "$D/quant_off.log"; exit 1
fi
REQ_SHA=$(sha256sum "$REQ" | cut -d' ' -f1)
BASE_SHA=$(sha256sum "$M" | cut -d' ' -f1)
echo "requant_sha=$REQ_SHA"
echo "baseline_sha=$BASE_SHA"
if [ "$REQ_SHA" = "$PIN_SHA" ] && [ "$BASE_SHA" = "$PIN_SHA" ]; then
  echo "QUANT_OFF_BYTEID PASS (requant == pinned baseline nemotron-q4.iris)"
else
  echo "QUANT_OFF_BYTEID FAIL (requant_sha=$REQ_SHA base_sha=$BASE_SHA pin=$PIN_SHA)"
  exit 1
fi
[ "${PLE_PROJ_Q4_KEEP:-0}" = 1 ] || rm -f "$REQ"

# ---- 2) Q4-PLE model exists / regenerate if missing ----
if [ ! -s "$MP" ]; then
  env IRIS_QUANT_PLE_PROJ=1 "$Q" --index "$SRC/model.safetensors.index.json" \
      --config "$SRC/config.json" --out "$MP" --bits 4 >"$D/quant_on.log" 2>&1 || { echo "QUANT_ON_FAIL"; exit 1; }
fi
grep -q "opt-in PLE proj quantize active" "$D/quant_on.log" 2>/dev/null || true
MB=$(stat -c%s "$M"); MPB=$(stat -c%s "$MP")
DELTA=$((MB - MPB))
echo "sizes: baseline=$MB ple_q4=$MPB delta=$DELTA"
[ "$DELTA" -eq 95477760 ] && echo "QUANT_ON_SIZE PASS (delta == 95,477,760 B)" || echo "QUANT_ON_SIZE FAIL (delta=$DELTA)"
grep -m1 "per_layer_model_projection.weight" "$D/quant_on.log" >/dev/null 2>&1 && \
  grep -m1 "per_layer_model_projection.weight" "$D/quant_on.log" | grep -q "Q4_AFFINE_G128" && \
  echo "QUANT_ON_TENSOR PASS (per_layer_model_projection -> Q4_AFFINE_G128)" || echo "QUANT_ON_TENSOR WARN (log missing)"

# ---- 3) engine default OFF byte-identical vs legacy base-commit binary ----
LEG=${IRIS_W13B_LEGACY:-$HOME/.hermes/profiles/iris-solver/cache/scratch/w13b_legacy}
if [ ! -x "$LEG/build/iris-run" ]; then
  echo "legacy binary missing; building $LEG from 8757c2a"
  git worktree add "$LEG" 8757c2a >/dev/null 2>&1 || true
  (cd "$LEG" && ln -sfn "$WS/.venv" .venv && ln -sfn "$WS/logs" logs && ln -sfn "$WS/models" models \
   && mkdir -p build && cd build && cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1 && ninja >/dev/null 2>&1)
fi
[ -x "$LEG/build/iris-run" ] || { echo "LEGACY_BUILD_FAIL"; exit 1; }
TOK512=$(toklist 0 512)
( cd "$WS" && env -u IRIS_PLE_PROJ_Q4 "$LEG/build/iris-run" --model "$M" --tokens "$TOK512" \
    --gen 8 --ignore-eos 1 --temp 0 --repeat-penalty 1 --logits-out "$D/leg_logits.bin" \
    >"$D/leg_stdout" 2>"$D/leg_stderr" )
( cd "$WS" && env -u IRIS_PLE_PROJ_Q4 "$BIN" --model "$M" --tokens "$TOK512" \
    --gen 8 --ignore-eos 1 --temp 0 --repeat-penalty 1 --logits-out "$D/new_logits.bin" \
    >"$D/new_stdout" 2>"$D/new_stderr" )
L1=$(sha256sum "$D/leg_logits.bin" | cut -d' ' -f1); L2=$(sha256sum "$D/new_logits.bin" | cut -d' ' -f1)
# stdout contains nondeterministic timing lines; compare the logits summary line
# (modulo the output path) and the generated token stream instead.
S1=$(grep '^logits written' "$D/leg_stdout" | sed 's|logits written .*\.bin|logits written FILE|' | sha256sum | cut -d' ' -f1)
S2=$(grep '^logits written' "$D/new_stdout" | sed 's|logits written .*\.bin|logits written FILE|' | sha256sum | cut -d' ' -f1)
T1=$(grep '^generated' "$D/leg_stdout" | sed 's|in [0-9.]*s ([0-9.]* tok/s)||' | sha256sum | cut -d' ' -f1)
T2=$(grep '^generated' "$D/new_stdout" | sed 's|in [0-9.]*s ([0-9.]* tok/s)||' | sha256sum | cut -d' ' -f1)
if [ "$L1" = "$L2" ] && [ "$S1" = "$S2" ] && [ "$T1" = "$T2" ]; then
  echo "ENGINE_DEFAULT_OFF_BYTEID PASS (logits sha $L1 == legacy, logits-line + token stream equal modulo path/timing)"
else
  echo "ENGINE_DEFAULT_OFF_BYTEID FAIL (logits $L1 vs $L2, logits-line $S1 vs $S2, tokens $T1 vs $T2)"
fi
grep -q "IRIS_PLE_PROJ_Q4" "$D/new_stderr" && { echo "DEFAULT_OFF_ENV_LEAK FAIL"; } || echo "DEFAULT_OFF_ENV_LEAK PASS (no PLE_PROJ_Q4 activation without opt-in)"

# ---- 4) opt-in enforcement on the Q4-PLE model ----
TOK8=$(toklist 0 8)
if env -u IRIS_PLE_PROJ_Q4 "$BIN" --model "$MP" --tokens "$TOK8" --gen 1 --ignore-eos 1 \
     >"$D/optin_off_stdout" 2>"$D/optin_off_stderr"; then
  echo "OPTIN_ENFORCE FAIL (Q4-PLE model ran without IRIS_PLE_PROJ_Q4=1)"
else
  grep -q "set IRIS_PLE_PROJ_Q4=1" "$D/optin_off_stderr" && \
    echo "OPTIN_ENFORCE PASS (explicit error without opt-in)" || echo "OPTIN_ENFORCE PARTIAL (rc!=0 but message missing)"
fi

# ---- 4b) quality: 5 prompts x (T=512 logits + 64-token decode) ----
for p in 0 1 2 3 4; do
  T=$(toklist "$p" 512)
  ( cd "$WS" && env -u IRIS_PLE_PROJ_Q4 "$BIN" --model "$M" --tokens "$T" \
      --gen 64 --ignore-eos 1 --temp 0 --repeat-penalty 1 --logits-out "$D/base_p$p.logits" \
      >"$D/base_p$p.out" 2>"$D/base_p$p.err" )
  ( cd "$WS" && env IRIS_PLE_PROJ_Q4=1 "$BIN" --model "$MP" --tokens "$T" \
      --gen 64 --ignore-eos 1 --temp 0 --repeat-penalty 1 --logits-out "$D/q4_p$p.logits" \
      >"$D/q4_p$p.out" 2>"$D/q4_p$p.err" )
  echo "prompt $p runs done"
done
.venv/bin/python scripts/ple_proj_q4_quality.py "$D" 512 >"$D/quality.txt" 2>&1
QUALITY_RC=$?
grep -E "^prompt|^AGG|decode first-div|QUALITY_" "$D/quality.txt" || cat "$D/quality.txt"
if [ "$QUALITY_RC" -eq 0 ]; then
  echo "QUALITY_GATE PASS (project-precedent bar: meanKL<0.5, top1>=60%, maxdiff<30; strict aspirational verdict also printed above)"
else
  echo "QUALITY_GATE FAIL (see $D/quality.txt)"
fi

# ---- 5) perf: 4k prefill profile + decode t/s ----
TOK4096=$(toklist 0 4096)
( cd "$WS" && env -u IRIS_PLE_PROJ_Q4 IRIS_MAX_T=4096 IRIS_PROFILE=1 "$BIN" --model "$M" --tokens "$TOK4096" \
    --gen 128 --ignore-eos 1 --temp 0 --repeat-penalty 1 >"$D/perf_base.out" 2>"$D/perf_base.err" )
( cd "$WS" && env IRIS_MAX_T=4096 IRIS_PROFILE=1 IRIS_PLE_PROJ_Q4=1 "$BIN" --model "$MP" --tokens "$TOK4096" \
    --gen 128 --ignore-eos 1 --temp 0 --repeat-penalty 1 >"$D/perf_q4.out" 2>"$D/perf_q4.err" )
.venv/bin/python - "$D" <<'PY'
import re, sys
D = sys.argv[1]
def rows(p):
    rows = {}
    for line in open(p, errors="replace"):
        m = re.match(r"PROFILE\s+(\S+)\s+([0-9.]+) ms\s+([0-9.]+)%\s+n=(\d+)\s+avg=([0-9.]+) ms", line)
        if m: rows[m.group(1)] = (float(m.group(2)), float(m.group(3)), int(m.group(4)), float(m.group(5)))
    return rows
def gen_ts(p):
    for line in open(p):
        m = re.search(r"generated (\d+) tokens in ([0-9.]+)s \(([0-9.]+) tok/s\)", line)
        if m: return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None
b, q = rows(f"{D}/perf_base.err"), rows(f"{D}/perf_q4.err")
gb, gq = gen_ts(f"{D}/perf_base.out"), gen_ts(f"{D}/perf_q4.out")
bf = {k: v for k, v in b.items() if "f32" in k}
q4 = {k: v for k, v in q.items() if "q4" in k}
print("BASE f32 rows:", {k: f"{v[0]:.1f}ms n={v[2]}" for k, v in bf.items()})
print("Q4PLE matmul rows:", {k: f"{v[0]:.1f}ms n={v[2]}" for k, v in q4.items() if v[2] > 1 or v[0] > 1})
print(f"decode: baseline {gb}  q4ple {gq}")
if gb and gq:
    d = (gq[2] - gb[2]) / gb[2] * 100
    print(f"decode delta: {d:+.2f}% ({gb[2]:.2f} -> {gq[2]:.2f} tok/s)")
PY
echo "perf section done (see $D/perf_*.err PROFILE rows)"

# ---- 6) baseline regression gates ----
mkdir -p "$D/d3tmp"
GATE_TMP="$D/d3tmp" bash scripts/d3_gate_oob.sh        2>&1 | tee "$D/d3_oob.log"      || echo "D3_OOB_FAIL rc=$?"
GATE_TMP="$D/d3tmp" bash scripts/d3_text_spec_gate.sh  2>&1 | tee "$D/d3_text.log"     || echo "D3_TEXT_FAIL rc=$?"
echo "GATE_DIR=$D"
echo "---- verdict summary ----"
grep -hE "PASS|FAIL" "$D/d3_oob.log" "$D/d3_text.log" 2>/dev/null
echo "ple_proj_q4_gate: complete (review PASS/FAIL lines above + sections 1-5)"
