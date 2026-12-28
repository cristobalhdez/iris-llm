#!/bin/bash
# IRIS_MLP_GATE_UP_FUSED=1 gate (default OFF): fused T=1 decode gate + sparse-UP GEMV
# (matmul_q4_gate_up_sparse) — deletes the per-layer gate->up barrier on RDNA3.
# Checks:
#   1. Exact bit-exact mode (IRIS_MLP_GATE_UP_FUSED=1, no IRIS_SPARSE_UP_EPS):
#      >=8 diverse prompts (lengths ~8/~64/~512 tokens) with --temp 0
#      --repeat-penalty 1 --n-predict 64: flag-on OUTPUT/token IDs identical to the
#      flag-off baseline; stderr proves the fused path is active on flag-on runs
#      (IRIS_MLP_GATE_UP_FUSED=1 active + sparse_up counters fused>0) and never on
#      flag-off runs. Plus a raw decode-logits BIT-EXACT check (IRIS_DUMP_DECODE_LOGITS
#      byte compare, bitdiff=0) and an IRIS_DFLASH=1 greedy spec pair identity.
#   2. Precedence: IRIS_MLP_GATE_UP_FUSED=1 + IRIS_SPARSE_UP_GATE=1 together must take
#      the fused path (fused>0, separate sparse_up dispatches=0) and stay bit-exact.
#   3. Paired on/off T=1 decode perf: idle-window-gated interleaved base/fused pairs
#      (default 10 pairs, --n-predict 128); median ms/tok per arm + median paired ratio
#      -> net t/s gain. >=3% = PERF_GAIN_PASS; below 3% prints PERF_BELOW_THRESHOLD and
#      the feature stays default-OFF (opt-in, revert/keep-gated per task spec). Pairs
#      hit by GPU contention (sibling wave agents) are discarded and counted.
#   4. d3_gate_oob.sh and d3_text_spec_gate.sh PASS (default path regression).
# Binary override: IRIS_BUILD_DIR=<dir> (default ./build) for both this gate's runs and
# the regression scripts (run from a shadow tree so their hardcoded ./build/iris-run
# resolves to the override build).
set -uo pipefail
cd "$(dirname "$0")/.."
unset IRIS_FAST IRIS_NO_FAST IRIS_MLP_GATE_UP_FUSED IRIS_SPARSE_UP_GATE IRIS_SPARSE_UP_EPS \
      IRIS_SPARSE_UP_STATS IRIS_DFLASH IRIS_DFLASH_TRACE IRIS_DFLASH_SPEC IRIS_DFLASH_SPEC_TRACE \
      IRIS_DUMP_DECODE_LOGITS IRIS_NO_Q4_SIDE
MODEL=models/iris/nemotron-q4.iris
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
BIN="${IRIS_BUILD_DIR:-./build}/iris-run"
GATE_TMP="${GATE_TMP:-$PWD/logs}"
mkdir -p logs
fails=0

logits_cmp() { # name file_a file_b -> bitdiff count
  .venv/bin/python - "$1" "$2" "$3" <<'PY'
import sys
a = open(sys.argv[2], 'rb').read()
b = open(sys.argv[3], 'rb').read()
if len(a) != len(b):
    print(f"  GUF_LOGITS {sys.argv[1]}: FAIL (size {len(a)} vs {len(b)})"); sys.exit(1)
diff = sum(1 for x, y in zip(a, b) if x != y)
print(f"  GUF_LOGITS {sys.argv[1]}: {'PASS' if diff == 0 else 'FAIL'} (bitdiff={diff} bytes={len(a)})")
sys.exit(0 if diff == 0 else 1)
PY
}

echo "== 1. exact bit-exact mode identity across 9 prompts (lengths ~8/64/512) =="
.venv/bin/python - <<'PY'
import pathlib
sent = ("The lighthouse keeper counted every wave that broke against the northern rocks, "
        "wondering whether the storm would reach the village before midnight. ")
pathlib.Path("logs/guf_long1.txt").write_text(sent * 26, encoding="utf-8")
sent2 = ("A cartographer tracing the old mountain roads found that every map drawn before "
         "the war had quietly rotated the river by two degrees, and nobody had ever noticed. ")
pathlib.Path("logs/guf_long2.txt").write_text(sent2 * 26, encoding="utf-8")
PY
run_passes=0
run_pair() {
  local name="$1"; shift
  env -u IRIS_MLP_GATE_UP_FUSED ./"$BIN" --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/guf_base_$name.out" 2> "logs/guf_base_$name.err"
  env IRIS_MLP_GATE_UP_FUSED=1 IRIS_SPARSE_UP_STATS=1 ./"$BIN" --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/guf_on_$name.out" 2> "logs/guf_on_$name.err"
  if grep -q "IRIS_MLP_GATE_UP_FUSED=1 active" "logs/guf_base_$name.err"; then
    echo "  FAIL $name: active log on flag-off baseline"; fails=$((fails+1)); return
  fi
  if ! grep -q "IRIS_MLP_GATE_UP_FUSED=1 active" "logs/guf_on_$name.err"; then
    echo "  FAIL $name: missing active log on flag-on run"; fails=$((fails+1)); return
  fi
  if ! grep -Eq "sparse_up counters .*fused=[1-9]" "logs/guf_on_$name.err"; then
    echo "  FAIL $name: fused dispatches=0 on flag-on run (fused path never taken)"; fails=$((fails+1)); return
  fi
  if ! .venv/bin/python - "$name" <<'PY'
import sys
name = sys.argv[1]
def norm(p):
    return [l for l in open(p).read().splitlines() if not l.startswith(('TIMINGS', 'LOAD'))]
a, b = norm(f'logs/guf_base_{name}.out'), norm(f'logs/guf_on_{name}.out')
ok = a == b and any(l.startswith('OUTPUT:') for l in b)
if not ok:
    print(f"  FAIL {name}: OUTPUT/token mismatch")
    for x, y in zip(a, b):
        if x != y: print(f"   base: {x[:80]!r}\n   on:   {y[:80]!r}"); break
sys.exit(0 if ok else 1)
PY
  then fails=$((fails+1)); return; fi
  run_passes=$((run_passes+1))
  echo "  PASS $name ($(grep -o 'prompt_n=[0-9]*' "logs/guf_on_$name.out" | head -1))"
}
run_pair s1_chat  --chat-user "Write a haiku about rain."
run_pair s2_raw   --raw 1 --raw-prompt "Explain what a prime number is in one short sentence."
run_pair s3_raw   --raw 1 --raw-prompt "Name three colors:"
run_pair m1_chat  --chat-user "Summarize the plot of Romeo and Juliet in one paragraph, then list the main characters."
run_pair m2_raw   --raw 1 --raw-prompt "Describe how bread is made, from mixing flour and water to pulling a finished loaf out of the oven, in about sixty words."
run_pair m3_chat  --chat-user "Give me ten practical uses for a paperclip, one per line."
run_pair l1_raw   --raw 1 --prompt-file logs/guf_long1.txt
run_pair l2_chat  --chat-user "Write a detailed product review of a budget mechanical keyboard: build quality, typing sound, software, and whether you would recommend it after six months of daily use. Be specific and opinionated."
run_pair l3_raw   --raw 1 --prompt-file logs/guf_long2.txt

echo "== 2. exact mode decode logits BIT-EXACT (bitdiff=0) =="
KL_PROMPT="Summarize the plot of Romeo and Juliet in one paragraph, then list the main characters."
env -u IRIS_MLP_GATE_UP_FUSED IRIS_DUMP_DECODE_LOGITS="$PWD/logs/guf_base_logits.bin" ./"$BIN" \
    --model "$MODEL" --tokenizer "$TOK" --chat-user "$KL_PROMPT" --temp 0 --repeat-penalty 1 \
    --n-predict 48 --ignore-eos 1 > logs/guf_kl_base.out 2> logs/guf_kl_base.err
env IRIS_DUMP_DECODE_LOGITS="$PWD/logs/guf_exact_logits.bin" IRIS_MLP_GATE_UP_FUSED=1 ./"$BIN" \
    --model "$MODEL" --tokenizer "$TOK" --chat-user "$KL_PROMPT" --temp 0 --repeat-penalty 1 \
    --n-predict 48 --ignore-eos 1 > logs/guf_kl_exact.out 2> logs/guf_kl_exact.err
logits_cmp exact logs/guf_base_logits.bin logs/guf_exact_logits.bin || fails=$((fails+1))
if ! diff -q <(grep -vE '^(TIMINGS|LOAD)' logs/guf_kl_base.out) <(grep -vE '^(TIMINGS|LOAD)' logs/guf_kl_exact.out) >/dev/null; then
  echo "  FAIL exact tokens differ (dump run)"; fails=$((fails+1))
else
  echo "  PASS exact tokens identical (dump run)"
fi

echo "== 3. exact mode IRIS_DFLASH=1 greedy spec pair identity =="
env -u IRIS_DFLASH_SPEC_TRACE -u IRIS_MLP_GATE_UP_FUSED IRIS_DFLASH=1 ./"$BIN" --model "$MODEL" --tokenizer "$TOK" \
    --chat-user "Write a short story about a robot." --temp 0 --repeat-penalty 1 --n-predict 16 --ignore-eos 1 \
    > logs/guf_df_base.out 2> logs/guf_df_base.err
env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_MLP_GATE_UP_FUSED=1 ./"$BIN" --model "$MODEL" --tokenizer "$TOK" \
    --chat-user "Write a short story about a robot." --temp 0 --repeat-penalty 1 --n-predict 16 --ignore-eos 1 \
    > logs/guf_df_on.out 2> logs/guf_df_on.err
if ! diff -q <(grep -vE '^(TIMINGS|LOAD)' logs/guf_df_base.out) <(grep -vE '^(TIMINGS|LOAD)' logs/guf_df_on.out) >/dev/null; then
  echo "  FAIL dflash pair output differs"; fails=$((fails+1))
elif ! grep -q "IRIS_MLP_GATE_UP_FUSED=1 active" logs/guf_df_on.err; then
  echo "  FAIL dflash pair: active log missing"; fails=$((fails+1))
else
  echo "  PASS dflash pair identical + active"
fi

echo "== 4. precedence: fused + sparse_up both set -> fused wins, bit-exact =="
env IRIS_MLP_GATE_UP_FUSED=1 IRIS_SPARSE_UP_GATE=1 IRIS_SPARSE_UP_STATS=1 ./"$BIN" \
    --model "$MODEL" --tokenizer "$TOK" --chat-user "$KL_PROMPT" --temp 0 --repeat-penalty 1 \
    --n-predict 48 --ignore-eos 1 > logs/guf_precedence.out 2> logs/guf_precedence.err
if grep -Eq "sparse_up counters dispatches=[1-9]" logs/guf_precedence.err; then
  echo "  FAIL precedence: separate sparse_up dispatches>0 alongside fused path"; fails=$((fails+1))
elif ! grep -Eq "sparse_up counters .*fused=[1-9]" logs/guf_precedence.err; then
  echo "  FAIL precedence: fused dispatches=0"; fails=$((fails+1))
elif ! diff -q <(grep -vE '^(TIMINGS|LOAD)' logs/guf_kl_base.out) <(grep -vE '^(TIMINGS|LOAD)' logs/guf_precedence.out) >/dev/null; then
  echo "  FAIL precedence: output differs from baseline"; fails=$((fails+1))
else
  echo "  PASS precedence (fused>0, sparse_up dispatches=0, output identical)"
fi

echo "== 5. paired T=1 decode perf (idle-window gated interleaved pairs; GPU contention from sibling agents inflates gen_ms up to +40% and swamps small deltas) =="
# Method: poll gpu_busy_percent until idle (<6% x3 samples) before each interleaved
# base/fused pair; report median ms/tok per arm and the median PAIRED ratio (robust to
# drift). Pairs with contention artifacts (either arm >1.5x its arm minimum, or paired
# ratio outside [0.75, 1.25]) are discarded and reported. Threshold: net t/s gain >=3%.
TPROMPT="Write a detailed product review of a budget mechanical keyboard: build quality, typing sound, software, and whether you would recommend it after six months of daily use. Be specific and opinionated."
GUF_PAIRS="${GUF_PERF_PAIRS:-10}"
GUF_NPRED="${GUF_PERF_NPRED:-128}"
GPU_BUSY_FILE="${GPU_BUSY_FILE:-/sys/class/drm/card1/device/gpu_busy_percent}"
guf_idlewait() { # wait until gpu busy <6% for 3 consecutive samples (max ~180s)
  local ok=0 i b
  for i in $(seq 1 60); do
    b=$(cat "$GPU_BUSY_FILE" 2>/dev/null || echo 0)
    if [ "${b:-0}" -lt 6 ]; then ok=$((ok+1)); else ok=0; fi
    [ "$ok" -ge 3 ] && return 0
    sleep 3
  done
  return 1
}
guf_run() { # tag env-args...
  local tag="$1"; shift
  env "$@" ./"$BIN" --model "$MODEL" --tokenizer "$TOK" --chat-user "$TPROMPT" \
      --temp 0 --repeat-penalty 1 --n-predict "$GUF_NPRED" --ignore-eos 1 \
      > "logs/guf_perf_$tag.out" 2> "logs/guf_perf_$tag.err"
  grep -o 'gen_ms=[0-9.]*' "logs/guf_perf_$tag.out" | head -1 | cut -d= -f2
}
: > logs/guf_perf_pairs.txt
pairs_taken=0
for r in $(seq 1 "$GUF_PAIRS"); do
  guf_idlewait || { echo "  (no idle GPU window found by pair $r; using pairs collected so far)"; break; }
  g1=$(guf_run "base$r" -u IRIS_MLP_GATE_UP_FUSED)
  g2=$(guf_run "on$r" IRIS_MLP_GATE_UP_FUSED=1)
  pairs_taken=$((pairs_taken+1))
  echo "pair$r base=${g1:-FAIL} fused=${g2:-FAIL}" | tee -a logs/guf_perf_pairs.txt
done
.venv/bin/python - "$GUF_NPRED" <<'PY'
import sys, statistics
npred = float(sys.argv[1])
base, fused = [], []
for line in open('logs/guf_perf_pairs.txt'):
    try:
        b = float(line.split('base=')[1].split()[0]); f = float(line.split('fused=')[1].split()[0])
        if b > 0 and f > 0: base.append(b); fused.append(f)
    except (IndexError, ValueError):
        pass
if len(base) < 4:
    print(f"  FAIL: only {len(base)} valid paired reps collected (need >=4)"); sys.exit(1)
bmin, fmin = min(base), min(fused)
kept = [(b, f) for b, f in zip(base, fused)
        if b < 1.5 * bmin and f < 1.5 * fmin and 0.75 <= b / f <= 1.25]
print(f"  pairs: {len(base)} taken, {len(kept)} uncontended (contention filter dropped {len(base)-len(kept)})")
if len(kept) < 4:
    print("  FAIL: fewer than 4 uncontended pairs; GPU contention too heavy for an honest delta"); sys.exit(1)
ratios = [b / f for b, f in kept]
bm = statistics.median([b / npred for b, f in kept])
fm = statistics.median([f / npred for b, f in kept])
delta = 100.0 * (statistics.median(ratios) - 1.0)
print(f"  base : median ms/tok={bm:.4f} median gen_tps={1000/bm:.2f}")
print(f"  fused: median ms/tok={fm:.4f} median gen_tps={1000/fm:.2f}")
print(f"  net t/s gain: {delta:+.2f}% (median paired ratio)  (threshold >=3%)")
if delta >= 3.0:
    print("  PERF_GAIN_PASS (>=3%)")
else:
    print("  PERF_BELOW_THRESHOLD (feature stays default-OFF opt-in; revert/keep gated per task spec)")
sys.exit(0)
PY
perf_rc=$?
if [ "$perf_rc" -ne 0 ]; then echo "  FAIL perf collection"; fails=$((fails+1)); fi

echo "== 6. regression gates (default path) =="
run_reg() { # script
  if [ -n "${IRIS_BUILD_DIR:-}" ] && [ "$IRIS_BUILD_DIR" != "./build" ]; then
    # Shadow tree so the regression scripts' hardcoded ./build/iris-run resolves to
    # the override build; scripts are copied (they cd $(dirname $0)/..).
    local SH="$PWD/.guf_gate_shadow"
    rm -rf "$SH"; mkdir -p "$SH/scripts"
    ln -s "$PWD/models" "$SH/models"
    ln -s "$PWD/logs" "$SH/logs"
    ln -s "$PWD/.venv" "$SH/.venv"
    ln -s "$PWD/$IRIS_BUILD_DIR" "$SH/build"
    cp scripts/d3_gate_oob.sh scripts/d3_text_spec_gate.sh scripts/with_idle.sh "$SH/scripts/"
    (cd "$SH" && GATE_TMP="$SH/logs" bash "scripts/$1")
  else
    GATE_TMP="$GATE_TMP" bash "scripts/$1"
  fi
}
if GATE_TMP="$GATE_TMP" run_reg d3_gate_oob.sh; then echo "  PASS d3_gate_oob"; else echo "  FAIL d3_gate_oob"; fails=$((fails+1)); fi
if GATE_TMP="$GATE_TMP" run_reg d3_text_spec_gate.sh; then echo "  PASS d3_text_spec"; else echo "  FAIL d3_text_spec"; fails=$((fails+1)); fi
rm -rf "$PWD/.guf_gate_shadow" 2>/dev/null || true

echo "== summary =="
if [ "$run_passes" -ge 8 ] && [ "$fails" -eq 0 ]; then
  echo "MLP_GATE_UP_FUSED PASS (exact_pairs=$run_passes fails=$fails)"
  exit 0
fi
echo "MLP_GATE_UP_FUSED FAIL (exact_pairs=$run_passes/9 fails=$fails)"
exit 1
