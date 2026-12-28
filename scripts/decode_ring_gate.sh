#!/bin/bash
# IRIS_DECODE_RING=1 gate (default OFF): opt-in two-slot decode command-buffer ring.
#
# What this gate proves:
#   1. iris-run greedy decode (IRIS_GREEDY_GPU_ARGMAX=1, temp 0, repeat-penalty 1):
#      flag-on OUTPUT/token ids are bit-exact vs flag-off, the q4 dispatch counters
#      are line-identical (same kernel routing per token), and the active log
#      "IRIS_DECODE_RING=1 active" appears only on flag-on runs. Covers chat + raw,
#      short + ~512-token prompts, ring boundary lengths n=1..5, and --prefix-reuse.
#   2. iris-serve greedy decode (IRIS_GREEDY_GPU_ARGMAX=1, two requests sharing a
#      prefix so the deferred prefix-KV commit path is exercised): flag-on response
#      content/finish_reason/usage are identical to flag-off, active log only on.
#   3. Fail-closed:
#        - flag-on with IRIS_PROFILE=1 (shared query pool) logs
#          "IRIS_DECODE_RING=1 unavailable: IRIS_PROFILE ..." and is bit-exact vs legacy.
#        - flag-on with IRIS_DFLASH=1 (DFlash) logs "unavailable: DFlash active" and is
#          bit-exact vs legacy.
#        - flag-on without IRIS_GREEDY_GPU_ARGMAX (host sampler / non-greedy) never
#          activates the ring and is bit-exact vs legacy; sampled temp 0.6 too.
#   4. Paired T=1 decode perf, alternating flag-off/flag-on runs:
#      median of per-pair gen_tps ratio >= 3.0% threshold (honest FAIL + numbers if
#      below). The perf section first waits for a quiet GPU window (no other
#      iris-run/iris-serve process) so co-tenant runs cannot pollute the comparison.
#
# Usage: bash scripts/decode_ring_gate.sh
#   env overrides: IRIS_DECODE_RING_PERF_PAIRS (default 5),
#                  IRIS_DECODE_RING_QUIET_WAIT_SEC (default 600),
#                  IRIS_DECODE_RING_SKIP_PERF=1 (skip perf section).
set -uo pipefail
cd "$(dirname "$0")/.."

# Scrub inherited IRIS_* flags so only the flags each arm sets are active.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

MODEL=${IRIS_DECODE_RING_MODEL:-models/iris/nemotron-q4.iris}
TOK=${IRIS_DECODE_RING_TOKENIZER:-models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json}
BASE=logs/decode_ring_gate
rm -rf "$BASE"
mkdir -p "$BASE"
PERF_PAIRS=${IRIS_DECODE_RING_PERF_PAIRS:-5}
QUIET_WAIT_SEC=${IRIS_DECODE_RING_QUIET_WAIT_SEC:-45}
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
pass=0
fails=0

note_fail() { echo "  FAIL $*"; fails=$((fails+1)); }

[ -x ./build/iris-run ] || { echo "FAIL missing ./build/iris-run (build first: cmake -S . -B build -G Ninja && ninja -C build)"; exit 1; }
[ -x ./build/iris-serve ] || { echo "FAIL missing ./build/iris-serve (build first)"; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL missing model $MODEL"; exit 1; }
[ -f "$TOK" ] || { echo "FAIL missing tokenizer $TOK"; exit 1; }

# --- ~512-token raw prompt (varied sentences, not one repeated line) ---
"$PY" - "$BASE/long1.txt" <<'PY'
import sys, pathlib
sent = ("The lighthouse keeper counted every wave that broke against the northern rocks, "
        "wondering whether the storm would reach the village before midnight. ")
pathlib.Path(sys.argv[1]).write_text(sent * 26, encoding="utf-8")
PY

# run_pair <name> <extra iris-run args...>:
# builds both arms with --model/--tokenizer/--temp 0/--repeat-penalty 1,
# requires exact OUTPUT (TIMINGS/LOAD stripped), exact q4 counters line, and
# active log only on flag-on. Greedy GPU argmax is forced on both arms.
run_pair() {
  local name="$1"; shift
  local args=(--model "$MODEL" --tokenizer "$TOK" --temp 0 --repeat-penalty 1 "$@")
  env -u IRIS_DECODE_RING IRIS_GREEDY_GPU_ARGMAX=1 ./build/iris-run "${args[@]}" \
      > "$BASE/off_$name.out" 2> "$BASE/off_$name.err"
  local rc0=$?
  env IRIS_DECODE_RING=1 IRIS_GREEDY_GPU_ARGMAX=1 ./build/iris-run "${args[@]}" \
      > "$BASE/on_$name.out" 2> "$BASE/on_$name.err"
  local rc1=$?
  if [ $rc0 -ne 0 ] || [ $rc1 -ne 0 ]; then
    note_fail "$name iris-run exit off=$rc0 on=$rc1"; tail -5 "$BASE/on_$name.err"; return 1
  fi
  if grep -q "IRIS_DECODE_RING=1 active" "$BASE/off_$name.err"; then
    note_fail "$name active log present on flag-off run"; return 1
  fi
  if ! grep -q "IRIS_DECODE_RING=1 active" "$BASE/on_$name.err"; then
    note_fail "$name missing active log on flag-on run"; tail -5 "$BASE/on_$name.err"; return 1
  fi
  if ! grep -q '^OUTPUT:' "$BASE/on_$name.out"; then
    note_fail "$name missing OUTPUT line"; return 1
  fi
  if ! diff <(grep -vE '^(TIMINGS|LOAD)' "$BASE/off_$name.out") \
            <(grep -vE '^(TIMINGS|LOAD)' "$BASE/on_$name.out") > "$BASE/diff_$name.txt"; then
    note_fail "$name OUTPUT/token mismatch (bitdiff != 0)"; head -6 "$BASE/diff_$name.txt"; return 1
  fi
  if ! diff <(grep '^q4 counters' "$BASE/off_$name.err") \
            <(grep '^q4 counters' "$BASE/on_$name.err") > /dev/null; then
    note_fail "$name q4 dispatch counters mismatch"; return 1
  fi
  pass=$((pass+1))
  local pn
  pn=$(grep -o 'pred_n=[0-9]*' "$BASE/on_$name.out" | head -1)
  echo "  PASS $name ($pn bit-exact, q4 counters identical)"
}

echo "== 1. iris-run greedy decode bit-exact (IRIS_GREEDY_GPU_ARGMAX=1, ring off vs on) =="
run_pair s1_chat --chat-user "Write a haiku about rain." --n-predict 48 --ignore-eos 1
run_pair s2_raw  --raw 1 --raw-prompt "Explain what a prime number is in one short sentence." --n-predict 64 --ignore-eos 1
run_pair m1_chat --chat-user "Give me ten practical uses for a paperclip, one per line." --n-predict 64 --ignore-eos 1
run_pair l1_raw  --raw 1 --prompt-file "$BASE/long1.txt" --n-predict 32 --ignore-eos 1

echo "== 2. ring boundary lengths n=1..5 (no-forward / no-speculation / speculation) =="
for n in 1 2 3 4 5; do
  run_pair "len$n" --raw 1 --raw-prompt "Name three colors:" --n-predict "$n" --ignore-eos 1
done

echo "== 3. iris-run --prefix-reuse (deferred prefix-KV commit bookkeeping) =="
run_pair prefix --chat-user "Write a haiku about rain." --n-predict 32 --ignore-eos 1 --prefix-reuse

echo "== 4. fail-closed: non-greedy host sampler stays on legacy path (no ring) =="
# (a) no IRIS_GREEDY_GPU_ARGMAX at all: decode_ring_greedy is never called.
env -u IRIS_DECODE_RING ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --temp 0 --repeat-penalty 1 \
    --raw 1 --raw-prompt "Name three colors:" --n-predict 16 --ignore-eos 1 \
    > "$BASE/ng_off.out" 2> "$BASE/ng_off.err"; rc0=$?
IRIS_DECODE_RING=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --temp 0 --repeat-penalty 1 \
    --raw 1 --raw-prompt "Name three colors:" --n-predict 16 --ignore-eos 1 \
    > "$BASE/ng_on.out" 2> "$BASE/ng_on.err"; rc1=$?
if [ $rc0 -eq 0 ] && [ $rc1 -eq 0 ] && \
   ! grep -q "IRIS_DECODE_RING=1 active" "$BASE/ng_on.err" && \
   diff <(grep -vE '^(TIMINGS|LOAD)' "$BASE/ng_off.out") <(grep -vE '^(TIMINGS|LOAD)' "$BASE/ng_on.out") > /dev/null; then
  pass=$((pass+1)); echo "  PASS host-sampler arm: ring never active, OUTPUT identical"
else
  note_fail "host-sampler arm (ring activated or OUTPUT mismatch)"; tail -3 "$BASE/ng_on.err"
fi
# (b) sampled temp 0.6 (seed fixed): greedy_gpu false -> ring never called.
env -u IRIS_DECODE_RING ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --temp 0.6 --seed 1234 --repeat-penalty 1 \
    --raw 1 --raw-prompt "Name three colors:" --n-predict 16 --ignore-eos 1 \
    > "$BASE/smp_off.out" 2> "$BASE/smp_off.err"; rc0=$?
IRIS_DECODE_RING=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --temp 0.6 --seed 1234 --repeat-penalty 1 \
    --raw 1 --raw-prompt "Name three colors:" --n-predict 16 --ignore-eos 1 \
    > "$BASE/smp_on.out" 2> "$BASE/smp_on.err"; rc1=$?
if [ $rc0 -eq 0 ] && [ $rc1 -eq 0 ] && \
   ! grep -q "IRIS_DECODE_RING=1 active" "$BASE/smp_on.err" && \
   diff <(grep -vE '^(TIMINGS|LOAD)' "$BASE/smp_off.out") <(grep -vE '^(TIMINGS|LOAD)' "$BASE/smp_on.out") > /dev/null; then
  pass=$((pass+1)); echo "  PASS sampled temp=0.6 arm: ring never active, OUTPUT identical"
else
  note_fail "sampled temp=0.6 arm (ring activated or OUTPUT mismatch)"; tail -3 "$BASE/smp_on.err"
fi

echo "== 5. fail-closed: IRIS_PROFILE=1 (shared query pool) =="
env IRIS_PROFILE=1 IRIS_GREEDY_GPU_ARGMAX=1 IRIS_DECODE_RING=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
    --temp 0 --repeat-penalty 1 --raw 1 --raw-prompt "Name three colors:" --n-predict 8 --ignore-eos 1 \
    > "$BASE/prof_on.out" 2> "$BASE/prof_on.err"; rc1=$?
env IRIS_PROFILE=1 IRIS_GREEDY_GPU_ARGMAX=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
    --temp 0 --repeat-penalty 1 --raw 1 --raw-prompt "Name three colors:" --n-predict 8 --ignore-eos 1 \
    > "$BASE/prof_off.out" 2> "$BASE/prof_off.err"; rc0=$?
if [ $rc0 -eq 0 ] && [ $rc1 -eq 0 ] && \
   ! grep -q "IRIS_DECODE_RING=1 active" "$BASE/prof_on.err" && \
   grep -q "IRIS_DECODE_RING=1 unavailable: IRIS_PROFILE" "$BASE/prof_on.err" && \
   diff <(grep -vE '^(TIMINGS|LOAD)' "$BASE/prof_off.out") <(grep -vE '^(TIMINGS|LOAD)' "$BASE/prof_on.out") > /dev/null; then
  pass=$((pass+1)); echo "  PASS profile arm: unavailable(shared query pool), legacy fallback bit-exact"
else
  note_fail "profile arm fail-closed/bit-exact"; tail -3 "$BASE/prof_on.err"
fi

echo "== 6. fail-closed: IRIS_DFLASH=1 =="
if [ -f models/iris/dflash-q8.iris ]; then
  env IRIS_DFLASH=1 IRIS_GREEDY_GPU_ARGMAX=1 IRIS_DECODE_RING=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --raw 1 --raw-prompt "Name three colors:" --n-predict 8 --ignore-eos 1 \
      > "$BASE/df_on.out" 2> "$BASE/df_on.err"; rc1=$?
  env IRIS_DFLASH=1 IRIS_GREEDY_GPU_ARGMAX=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --raw 1 --raw-prompt "Name three colors:" --n-predict 8 --ignore-eos 1 \
      > "$BASE/df_off.out" 2> "$BASE/df_off.err"; rc0=$?
  if [ $rc0 -eq 0 ] && [ $rc1 -eq 0 ] && \
     ! grep -q "IRIS_DECODE_RING=1 active" "$BASE/df_on.err" && \
     grep -q "IRIS_DECODE_RING=1 unavailable: DFlash active" "$BASE/df_on.err" && \
     diff <(grep -vE '^(TIMINGS|LOAD)' "$BASE/df_off.out") <(grep -vE '^(TIMINGS|LOAD)' "$BASE/df_on.out") > /dev/null; then
    pass=$((pass+1)); echo "  PASS dflash arm: unavailable(DFlash active), legacy fallback bit-exact"
  else
    note_fail "dflash arm fail-closed/bit-exact"; tail -3 "$BASE/df_on.err"
  fi
else
  echo "  SKIP dflash arm (models/iris/dflash-q8.iris absent)"
fi

echo "== 7. iris-serve greedy decode bit-exact (2 requests sharing a prefix) =="
SERVE_PIDS=""
serve_cleanup() {
  for pid in $SERVE_PIDS; do
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  SERVE_PIDS=""
}
serve_arm() { # arm port
  local arm="$1" port="$2"
  local envargs=()
  if [ "$arm" = on ]; then envargs=(IRIS_DECODE_RING=1 IRIS_GREEDY_GPU_ARGMAX=1);
  else envargs=(-u IRIS_DECODE_RING IRIS_GREEDY_GPU_ARGMAX=1); fi
  env "${envargs[@]}" ./build/iris-serve --model "$MODEL" --tokenizer "$TOK" --host 127.0.0.1 --port "$port" \
      > "$BASE/serve_${arm}.stdout" 2> "$BASE/serve_${arm}.stderr" &
  SERVE_PIDS="$SERVE_PIDS $!"
  local ready=0
  for _ in $(seq 1 600); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then ready=1; break; fi
    sleep 0.2
  done
  if [ "$ready" != 1 ]; then echo "  FAIL serve $arm not ready"; return 1; fi
  local body='{"model":"nemotron-q4","messages":[{"role":"user","content":"Write a haiku about rain."}],"temperature":0,"max_tokens":24}'
  local body2='{"model":"nemotron-q4","messages":[{"role":"user","content":"Write a haiku about rain."}],"temperature":0,"max_tokens":16}'
  curl -sS --max-time 120 -X POST "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d "$body"  > "$BASE/serve_${arm}_1.json"
  curl -sS --max-time 120 -X POST "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d "$body2" > "$BASE/serve_${arm}_2.json"
  jq -S '{content:.choices[0].message.content, finish:.choices[0].finish_reason, usage:.usage}' "$BASE/serve_${arm}_1.json" > "$BASE/serve_${arm}_1.norm"
  jq -S '{content:.choices[0].message.content, finish:.choices[0].finish_reason, usage:.usage}' "$BASE/serve_${arm}_2.json" > "$BASE/serve_${arm}_2.norm"
  return 0
}
if serve_arm off 18091 && serve_arm on 18092; then
  serve_cleanup
  if [ ! -s "$BASE/serve_on_1.norm" ] || [ ! -s "$BASE/serve_on_2.norm" ]; then
    note_fail "serve response missing content"; tail -5 "$BASE/serve_on.stderr"
  elif grep -q "IRIS_DECODE_RING=1 active" "$BASE/serve_off.stderr"; then
    note_fail "serve active log on flag-off arm"
  elif ! grep -q "IRIS_DECODE_RING=1 active" "$BASE/serve_on.stderr"; then
    note_fail "serve missing active log on flag-on arm"; tail -5 "$BASE/serve_on.stderr"
  elif diff "$BASE/serve_off_1.norm" "$BASE/serve_on_1.norm" > /dev/null && \
       diff "$BASE/serve_off_2.norm" "$BASE/serve_on_2.norm" > /dev/null; then
    pass=$((pass+1))
    echo "  PASS serve 2 requests: content/finish_reason/usage identical (bit-exact)"
  else
    note_fail "serve response mismatch (off vs on)"; diff "$BASE/serve_off_1.norm" "$BASE/serve_on_1.norm" | head -8
  fi
else
  serve_cleanup
  note_fail "serve arms failed to start"
fi

echo "== 8. paired T=1 decode perf (IRIS_GREEDY_GPU_ARGMAX=1, n-predict 96, alternating off/on) =="
if [ "${IRIS_DECODE_RING_SKIP_PERF:-0}" = "1" ]; then
  echo "  SKIP perf section (IRIS_DECODE_RING_SKIP_PERF=1)"
else
  # Wait for a quiet GPU window: co-tenant iris-run/iris-serve processes halve the
  # bandwidth-bound per-token speed and would pollute the paired comparison.
  # Each pair is only accepted when no co-tenant iris-run/iris-serve process is seen
  # before or after either arm AND both arms report a clean-window gen_tps; otherwise
  # the pair is retried (contaminated pairs are discarded, never averaged in).
  gpu_busy() { ps -eo comm= | grep -xE 'iris-run|iris-serve' | wc -l; }
  wait_quiet() { # returns 1 if a quiet window could not be found within QUIET_WAIT_SEC
    local waited=0
    while [ "$(gpu_busy)" -ne 0 ]; do
      if [ "$waited" -ge "$QUIET_WAIT_SEC" ]; then return 1; fi
      [ "$waited" -eq 0 ] && echo "  waiting for quiet GPU window (other iris-run/iris-serve active)..."
      sleep 3; waited=$((waited+3))
    done
    return 0
  }
  TPROMPT="Write a detailed product review of a budget mechanical keyboard: build quality, typing sound, software, and whether you would recommend it after six months of daily use. Be specific and opinionated."
  perf_arm() { # arm idx -> echoes "gen_ms gen_tps" or empty
    local arm="$1" idx="$2" tries=0
    while [ $tries -lt 2 ]; do
      local eargs=()
      if [ "$arm" = on ]; then eargs=(IRIS_DECODE_RING=1 IRIS_GREEDY_GPU_ARGMAX=1);
      else eargs=(-u IRIS_DECODE_RING IRIS_GREEDY_GPU_ARGMAX=1); fi
      env "${eargs[@]}" ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --chat-user "$TPROMPT" \
          --temp 0 --repeat-penalty 1 --n-predict 96 --ignore-eos 1 \
          > "$BASE/perf_${arm}_${idx}.out" 2> "$BASE/perf_${arm}_${idx}.err"
      local line
      line=$(grep -o 'gen_ms=[0-9.]* gen_tps=[0-9.]*' "$BASE/perf_${arm}_${idx}.out" | head -1)
      if [ -n "$line" ]; then echo "$line"; return 0; fi
      tries=$((tries+1)); sleep 2
    done
    return 1
  }
  : > "$BASE/perf_pairs.txt"
  clean_pairs=0
  for r in $(seq 1 "$PERF_PAIRS"); do
    attempt=0; pair_ok=0
    while [ $pair_ok -eq 0 ] && [ $attempt -lt 6 ]; do
      attempt=$((attempt+1))
      if ! wait_quiet; then echo "  pair $r attempt $attempt: quiet GPU window unavailable after ${QUIET_WAIT_SEC}s, retrying"; continue; fi
      if [ $((r % 2)) -eq 1 ]; then order=(off on); else order=(on off); fi
      declare -A R
      contaminated=0
      for arm in "${order[@]}"; do
        [ "$(gpu_busy)" -ne 0 ] && contaminated=1
        line=$(perf_arm "$arm" "${r}_${attempt}") || { contaminated=1; continue; }
        R[$arm]="$line"
        [ "$(gpu_busy)" -ne 0 ] && contaminated=1
      done
      if [ -n "${R[off]:-}" ] && [ -n "${R[on]:-}" ] && [ $contaminated -eq 0 ]; then
        off_ms=$(echo "${R[off]}" | sed 's/gen_ms=\([0-9.]*\).*/\1/')
        off_tps=$(echo "${R[off]}" | sed 's/.*gen_tps=\([0-9.]*\)/\1/')
        on_ms=$(echo "${R[on]}" | sed 's/gen_ms=\([0-9.]*\).*/\1/')
        on_tps=$(echo "${R[on]}" | sed 's/.*gen_tps=\([0-9.]*\)/\1/')
        # Reject arms with implausibly low tps (mid-run co-tenant contention that
        # started and finished inside one run; clean-window gen_tps is ~23-26 t/s).
        if awk -v a="$off_tps" -v b="$on_tps" 'BEGIN{exit !(a>=19.0 && b>=19.0)}'; then
          echo "$r $off_ms $off_tps $on_ms $on_tps" >> "$BASE/perf_pairs.txt"
          echo "  clean pair $r: off ${off_tps} t/s (${off_ms} ms)  on ${on_tps} t/s (${on_ms} ms)"
          clean_pairs=$((clean_pairs+1)); pair_ok=1
        else
          echo "  pair $r attempt $attempt: rejected slow/contended arm (off=${off_tps} on=${on_tps} t/s)"
        fi
      else
        echo "  pair $r attempt $attempt: contaminated by co-tenant iris-run/iris-serve, retrying"
      fi
      unset R
    done
    if [ $pair_ok -eq 0 ]; then echo "  pair $r: no clean pair obtained"; fi
  done
  "$PY" - "$BASE/perf_pairs.txt" <<'PY'
import sys, statistics
rows = []
for ln in open(sys.argv[1]):
    p = ln.split()
    if len(p) == 5:
        rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
if len(rows) < 2:
    print(f"  FAIL perf: only {len(rows)} valid paired rounds")
    sys.exit(1)
off_tps = [r[2] for r in rows]
on_tps  = [r[4] for r in rows]
ratios  = [100.0 * (r[4] / r[2] - 1.0) for r in rows]
med_off = statistics.median(off_tps)
med_on  = statistics.median(on_tps)
med_ratio = statistics.median(ratios)
med_ms_off = statistics.median([r[1] for r in rows]) / 96.0
med_ms_on  = statistics.median([r[3] for r in rows]) / 96.0
print(f"  rounds={len(rows)}  median off={med_off:.2f} t/s ({med_ms_off:.2f} ms/tok)  on={med_on:.2f} t/s ({med_ms_on:.2f} ms/tok)")
print(f"  paired ratio per round (%): " + ", ".join(f"{x:+.2f}" for x in ratios))
print(f"  paired median delta={med_ratio:+.2f}%  (median-tps ratio={100.0*(med_on/med_off-1.0):+.2f}%)  avg saved={med_ms_off - med_ms_on:+.2f} ms/tok")
if med_off < 18.0:
    print(f"  NOTE GPU contention: median off gen_tps={med_off:.2f} < ~22.6 clean reference; delta advisory")
threshold = 3.0
if med_ratio >= threshold:
    print(f"  PASS perf: paired median delta {med_ratio:+.2f}% >= {threshold:.1f}% threshold")
    sys.exit(0)
print(f"  PERF SHORTFALL (honest): paired median delta {med_ratio:+.2f}% < {threshold:.1f}% threshold")
sys.exit(1)
PY
  if [ $? -eq 0 ]; then pass=$((pass+1)); else fails=$((fails+1)); fi
fi

echo "== summary =="
if [ "$fails" -eq 0 ]; then
  echo "DECODE_RING_GATE PASS (checks passed=$pass fails=0)"
  exit 0
fi
echo "DECODE_RING_GATE FAIL (checks passed=$pass fails=$fails)"
exit 1
