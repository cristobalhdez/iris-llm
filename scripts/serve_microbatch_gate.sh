#!/usr/bin/env bash
# Durable gate for Wave13-A opt-in continuous micro-batched decode
# (IRIS_SERVE_MICROBATCH=1, B=2..4) in iris-serve.
#
# Verifies:
#   1. B=1 output bit-exact vs baseline (IRIS_SERVE_MICROBATCH=0): identical
#      content, finish_reason, completion_tokens.
#   2. Mutual-exclusion guard with IRIS_SERVE_DFLASH=1 and prefix reuse disabled.
#   3. KV-arena fit guard log/health fields present (effective B=4 at <=512 ctx).
#   4. Concurrent B=2 and B=4 requests (>=64 decode steps each): every slot's
#      output matches its standalone single-request execution and is deterministic
#      across 2 runs (different prompt lengths -> catches cross-slot KV overwrite).
#   5. Aggregate tok/s report at B=1, B=2, B=4; requires >=1.3x @B=2 and >=1.6x @B=4.
#   6. Companion gates: scripts/serve_smoke_gate.sh and scripts/d3_gate_oob.sh.
#
# Ports 8081/8082/4100/8005 are production and never touched here.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags so every arm starts deterministic.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

HOST=${IRIS_SERVE_HOST:-127.0.0.1}
PORT=${IRIS_MICROBATCH_PORT:-18085}
MODEL=${IRIS_SERVE_MODEL:-models/iris/nemotron-q4.iris}
TOKENIZER=${IRIS_SERVE_TOKENIZER:-models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json}
MAXSEQ=${IRIS_MICROBATCH_MAXSEQ:-512}
BASE="$WS/logs/serve_microbatch_gate"
rm -rf "$BASE"
mkdir -p "$BASE"

case "$PORT" in
  8081|8082|4100|8005|0) echo "FAIL refusing forbidden port $PORT" >&2; exit 1 ;;
esac
case "$HOST" in
  127.0.0.1) ;;
  *) echo "FAIL gate binds loopback 127.0.0.1 only (got $HOST)" >&2; exit 1 ;;
esac

if [ ! -x ./build/iris-serve ]; then
  echo "FAIL missing ./build/iris-serve (run: cmake -S . -B build -G Ninja && ninja -C build)" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then echo "FAIL missing model $MODEL" >&2; exit 1; fi
if [ ! -f "$TOKENIZER" ]; then echo "FAIL missing tokenizer $TOKENIZER" >&2; exit 1; fi

SERVE_PID=""
cleanup() {
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
    for _ in $(seq 1 80); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 0.1; done
    kill -KILL "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_server() { # $1=tag, rest=env assignments
  local tag=$1; shift
  local out="$BASE/${tag}.stdout" err="$BASE/${tag}.stderr"
  env "$@" ./build/iris-serve --model "$MODEL" --tokenizer "$TOKENIZER" \
    --host "$HOST" --port "$PORT" --max-seq "$MAXSEQ" >"$out" 2>"$err" &
  SERVE_PID=$!
  local ready=0
  for _ in $(seq 1 800); do
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then
      echo "FAIL server $tag exited before ready" >&2
      tail -30 "$err" >&2 || true
      exit 1
    fi
    if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >"$BASE/${tag}_health.json" 2>/dev/null; then
      ready=1; break
    fi
    sleep 0.2
  done
  if [ "$ready" != 1 ]; then
    echo "FAIL server $tag did not become ready" >&2
    tail -30 "$err" >&2 || true
    exit 1
  fi
  echo "server $tag ready (pid=$SERVE_PID)"
}

stop_server() { # $1=tag
  local tag=$1
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
    local rc=0
    wait "$SERVE_PID" 2>/dev/null || rc=$?
    if [ "$rc" != 0 ]; then echo "FAIL server $tag exit rc=$rc (expected clean 0)" >&2; return 1; fi
  fi
  SERVE_PID=""
  grep -q "SERVE_SHUTDOWN" "$BASE/${tag}.stderr" || { echo "FAIL missing SERVE_SHUTDOWN in $tag" >&2; return 1; }
}

health_get() { curl -fsS --max-time 5 "http://$HOST:$PORT/health"; }
canon() { # $1=resp.json $2=out
  jq -S '{content: .choices[0].message.content, finish: .choices[0].finish_reason,
          n: .usage.completion_tokens, prompt: .usage.prompt_tokens}' "$1" > "$2"
}

# ---- Build 4 diverse prompts (different token lengths, >=64 greedy steps) ----
python3 - "$BASE" <<'PY'
import json, sys, os
base = sys.argv[1]
sysmsg = [
    "You are a helpful assistant. Answer in detail.",
    "You are a terse engineer. Answer directly.",
    "You are a helpful assistant. Reply with plain facts.",
    "You are a concise scientist. Use short sentences.",
]
user = [
    "Count slowly from 1 to 100, one number per line.",
    "List the planets of the solar system in order from the Sun.",
    "Explain briefly how a bicycle chain transmits power from the pedals to the rear wheel.",
    "Describe why the sky appears blue during the day and red at sunset.",
]
for i, (s, u) in enumerate(zip(sysmsg, user), 1):
    body = {
        "model": "nemotron-q4",
        "messages": [{"role": "system", "content": s}, {"role": "user", "content": u}],
        "max_tokens": 64, "temperature": 0.0, "top_k": 1, "seed": 1234,
        "stream": False,
    }
    with open(os.path.join(base, f"req{i}.json"), "w") as f:
        json.dump(body, f)
PY

REQ=("$BASE/req1.json" "$BASE/req2.json" "$BASE/req3.json" "$BASE/req4.json")

# ---- Baseline server (IRIS_SERVE_MICROBATCH unset => OFF) ----
start_server base
hb=$(health_get)
echo "$hb" | jq -e '.microbatch_enabled == null' >/dev/null 2>&1 || true
python3 scripts/serve_microbatch_client.py "$HOST" "$PORT" "$BASE/base_b1" "${REQ[0]}"
canon "$BASE/base_b1/resp_0.json" "$BASE/base_b1.canon"
stop_server base

# ---- Micro-batch server; also pass IRIS_SERVE_DFLASH=1 to exercise the guard ----
start_server mb IRIS_SERVE_MICROBATCH=1 IRIS_SERVE_DFLASH=1
grep -q "IRIS_SERVE_MICROBATCH=1 conflicts with IRIS_SERVE_DFLASH=1" "$BASE/mb.stderr" || {
  echo "FAIL mutual-exclusion conflict guard message missing" >&2; exit 1; }
grep -q "IRIS_SERVE_MICROBATCH=1 active" "$BASE/mb.stderr" || {
  echo "FAIL IRIS_SERVE_MICROBATCH=1 active line missing" >&2; exit 1; }
grep -q "prefix_reuse=0 serve_dflash=0 microbatch=1" "$BASE/mb.stderr" || {
  echo "FAIL prefix reuse / dflash guard flags wrong" >&2; exit 1; }
grep -q "q4 wmma16 prefetch selftest PASS; dispatch enabled" "$BASE/mb.stderr" || {
  echo "FAIL small-T WMMA16 prefetch not enabled for micro-batch" >&2; exit 1; }
health_get | jq -e '.microbatch_enabled == true and .microbatch_max >= 1 and .microbatch_guard_fallback == false and .dflash_enabled == false' >/dev/null || {
  echo "FAIL health microbatch/dflash flags" >&2; exit 1; }
echo "$(grep 'IRIS_SERVE_MICROBATCH=1 active' "$BASE/mb.stderr" | tail -1)"

# ---- B=1: bit-exact vs baseline ----
python3 scripts/serve_microbatch_client.py "$HOST" "$PORT" "$BASE/mb_b1" "${REQ[0]}"
canon "$BASE/mb_b1/resp_0.json" "$BASE/mb_b1.canon"
if ! cmp -s "$BASE/base_b1.canon" "$BASE/mb_b1.canon"; then
  echo "FAIL B=1 output not bit-exact vs baseline" >&2
  diff -u "$BASE/base_b1.canon" "$BASE/mb_b1.canon" >&2 || true
  exit 1
fi
n1=$(jq -r '.usage.completion_tokens' "$BASE/mb_b1/resp_0.json")
if [ "$n1" -lt 64 ]; then echo "FAIL B=1 completion_tokens=$n1 < 64" >&2; exit 1; fi
echo "PASS B=1 bit-exact vs baseline (completion_tokens=$n1)"

# ---- Standalone executions for prompts 1..4 (req1 mb_b1 reused) ----
cp -r "$BASE/mb_b1" "$BASE/solo_1"
for i in 2 3 4; do
  python3 scripts/serve_microbatch_client.py "$HOST" "$PORT" "$BASE/solo_$i" "${REQ[$((i-1))]}"
done
for i in 1 2 3 4; do
  canon "$BASE/solo_$i/resp_0.json" "$BASE/solo_$i.canon"
  ni=$(jq -r '.usage.completion_tokens' "$BASE/solo_$i/resp_0.json")
  if [ "$ni" -lt 64 ]; then echo "FAIL solo $i completion_tokens=$ni < 64" >&2; exit 1; fi
done

check_set() { # $1=dir $2=count $3=label
  local dir=$1 cnt=$2 label=$3
  for i in $(seq 1 "$cnt"); do
    local r="$dir/resp_$((i-1)).json"
    local n; n=$(jq -r '.usage.completion_tokens' "$r")
    if [ "$n" -lt 64 ]; then echo "FAIL $label slot $i completion_tokens=$n < 64" >&2; return 1; fi
    canon "$r" "$dir.canon_$i"
    if ! cmp -s "$BASE/solo_$i.canon" "$dir.canon_$i"; then
      echo "FAIL $label slot $i output != standalone execution" >&2
      diff -u "$BASE/solo_$i.canon" "$dir.canon_$i" >&2 || true
      return 1
    fi
  done
}

# ---- B=2 concurrent, two deterministic runs ----
python3 scripts/serve_microbatch_client.py "$HOST" "$PORT" "$BASE/conc2_run1" "${REQ[0]}" "${REQ[1]}"
maxb2=$(health_get | jq -r '.microbatch_max_batch_seen')
if [ "$maxb2" -lt 2 ]; then echo "FAIL B=2 did not batch (max_batch_seen=$maxb2)" >&2; exit 1; fi
python3 scripts/serve_microbatch_client.py "$HOST" "$PORT" "$BASE/conc2_run2" "${REQ[0]}" "${REQ[1]}"
check_set "$BASE/conc2_run1" 2 "B=2 run1"
check_set "$BASE/conc2_run2" 2 "B=2 run2"
for i in 1 2; do cmp -s "$BASE/conc2_run1.canon_$i" "$BASE/conc2_run2.canon_$i" || {
  echo "FAIL B=2 slot $i nondeterministic across 2 runs" >&2; exit 1; }; done
echo "PASS B=2 concurrent outputs match standalone, deterministic, no cross-slot KV overwrite"

# ---- B=4 concurrent, two deterministic runs ----
python3 scripts/serve_microbatch_client.py "$HOST" "$PORT" "$BASE/conc4_run1" "${REQ[@]}"
maxb4=$(health_get | jq -r '.microbatch_max_batch_seen')
if [ "$maxb4" -lt 4 ]; then echo "FAIL B=4 did not batch (max_batch_seen=$maxb4)" >&2; exit 1; fi
python3 scripts/serve_microbatch_client.py "$HOST" "$PORT" "$BASE/conc4_run2" "${REQ[@]}"
check_set "$BASE/conc4_run1" 4 "B=4 run1"
check_set "$BASE/conc4_run2" 4 "B=4 run2"
for i in 1 2 3 4; do cmp -s "$BASE/conc4_run1.canon_$i" "$BASE/conc4_run2.canon_$i" || {
  echo "FAIL B=4 slot $i nondeterministic across 2 runs" >&2; exit 1; }; done
echo "PASS B=4 concurrent outputs match standalone, deterministic, no cross-slot KV overwrite"

health_get > "$BASE/health_final.json"
jq -e '.microbatch_batches > 0 and .microbatch_max_batch_seen == 4' "$BASE/health_final.json" >/dev/null || {
  echo "FAIL final health telemetry" >&2; exit 1; }
stop_server mb

# ---- Aggregate tok/s report + scaling assertions ----
python3 - "$BASE" "$WS/logs/serve_microbatch_gate_report.txt" <<'PY'
import json, os, sys
base, report_path = sys.argv[1], sys.argv[2]

def load_set(d, count):
    res = json.load(open(os.path.join(d, "result.json")))
    toks = 0
    dec_ms = 0.0
    dec_sum_tps = 0.0
    for i in range(count):
        r = json.load(open(os.path.join(d, f"resp_{i}.json")))
        toks += int(r["usage"]["completion_tokens"])
        t = r.get("timings", {})
        dec_ms = max(dec_ms, float(t.get("decode_ms", 0.0)))
        dec_sum_tps += float(t.get("decode_tokens_per_second", 0.0))
    wall = float(res["wall_s"])
    return {
        "tokens": toks,
        "wall_s": wall,
        "agg_tps_wall": toks / wall if wall > 0 else 0.0,
        "decode_span_s": dec_ms / 1000.0,
        "agg_tps_decode": toks / (dec_ms / 1000.0) if dec_ms > 0 else 0.0,
        "sum_decode_tps": dec_sum_tps,
    }

sets = {
    1: load_set(os.path.join(base, "mb_b1"), 1),
    2: load_set(os.path.join(base, "conc2_run1"), 2),
    4: load_set(os.path.join(base, "conc4_run1"), 4),
}
lines = ["IRIS_SERVE_MICROBATCH aggregate decode throughput report"]
for b in (1, 2, 4):
    s = sets[b]
    lines.append(
        f"B={b} tokens={s['tokens']} wall={s['wall_s']:.3f}s "
        f"agg_tok_s(wall)={s['agg_tps_wall']:.3f} "
        f"decode_span={s['decode_span_s']:.3f}s "
        f"agg_tok_s(decode_span)={s['agg_tps_decode']:.3f} "
        f"sum(client_decode_tps)={s['sum_decode_tps']:.3f}")
r2 = sets[2]["agg_tps_wall"] / sets[1]["agg_tps_wall"]
r4 = sets[4]["agg_tps_wall"] / sets[1]["agg_tps_wall"]
r2d = sets[2]["agg_tps_decode"] / sets[1]["agg_tps_decode"]
r4d = sets[4]["agg_tps_decode"] / sets[1]["agg_tps_decode"]
lines.append(f"speedup_wall: B2={r2:.3f}x B4={r4:.3f}x (target >=1.30x @B=2, >=1.60x @B=4)")
lines.append(f"speedup_decode_span: B2={r2d:.3f}x B4={r4d:.3f}x")
text = "\n".join(lines) + "\n"
open(report_path, "w").write(text)
print(text, end="")
if r2 < 1.30:
    print(f"FAIL B=2 aggregate speedup {r2:.3f}x < 1.30x", file=sys.stderr)
    sys.exit(1)
if r4 < 1.60:
    print(f"FAIL B=4 aggregate speedup {r4:.3f}x < 1.60x", file=sys.stderr)
    sys.exit(1)
PY
if [ $? -ne 0 ]; then exit 1; fi
echo "PASS aggregate throughput scaling (B=2 >=1.3x, B=4 >=1.6x at ${MAXSEQ} ctx)"

# ---- Companion gates: smoke + OOB (iris-run default untouched) ----
echo "=== running scripts/serve_smoke_gate.sh ==="
bash scripts/serve_smoke_gate.sh > "$BASE/serve_smoke_gate.log" 2>&1 || {
  rc=$?; echo "FAIL scripts/serve_smoke_gate.sh rc=$rc" >&2; tail -40 "$BASE/serve_smoke_gate.log" >&2; exit 1; }
tail -5 "$BASE/serve_smoke_gate.log"
echo "PASS scripts/serve_smoke_gate.sh"

echo "=== running scripts/d3_gate_oob.sh ==="
if [ ! -f logs/d3_multi5_tokens.txt ] || [ ! -f logs/d3_chat_tokens.txt ]; then
  for f in logs/d3_multi5_tokens.txt logs/d3_chat_tokens.txt; do
    if [ ! -f "$f" ] && [ -f "$WS/../../$f" ]; then cp "$WS/../../$f" "$f"; fi
  done
fi
mkdir -p "$BASE/d3tmp"
GT="$BASE/d3tmp" GATE_TMP="$BASE/d3tmp" bash scripts/d3_gate_oob.sh > "$BASE/d3_gate_oob.log" 2>&1 || {
  rc=$?; echo "FAIL scripts/d3_gate_oob.sh rc=$rc" >&2; tail -40 "$BASE/d3_gate_oob.log" >&2; exit 1; }
tail -5 "$BASE/d3_gate_oob.log"
echo "PASS scripts/d3_gate_oob.sh (iris-run default untouched)"

echo "SERVE_MICROBATCH_GATE PASS"
