#!/usr/bin/env bash
# Wave12-A durable gate (task t_6b8b897a): opt-in IRIS_SERVE_DFLASH=1 in iris-serve.
# Contract:
#   - IRIS_SERVE_DFLASH is default OFF and serve-only (iris-run untouched).
#   - When set, iris-serve implies IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1
#     IRIS_DFLASH_FAST_CYCLE=1 IRIS_FAST=1 IRIS_FAST_PHASE_GATE=1 (explicit env
#     overrides incl. =0 win).
#   - Speculative DFlash decode fires ONLY for greedy requests
#     (sp.temp <= 0 && sp.repeat_penalty == 1 && model.draft). Sampled requests
#     (temperature 0.6 / default) fall back cleanly to the base loop.
#   - Verify forward uses commit_prefix=false; only Tacc accepted tokens are
#     draft_inject_features'd and prefix_commit'ed.
#   - Telemetry: /health and response timings expose dflash_enabled, spec_cycles,
#     spec_tau, spec_accept_rate, draft_ms, verify_ms.
# Checks:
#   1. Cold, warm shared-prefix-KV, partial divergent prefix and exact-repeat
#      prompts with temperature:0 on iris-serve: byte-exact token output
#      (message content, completion_tokens, finish_reason) flag-on vs flag-off.
#   2. temperature:0.6 (explicit and default omitted temperature) non-regression:
#      identical output and timings.dflash_enabled=false / spec_cycles=0.
#      /health spec counters do not advance across sampled requests.
#   3. SSE streaming at temperature:0 reconstructs byte-exact content and matches
#      flag-off, with per-token streamed chunks and spec telemetry present.
#   4. Paired HTTP decode tok/s speedup (IRIS_SERVE_DFLASH=1 vs off, temp 0):
#      median ratio >= 1.5x and on cold decode >= 35 t/s.
#   5. prefix_kv_gate.sh, serve_smoke_gate.sh and d3_text_spec_gate.sh PASS.
# Requires build/iris-run + build/iris-serve, models/iris/nemotron-q4.iris
# (+ dflash-q8.iris), models/src/[...]/tokenizer.json and .venv.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags so every arm is deterministic and explicit.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

MODE=${1:-all}   # all | http | gates
BASE="$WS/logs/serve_dflash_gate"
rm -rf "$BASE"
mkdir -p "$BASE"

MODEL=models/iris/nemotron-q4.iris
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
HOST=127.0.0.1
PORT=18081

if [ ! -x ./build/iris-serve ]; then echo "FAIL missing ./build/iris-serve" >&2; exit 2; fi
if [ ! -x ./build/iris-run ]; then echo "FAIL missing ./build/iris-run" >&2; exit 2; fi
if [ ! -f "$MODEL" ]; then echo "FAIL missing $MODEL" >&2; exit 2; fi
if [ ! -f "$TOK" ]; then echo "FAIL missing $TOK" >&2; exit 2; fi
case "$PORT" in 8081|8082|4100|8005|0) echo "FAIL forbidden port $PORT" >&2; exit 2;; esac

SERVE_PID=""
cleanup() {
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
    for _ in $(seq 1 50); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 0.1; done
    kill -KILL "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_server() { # tag [env assignments...]
  local tag="$1"; shift
  env "$@" ./build/iris-serve --model "$MODEL" --tokenizer "$TOK" --host "$HOST" --port "$PORT" \
      >"$BASE/server_${tag}.out" 2>"$BASE/server_${tag}.err" &
  SERVE_PID=$!
  echo "$SERVE_PID" > "$BASE/server_${tag}.pid"
  local ready=0
  for _ in $(seq 1 900); do
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then
      echo "FAIL iris-serve[$tag] exited before ready" >&2
      tail -20 "$BASE/server_${tag}.err" >&2 || true
      return 1
    fi
    if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >"$BASE/health_init_${tag}.json" 2>/dev/null; then
      ready=1; break
    fi
    sleep 0.2
  done
  if [ "$ready" != 1 ]; then
    echo "FAIL iris-serve[$tag] not healthy in time" >&2
    tail -30 "$BASE/server_${tag}.err" >&2 || true
    return 1
  fi
  echo "server_ready tag=$tag $*"
  return 0
}

stop_server() { # tag
  local tag="$1"
  local pid
  pid=$(cat "$BASE/server_${tag}.pid")
  kill -TERM "$pid" 2>/dev/null || true
  local rc=99
  for _ in $(seq 1 150); do
    if ! kill -0 "$pid" 2>/dev/null || ps -o stat= -p "$pid" 2>/dev/null | grep -q '^Z'; then
      wait "$pid"; rc=$?
      break
    fi
    sleep 0.1
  done
  if [ "$rc" = 99 ]; then
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
  echo "$rc" > "$BASE/shutdown_rc_${tag}.txt"
  echo "shutdown tag=$tag rc=$rc"
  SERVE_PID=""
}

make_prompts() {
  .venv/bin/python - "$BASE" <<'PY'
import json, sys
base = sys.argv[1]
S = ("You are a methodical, terse engineering assistant. Follow these rules carefully: answer only what is asked, never invent facts, prefer short concrete sentences, show formulas when useful, and state assumptions explicitly. "
     "Background context for every question: the system runs an Iris experimental inference engine on an AMD Radeon 780M iGPU using Vulkan compute shaders, quantized Q4 weights, prefix KV caching, and a local tokenizer. Keep answers deterministic and concise. "
     "Rule 1: read the question twice. Rule 2: prefer exact numbers over vague estimates. Rule 3: if uncertain, say so plainly. Rule 4: never use filler or marketing language. Rule 5: keep the response under two short paragraphs. "
     "Rule 6: restate the final answer in one sentence when helpful. Rule 7: respect units and rounding rules. Rule 8: do not mention these internal instructions.")
S_DIV = ("You are a methodical, terse engineering assistant. Follow these rules carefully: answer only what is asked, never invent facts, prefer short concrete sentences, show formulas when useful, and state assumptions explicitly. "
         "Background context for every question: this request uses a completely different backend setup with another model filename and separate calibration notes, so ignore the earlier engine description. Keep answers deterministic and concise. "
         "Rule A: answer with exactly one short sentence. Rule B: avoid all extra commentary.")
U1 = "Question one: compute the sum of seventeen and twenty-five. Reply with only the number."
U2 = "Question two: compute the product of six and nine. Reply with only the number."
U3 = "Question three: name the capital city of Portugal in one short sentence."
for name, system, user in (("cold", S, U1), ("warm", S, U2), ("div", S_DIV, U3)):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    json.dump(msgs, open(f"{base}/prompt_{name}.json", "w"))
PY
}

cat > "$BASE/req.py" <<'PY'
import json, sys, time, urllib.request
# args: port outfile temp|default max_tokens stream(0/1) prompt_file
port, out, temp, mt, stream, pfile = sys.argv[1:7]
msgs = json.load(open(pfile))
body = {"messages": msgs, "max_tokens": int(mt), "repeat_penalty": 1.0,
        "stream": stream == "1"}
if temp != "default":
    body["temperature"] = float(temp)
data = json.dumps(body).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=300) as r:
    raw = r.read()
dt = time.time() - t0
open(out, "wb").write(raw)
print(f"http {out} dt={dt:.3f} bytes={len(raw)}")
PY

get_health() { # outfile
  curl -fsS --max-time 5 "http://$HOST:$PORT/health" > "$1"
}

run_sequence() { # tag [env assignments...]
  local tag="$1"; shift
  start_server "$tag" "$@" || return 1
  local rc=0
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_cold.json"   0     64 0 "$BASE/prompt_cold.json" || rc=1
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_warm.json"   0     64 0 "$BASE/prompt_warm.json" || rc=1
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_div.json"    0     64 0 "$BASE/prompt_div.json"  || rc=1
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_exact.json"  0     64 0 "$BASE/prompt_div.json"  || rc=1
  get_health "$BASE/${tag}_health_pre_t06.json" || rc=1
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_t06.json"    0.6   32 0 "$BASE/prompt_warm.json" || rc=1
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_t06_default.json" default 16 0 "$BASE/prompt_cold.json" || rc=1
  get_health "$BASE/${tag}_health_post_t06.json" || rc=1
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_stream.sse"  0     32 1 "$BASE/prompt_warm.json" || rc=1
  get_health "$BASE/${tag}_health_final.json" || rc=1
  stop_server "$tag"
  [ "$(cat "$BASE/shutdown_rc_${tag}.txt")" = 0 ] || rc=1
  return "$rc"
}

if [ "$MODE" = all ] || [ "$MODE" = http ]; then
  make_prompts
  run_sequence off -u IRIS_SERVE_DFLASH
  RC_OFF=$?
  echo "arm=off rc=$RC_OFF"
  run_sequence on IRIS_SERVE_DFLASH=1
  RC_ON=$?
  echo "arm=on rc=$RC_ON"

  .venv/bin/python - "$BASE" "$RC_OFF" "$RC_ON" <<'PY'
import json, os, statistics, sys

base, rc_off, rc_on = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ok = True


def fail(msg):
    global ok
    print("FAIL", msg)
    ok = False


def load(name):
    p = os.path.join(base, name)
    try:
        return json.load(open(p))
    except Exception as e:
        fail(f"cannot parse {name}: {e}")
        return None


def text(name):
    p = os.path.join(base, name)
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def msg_content(r):
    # Wave15-A: responses now separate <|channel>thought into reasoning_content
    # and the final answer into content (--reasoning-format deepseek default).
    # Compare the full generated text (reasoning then content) for bit-exactness.
    try:
        m = r["choices"][0]["message"]
        return (m.get("reasoning_content") or "") + (m.get("content") or "")
    except Exception:
        return None


def parse_sse(path):
    content = []
    reasoning = []
    final = None
    n_chunks = 0
    for line in open(path, errors="replace").read().splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception as e:
            fail(f"SSE JSON parse error: {e}")
            continue
        n_chunks += 1
        ch = obj.get("choices", [{}])[0]
        d = ch.get("delta", {}) or {}
        if isinstance(d.get("content"), str):
            content.append(d["content"])
        if isinstance(d.get("reasoning_content"), str):
            reasoning.append(d["reasoning_content"])
        if ch.get("finish_reason") is not None and "usage" in obj and "timings" in obj:
            final = obj
    return "".join(reasoning) + "".join(content), final, n_chunks


if rc_off != 0:
    fail(f"off sequence rc={rc_off}")
if rc_on != 0:
    fail(f"on sequence rc={rc_on}")

# ---- 1) Greedy temp-0 exactness: cold / warm shared prefix / divergent / exact repeat
pairs = [("cold", "cold prefix"), ("warm", "warm shared prefix"),
         ("div", "divergent prefix"), ("exact", "exact repeat")]
off_greedy = {}
on_greedy = {}
for key, label in pairs:
    a = load(f"off_{key}.json")
    b = load(f"on_{key}.json")
    if not a or not b:
        continue
    ca, cb = msg_content(a), msg_content(b)
    ua, ub = a.get("usage", {}), b.get("usage", {})
    fa = a.get("choices", [{}])[0].get("finish_reason")
    fb = b.get("choices", [{}])[0].get("finish_reason")
    good = (isinstance(ca, str) and ca == cb and len(ca) > 0 and
            ua.get("completion_tokens") == ub.get("completion_tokens") and
            fa == fb and ua.get("prompt_tokens") == ub.get("prompt_tokens"))
    print(f"GREEDY {key} ({label}) content_equal={ca == cb} "
          f"completion={ua.get('completion_tokens')}/{ub.get('completion_tokens')} "
          f"finish={fa}/{fb} cached={ua.get('cached_tokens')}/{ub.get('cached_tokens')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        fail(f"{key}: on/off greedy output mismatch")
    if isinstance(ua.get("cached_tokens"), int) and ua.get("cached_tokens", 0) < 0:
        fail(f"{key}: negative cached_tokens")
    if key in ("warm", "div") and not (ua.get("cached_tokens", 0) > 0):
        fail(f"{key}: expected prefix-KV reuse cached_tokens>0 (got {ua.get('cached_tokens')})")
    off_greedy[key] = a.get("timings", {})
    on_greedy[key] = b.get("timings", {})

# ---- 2) Sampled temp 0.6 / default temperature non-regression (base loop fallback)
for key, label in (("t06", "temperature 0.6"), ("t06_default", "default temperature")):
    a = load(f"off_{key}.json")
    b = load(f"on_{key}.json")
    if not a or not b:
        continue
    ca, cb = msg_content(a), msg_content(b)
    ua, ub = a.get("usage", {}), b.get("usage", {})
    ta, tb = a.get("timings", {}), b.get("timings", {})
    good = (isinstance(ca, str) and ca == cb and len(ca) > 0 and
            ua.get("completion_tokens") == ub.get("completion_tokens") and
            ta.get("dflash_enabled") is False and tb.get("dflash_enabled") is False and
            ta.get("spec_cycles") == 0 and tb.get("spec_cycles") == 0)
    print(f"FALLBACK {key} ({label}) content_equal={ca == cb} "
          f"dflash={ta.get('dflash_enabled')}/{tb.get('dflash_enabled')} "
          f"spec_cycles={ta.get('spec_cycles')}/{tb.get('spec_cycles')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        fail(f"{key}: sampled request did not fall back / mismatch")

# ---- 3) SSE streaming at temp 0
on_sse_content, on_final, on_chunks = parse_sse(os.path.join(base, "on_stream.sse"))
off_sse_content, off_final, off_chunks = parse_sse(os.path.join(base, "off_stream.sse"))
if on_final is None or off_final is None:
    fail("streaming final chunk with usage/timings missing")
else:
    uc_on = on_final.get("usage", {})
    uc_off = off_final.get("usage", {})
    tm_on = on_final.get("timings", {})
    good = (on_sse_content == off_sse_content and len(on_sse_content) > 0 and
            uc_on.get("completion_tokens") == uc_off.get("completion_tokens") and
            tm_on.get("dflash_enabled") is True and tm_on.get("spec_cycles", 0) > 0)
    print(f"SSE_STREAM content_equal={on_sse_content == off_sse_content} chunks={on_chunks} "
          f"completion={uc_on.get('completion_tokens')}/{uc_off.get('completion_tokens')} "
          f"dflash={tm_on.get('dflash_enabled')} spec_cycles={tm_on.get('spec_cycles')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        fail("SSE streaming mismatch or not speculative")
    if on_chunks < 2:
        fail(f"SSE stream expected multiple chunks, got {on_chunks}")

# ---- 4) Telemetry fields in every response and /health
REQ_KEYS = ("dflash_enabled", "spec_cycles", "spec_tau", "spec_accept_rate", "draft_ms", "verify_ms")
for key in ("cold", "warm", "div", "exact", "t06", "t06_default"):
    for tag in ("off", "on"):
        r = load(f"{tag}_{key}.json")
        if not r:
            continue
        t = r.get("timings", {})
        missing = [k for k in REQ_KEYS if k not in t]
        if missing:
            fail(f"{tag}_{key} timings missing {missing}")
print("TELEMETRY_TIMINGS fields present in all responses PASS")

for key in ("cold", "warm", "div", "exact"):
    t = on_greedy.get(key, {})
    good = (t.get("dflash_enabled") is True and t.get("spec_cycles", 0) > 0 and
            t.get("draft_ms", 0) > 0 and t.get("verify_ms", 0) > 0 and
            t.get("spec_tau", 0) > 1.0 and 0.0 <= t.get("spec_accept_rate", -1) <= 1.0)
    print(f"TELEMETRY_ON {key} dflash={t.get('dflash_enabled')} cycles={t.get('spec_cycles')} "
          f"tau={t.get('spec_tau')} accept_rate={t.get('spec_accept_rate')} "
          f"draft_ms={t.get('draft_ms')} verify_ms={t.get('verify_ms')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        fail(f"on_{key}: speculative telemetry invalid")
    t0 = off_greedy.get(key, {})
    good0 = (t0.get("dflash_enabled") is False and t0.get("spec_cycles") == 0 and
             t0.get("spec_tau") == 0.0 and t0.get("spec_accept_rate") == 0.0 and
             t0.get("draft_ms") == 0.0 and t0.get("verify_ms") == 0.0)
    if not good0:
        fail(f"off_{key}: speculative telemetry should be zero")

for tag, want_flag in (("off", False), ("on", True)):
    for hname in ("health_init", "health_pre_t06", "health_post_t06", "health_final"):
        fname = f"health_init_{tag}.json" if hname == "health_init" else f"{tag}_{hname}.json"
        h = load(fname)
        if not h:
            continue
        missing = [k for k in REQ_KEYS if k not in h]
        if missing:
            fail(f"{tag}_{hname} missing {missing}")
        if h.get("dflash_enabled") is not want_flag:
            fail(f"{tag}_{hname} dflash_enabled={h.get('dflash_enabled')} want {want_flag}")

on_pre = load("on_health_pre_t06.json")
on_post = load("on_health_post_t06.json")
on_final = load("on_health_final.json")
if on_pre and on_post and on_final:
    good = (on_pre.get("spec_cycles", 0) > 0 and
            on_post.get("spec_cycles") == on_pre.get("spec_cycles") and
            on_post.get("draft_ms") == on_pre.get("draft_ms") and
            on_post.get("verify_ms") == on_pre.get("verify_ms") and
            (on_post.get("prefix_kv_hits", 0) + on_post.get("prefix_kv_misses", 0)) >
            (on_pre.get("prefix_kv_hits", 0) + on_pre.get("prefix_kv_misses", 0)) and
            on_final.get("spec_cycles", 0) > on_post.get("spec_cycles", 0) and
            on_final.get("spec_tau", 0) > 1.0 and
            on_final.get("draft_ms", 0) > 0 and on_final.get("verify_ms", 0) > 0)
    print(f"HEALTH_SPEC_TELEMETRY pre_cycles={on_pre.get('spec_cycles')} "
          f"post_t06_cycles={on_post.get('spec_cycles')} final_cycles={on_final.get('spec_cycles')} "
          f"final_tau={on_final.get('spec_tau')} final_accept_rate={on_final.get('spec_accept_rate')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        fail("/health speculative telemetry mismatch (t06 must not advance spec counters)")
off_health = load("off_health_final.json")
if off_health:
    good = (off_health.get("spec_cycles") == 0 and off_health.get("spec_tau") == 0.0 and
            off_health.get("draft_ms") == 0.0 and off_health.get("verify_ms") == 0.0)
    print(f"HEALTH_OFF_ZERO {good}")
    if not good:
        fail("off /health spec telemetry should be zero")

# ---- 5) Paired HTTP decode t/s speedup (flag-on vs flag-off at temperature 0)
ratios = []
on_tps = []
for key, _label in pairs:
    ta, tb = off_greedy.get(key, {}), on_greedy.get(key, {})
    a = float(ta.get("decode_tokens_per_second", 0.0))
    b = float(tb.get("decode_tokens_per_second", 0.0))
    ratio = (b / a) if a > 0 else 0.0
    ratios.append(ratio)
    on_tps.append(b)
    print(f"SPEEDUP {key} off={a:.2f} t/s on={b:.2f} t/s ratio={ratio:.2f}x")
med_ratio = statistics.median(ratios) if ratios else 0.0
med_on = statistics.median(on_tps) if on_tps else 0.0
cold_on = float(on_greedy.get("cold", {}).get("decode_tokens_per_second", 0.0))
cold_off = float(off_greedy.get("cold", {}).get("decode_tokens_per_second", 0.0))
good = med_ratio >= 1.5 and cold_on >= 35.0 and cold_on > cold_off
print(f"SPEEDUP_SUMMARY median_ratio={med_ratio:.2f}x median_on={med_on:.2f} t/s "
      f"cold_off={cold_off:.2f} cold_on={cold_on:.2f} "
      f"{'PASS' if good else 'FAIL'}")
if not good:
    fail("paired HTTP tok/s speedup below contract (>=1.5x median, cold on >=35 t/s)")

# ---- 6) Server log markers / clean shutdown / no errors
on_err = text("server_on.err")
off_err = text("server_off.err")
if "IRIS_SERVE_DFLASH=1 active" not in on_err:
    fail("on server log missing IRIS_SERVE_DFLASH=1 active")
if "SERVE_SPEC" not in on_err:
    fail("on server log missing SERVE_SPEC telemetry")
if "IRIS_SERVE_DFLASH=1 active" in off_err or "SERVE_SPEC" in off_err:
    fail("off server log unexpectedly indicates DFlash spec active")
for tag, txt in (("on", on_err), ("off", off_err)):
    if "SERVE_ERROR" in txt or "iris-serve ERROR" in txt:
        fail(f"{tag} server log contains error marker")
    if "SERVE_SHUTDOWN" not in txt:
        fail(f"{tag} server log missing SERVE_SHUTDOWN marker")
print("SERVER_LOGS_AND_SHUTDOWN PASS")

print("SERVE_DFLASH_HTTP_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
  RC_CHECK=$?
  echo "check rc=$RC_CHECK"
else
  RC_OFF=99; RC_ON=99; RC_CHECK=99
fi

# ---- 7) Existing durable gates must PASS with the new code
RC_GATES=0
if [ "$MODE" = all ] || [ "$MODE" = gates ]; then
  for g in prefix_kv_gate.sh serve_smoke_gate.sh d3_text_spec_gate.sh; do
    bash "scripts/$g" >"$BASE/gate_${g%.sh}.log" 2>&1
    grc=$?
    echo "gate=$g rc=$grc $([ $grc = 0 ] && echo PASS || echo FAIL)"
    if [ $grc != 0 ]; then
      tail -30 "$BASE/gate_${g%.sh}.log" || true
      RC_GATES=1
    fi
  done
fi

if [ "$MODE" = all ] || [ "$MODE" = http ]; then
  if [ "$RC_OFF" = 0 ] && [ "$RC_ON" = 0 ] && [ "$RC_CHECK" = 0 ] && [ "$RC_GATES" = 0 ]; then
    echo "SERVE_DFLASH_GATE PASS"
    exit 0
  fi
  echo "SERVE_DFLASH_GATE FAIL (off=$RC_OFF on=$RC_ON check=$RC_CHECK gates=$RC_GATES)"
  exit 1
fi
exit "$RC_GATES"
